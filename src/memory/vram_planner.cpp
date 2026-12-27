#include "memory/vram_planner.h"

#include "format/qwen4_model.h"
#include "kernels/cuda/qsa.h"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace q4 {
namespace {

constexpr uint64_t kExpertTrellisBytes = 3ull * 524288ull;  // 3 matrices * 128*32*64 uint16? 3*512KB
constexpr uint64_t kExpertScaleBytes = 3ull * (2048ull + 512ull) * 2ull;
constexpr uint64_t kExpertBytes = kExpertTrellisBytes + kExpertScaleBytes;  // 1,588,224
constexpr uint64_t kColdInt8ExpertBytes = 3244032ull;

}  // namespace

uint64_t q8_matrix_bytes(int O, int I, bool residual) {
    uint64_t b = uint64_t(O) * uint64_t(I) + uint64_t(O) * uint64_t(I / 32) * 2ull;
    if (residual)  // signed 4-bit per-32-block weight residual + its f16 scale
        b += uint64_t(O) * uint64_t(I / 2) + uint64_t(O) * uint64_t(I / 32) * 2ull;
    return b;
}

uint64_t dense_matrix_bytes(int O, int I, DenseQuant q) {
    const uint64_t scale = uint64_t(O) * uint64_t(I / 32) * 2ull;
    switch (q) {
        case Q4:  // lo4 uint2 (8B/lane) + scale table
            return uint64_t(O) * uint64_t(I / 2) + scale;
        case Q5:  // lo4 uint2 + hi1 uint16 (10B/lane) + scale table
            return uint64_t(O) * uint64_t(I / 2) + uint64_t(O) * uint64_t(I / 8) + scale;
        case Q6:  // lo4 uint2 + hi2 uint32 (12B/lane) + scale table
            return uint64_t(O) * uint64_t(I / 2) + uint64_t(O) * uint64_t(I / 4) + scale;
        default:
            return q8_matrix_bytes(O, I);
    }
}

uint64_t gguf_hot_arena_bytes(const uint64_t (*expert_strides)[3], int hot) {
    if (!expert_strides || hot <= 0) return 0;
    uint64_t pos = 0;
    for (int l = 0; l < Qwen4Config::kLayers; ++l) {
        for (int m = 0; m < 3; ++m) {
            pos = (pos + 255ull) & ~255ull;
            pos += uint64_t(hot) * expert_strides[l][m];
        }
    }
    return pos;
}

bool parse_dense_spec(const char* spec, VramPlanConfig& cfg) {
    if (!spec) return false;
    const std::string s(spec);
    if (s.size() != 4) return false;
    DenseQuant q[4];
    for (int i = 0; i < 4; ++i) {
        switch (s[size_t(i)]) {
            case '4': q[i] = Q4; break;
            case '5': q[i] = Q5; break;
            case '6': q[i] = Q6; break;
            case '8': q[i] = Q8; break;
            default: return false;
        }
    }
    cfg.gdn_qkvz_quant = q[0];
    cfg.gdn_out_quant = q[1];
    cfg.qsa_qkv_quant = q[2];
    cfg.qsa_o_quant = q[3];
    return true;
}

std::string dense_spec_string(const VramPlanConfig& cfg) {
    auto ch = [](DenseQuant q) -> char {
        switch (q) {
            case Q4: return '4';
            case Q5: return '5';
            case Q6: return '6';
            default: return '8';
        }
    };
    std::string s;
    s += ch(cfg.gdn_qkvz_quant);
    s += ch(cfg.gdn_out_quant);
    s += ch(cfg.qsa_qkv_quant);
    s += ch(cfg.qsa_o_quant);
    return s;
}

// Phase 8E O2: elastic VMM backing helpers (2 MiB chunk granularity;
// kElasticKvChunkBytes comes from memory/elastic_kv.h via qwen4_model.h).
namespace {
inline uint64_t align_up_chunk(uint64_t v) {
    return ((v + kElasticKvChunkBytes - 1) / kElasticKvChunkBytes) * kElasticKvChunkBytes;
}
inline uint64_t elastic_layer_kv_chunks(int kv_mode, int tokens) {
    const auto sz = qsa_kv_array_sizes(kv_mode, uint64_t(tokens));
    return align_up_chunk(sz.k_pool) / kElasticKvChunkBytes +
           align_up_chunk(sz.k_scale) / kElasticKvChunkBytes +
           align_up_chunk(sz.v_pool) / kElasticKvChunkBytes +
           align_up_chunk(sz.v_scale) / kElasticKvChunkBytes;
}
}  // namespace

uint64_t elastic_kv_vmm_bytes(int kv_mode, int tokens, int n_layers) {
    return uint64_t(n_layers) * elastic_layer_kv_chunks(kv_mode, tokens) * kElasticKvChunkBytes;
}
uint64_t elastic_kv_plain_bytes(int kv_mode, int ctx_tokens, int n_layers) {
    const auto sz = qsa_kv_array_sizes(kv_mode, uint64_t(ctx_tokens));
    return uint64_t(n_layers) *
           (sz.idx_pool + sz.idx_scale + sz.idx_ring + sz.idx_ring_sc);
}
uint64_t elastic_kv_backed_bytes(int kv_mode, int ctx_tokens, int backed_tokens,
                                 int n_layers) {
    return elastic_kv_vmm_bytes(kv_mode, backed_tokens, n_layers) +
           elastic_kv_plain_bytes(kv_mode, ctx_tokens, n_layers);
}

uint64_t elastic_expert_vmm_bytes(const uint64_t (*expert_strides)[3], int slots) {
    if (!expert_strides || slots <= 0) return 0;
    uint64_t bytes = 0;
    for (int l = 0; l < Qwen4Config::kLayers; ++l) {
        for (int m = 0; m < 3; ++m) {
            const uint64_t lin = uint64_t(slots) * expert_strides[l][m];
            bytes += align_up_chunk(lin);
        }
    }
    return bytes;
}

VramPlan plan_vram(const VramPlanConfig& cfg) {
    VramPlan p;
    p.max_seqs = std::max(1, cfg.max_seqs);
    p.max_T = std::max(1, cfg.max_T);
    p.ctx_tokens = (cfg.max_ctx_tokens / cfg.kv_page_size) * cfg.kv_page_size;
    if (p.ctx_tokens < cfg.kv_page_size) p.ctx_tokens = cfg.kv_page_size;
    p.kv_pages_per_layer = p.ctx_tokens / cfg.kv_page_size;

    // P5B-4 dense quantization selection per group (Q8/Q4/Q5/Q6).
    const DenseQuant gdn_qkvz_q = cfg.gdn_qkvz_quant;
    const DenseQuant gdn_out_q = cfg.gdn_out_quant;
    const DenseQuant qsa_qkv_q = cfg.qsa_qkv_quant;
    const DenseQuant qsa_o_q = cfg.qsa_o_quant;

    // ---- GDN dense (30 layers): packed Q8/Q4/Q5/Q6 mma layout ----
    const uint64_t gdn_qkv = dense_matrix_bytes(Qwen4Config::kGdnConvDim, Qwen4Config::kHidden, gdn_qkvz_q);
    const uint64_t gdn_z = dense_matrix_bytes(Qwen4Config::kGdnValueDim, Qwen4Config::kHidden, gdn_qkvz_q);
    const uint64_t gdn_out = dense_matrix_bytes(Qwen4Config::kHidden, Qwen4Config::kGdnValueDim, gdn_out_q);
    const uint64_t gdn_ab_f16 = 2ull * 32ull * Qwen4Config::kHidden * 2ull;
    const uint64_t gdn_conv_f32 = uint64_t(Qwen4Config::kGdnConvDim) * Qwen4Config::kGdnConvK * 4ull;
    const uint64_t gdn_small_f32 = (2ull * 32ull + Qwen4Config::kGdnDim) * 4ull;
    const uint64_t gdn_per = gdn_qkv + gdn_z + gdn_out + gdn_ab_f16 + gdn_conv_f32 + gdn_small_f32;
    p.dense_gdn_bytes = 30ull * gdn_per;

    // ---- QSA dense (10 layers): index_qk kept FP16 for selection stability ----
    const uint64_t qsa_per =
        dense_matrix_bytes(Qwen4Config::kHeads * 2 * Qwen4Config::kHeadDim, Qwen4Config::kHidden, qsa_qkv_q) +
        dense_matrix_bytes(Qwen4Config::kKvHeads * Qwen4Config::kHeadDim, Qwen4Config::kHidden, qsa_qkv_q) * 2ull +
        dense_matrix_bytes(Qwen4Config::kHidden, Qwen4Config::kHeads * Qwen4Config::kHeadDim, qsa_o_q) +
        uint64_t((Qwen4Config::kIndexerHeads + 1) * Qwen4Config::kIndexerDim) *
            Qwen4Config::kHidden * 2ull +
        uint64_t(2 * Qwen4Config::kHeadDim + 2 * Qwen4Config::kIndexerDim) * 4ull;
    p.dense_qsa_bytes = 10ull * qsa_per;

    // ---- shared expert (40 layers): packed Q8_0 mma layout ----
    const uint64_t shared_gu =
        q8_matrix_bytes(Qwen4Config::kSharedInter, Qwen4Config::kHidden) * 2ull;
    const uint64_t shared_dn =
        q8_matrix_bytes(Qwen4Config::kHidden, Qwen4Config::kSharedInter);
    const uint64_t shared_per = shared_gu + shared_dn + uint64_t(Qwen4Config::kHidden) * 2ull;
    p.dense_shared_bytes = 40ull * shared_per;

    // ---- HC mixers: 80 layer mixers + 1 head mixer; down/up packed Q8_0 mma,
    // inject row-major Q8, norm F16 ----
    const uint64_t hc_layer_vals = q8_matrix_bytes(Qwen4Config::kHcRank,
                                                   Qwen4Config::kFullDim) +
                                   q8_matrix_bytes(Qwen4Config::kFullDim,
                                                   Qwen4Config::kHcRank) +
                                   q8_matrix_bytes(Qwen4Config::kHc, Qwen4Config::kFullDim) +
                                   uint64_t(Qwen4Config::kFullDim) * 2ull;
    const uint64_t hc_head_vals = q8_matrix_bytes(Qwen4Config::kHcRank,
                                                  Qwen4Config::kFullDim) +
                                  q8_matrix_bytes(Qwen4Config::kFullDim,
                                                  Qwen4Config::kHcRank) +
                                  uint64_t(Qwen4Config::kFullDim) * 2ull;
    p.dense_hc_bytes = 80ull * hc_layer_vals + hc_head_vals;

    // ---- routers ----
    p.dense_router_bytes = 40ull * uint64_t(Qwen4Config::kExperts) * Qwen4Config::kHidden * 2ull;

    // ---- PLE weights mirrored on VRAM as Q8 + F16 conv + F32 gammas ----
    p.dense_ple_bytes = q8_matrix_bytes(Qwen4Config::kFullDim, Qwen4Config::kHidden) +
                        q8_matrix_bytes(Qwen4Config::kHidden, Qwen4Config::kHidden) +
                        uint64_t(Qwen4Config::kFullDim) * Qwen4Config::kPleConvK * 2ull +
                        3ull * Qwen4Config::kFullDim * 4ull;
    p.dense_total_bytes = p.dense_gdn_bytes + p.dense_qsa_bytes + p.dense_shared_bytes +
                          p.dense_hc_bytes + p.dense_router_bytes + p.dense_ple_bytes;

    // ---- lm_head native EXL3 K=5 (4.17bpw) | K=6 (4.00bpw-sc) ----
    // 128 x 15520 tiles x (16*K uint16 words) x 2 B + suh (2048 f16)
    // + svh (248320 f16). K=5 = 318,350,336 B; K=6 = 381,920,256 B.
    // Phase 7A: GGUF uses the raw Q6_K output.weight payload bytes instead.
    p.gguf_format = cfg.gguf_format;
    if (cfg.gguf_format) {
        if (cfg.gguf_lm_head_bytes == 0)
            throw std::runtime_error("plan_vram: gguf_format requires gguf_lm_head_bytes");
        p.lm_head_bits = 0;
        p.lm_head_bytes = cfg.gguf_lm_head_bytes;
    } else {
        if (cfg.lm_head_bits != 5 && cfg.lm_head_bits != 6)
            throw std::runtime_error("plan_vram: unsupported lm_head_bits=" +
                                     std::to_string(cfg.lm_head_bits));
        p.lm_head_bits = cfg.lm_head_bits;
        p.lm_head_bytes = uint64_t(128) * 15520ull * uint64_t(16 * cfg.lm_head_bits) * 2ull +
                          2048ull * 2ull + 248320ull * 2ull;
    }

    // ---- KV + indexer cache (P5C-1 INT8 per-32 symmetric + f16 scales), 10 QSA layers ----
    // Phase 7C-5B TIER 1A-1: K/V stay paged per-cell; the indexer cache is a
    // compact contiguous per-pool array (pool index j = pos>>2) plus a tiny
    // per-layer raw ring (kQsaRawRing cells). Per-layer bytes come from
    // qsa_layer_kv_bytes(): e.g. K6V4Rot cells drop from 848 -> 722 B/cell
    // (idx 144 -> 18 B/cell, -126 B/cell = -157.5 MiB @ 128K, -315 MiB @ 256K).
    const uint64_t qsa_layer_bytes = qsa_layer_kv_bytes(cfg.kv_mode, uint64_t(p.ctx_tokens));
    p.kv_mode = cfg.kv_mode;
    p.kv_bytes_per_cell = qsa_kv_bytes_per_cell(cfg.kv_mode);
    const uint64_t page_tables = uint64_t(10) * uint64_t(p.kv_pages_per_layer) * 4ull;
    p.kv_cache_bytes = uint64_t(10) * qsa_layer_bytes + page_tables;

    // ---- Phase 5E: MTP drafter budget (optional) ----
    // Dense spine follows the published MTP sidecar layout: fc_embedding and
    // fc_hidden host-dequantized from EXL3 K=6 to F16 [2048,2048] x2; layer-0
    // QSA q/k/v/o + index_qk as packed Q8_0; shared expert Q8_0; attn/mlp/head
    // HC mixers Q8_0; router+shared gate F16 [257,2048]; pre_fc norms f32.
    // Plus one extra QSA layer of the INT8 paged KV + indexer cache.
    if (cfg.use_mtp) {
        const uint64_t mtp_fc_f16 = 2ull * uint64_t(Qwen4Config::kHidden) *
                                    uint64_t(Qwen4Config::kHidden) * 2ull;
        const uint64_t mtp_qsa =
            q8_matrix_bytes(Qwen4Config::kHeads * 2 * Qwen4Config::kHeadDim,
                            Qwen4Config::kHidden) +
            q8_matrix_bytes(Qwen4Config::kKvHeads * Qwen4Config::kHeadDim,
                            Qwen4Config::kHidden) * 2ull +
            q8_matrix_bytes(Qwen4Config::kHidden,
                            Qwen4Config::kHeads * Qwen4Config::kHeadDim) +
            q8_matrix_bytes((Qwen4Config::kIndexerHeads + 1) * Qwen4Config::kIndexerDim,
                            Qwen4Config::kHidden) +
            uint64_t(2 * Qwen4Config::kHeadDim + 2 * Qwen4Config::kIndexerDim) * 4ull;
        const uint64_t mtp_shared =
            q8_matrix_bytes(Qwen4Config::kSharedInter, Qwen4Config::kHidden) * 2ull +
            q8_matrix_bytes(Qwen4Config::kHidden, Qwen4Config::kSharedInter) +
            uint64_t(Qwen4Config::kHidden) * 2ull;
        const uint64_t mtp_hc = 2ull * hc_layer_vals + hc_head_vals;
        const uint64_t mtp_router =
            uint64_t(Qwen4Config::kExperts + 1) * uint64_t(Qwen4Config::kHidden) * 2ull;
        const uint64_t mtp_norms =
            uint64_t(Qwen4Config::kHidden + Qwen4Config::kFullDim) * 4ull;
        p.mtp_dense_bytes = mtp_fc_f16 + mtp_qsa + mtp_shared + mtp_hc + mtp_router + mtp_norms;
        // Phase 7C-5B: compact pooled indexer cache + raw ring (one extra QSA layer).
        p.mtp_kv_cache_bytes =
            qsa_layer_kv_bytes(cfg.kv_mode, uint64_t(p.ctx_tokens)) +
            uint64_t(p.kv_pages_per_layer) * 4ull;
        p.mtp_bytes = p.mtp_dense_bytes + p.mtp_kv_cache_bytes;
        p.host_mtp_cold_int8_bytes = uint64_t(Qwen4Config::kExperts) * kColdInt8ExpertBytes;
        p.use_mtp = true;
    }

    // ---- GDN recurrent + conv state ----
    const uint64_t gdn_state_per_seq =
        30ull * (uint64_t(Qwen4Config::kGdnHeadsV) * Qwen4Config::kGdnDim * Qwen4Config::kGdnDim * 4ull +
                 uint64_t(3ull * Qwen4Config::kGdnConvDim) * 4ull);
    p.gdn_state_bytes = uint64_t(p.max_seqs) * gdn_state_per_seq;

    // ---- Workspace: lm_head logits [T][V], QSA scratch, Q8 act scratch, HC scratch ----
    const uint64_t lm_logits = uint64_t(p.max_T) * Qwen4Config::kVocab * 4ull;
    const uint64_t qsa_scratch =
        uint64_t(p.max_T) * (8192ull + 512ull + 512ull + 640ull + 4096ull + 2048ull) * 4ull +
        uint64_t(p.max_T) * 16ull * Qwen4Config::kHeadDim * 4ull +  // normed/rope q
        uint64_t(p.max_T) * 4ull * Qwen4Config::kIndexerDim * 4ull +
        uint64_t(p.max_T) * (2052ull + 512ull + 4ull) * 4ull +
        uint64_t(p.max_T) * (uint64_t((p.ctx_tokens / 4 + 2 + 3) / 4) * 4ull) * 4ull +
        uint64_t(p.max_T) * 16ull * 16ull * 258ull * 4ull;
    const uint64_t gdn_scratch =
        uint64_t(p.max_T) * (8192ull + 4096ull + 4096ull + 2048ull + 64ull) * 4ull;
    const uint64_t misc_scratch = 8ull << 20;
    p.workspace_bytes = lm_logits + qsa_scratch + gdn_scratch + misc_scratch;

    p.reserve_bytes = cfg.reserve_bytes;
    p.expert_bytes = cfg.gguf_format ? 0 : kExpertBytes;
    p.cold_int8_expert_bytes = cfg.gguf_format ? 0 : kColdInt8ExpertBytes;
    if (cfg.gguf_format) p.gguf_expert_bytes_all = gguf_hot_arena_bytes(cfg.gguf_expert_strides, Qwen4Config::kExperts);
    p.usable_vram_bytes = cfg.usable_vram_bytes ? cfg.usable_vram_bytes : (15970ull << 20);
    const uint64_t fixed_legacy = p.dense_total_bytes + p.lm_head_bytes + p.kv_cache_bytes +
                                  p.gdn_state_bytes + p.workspace_bytes + p.reserve_bytes +
                                  p.mtp_dense_bytes + p.mtp_kv_cache_bytes;
    const uint64_t nonkv_fixed = fixed_legacy - p.kv_cache_bytes;
    if (cfg.gguf_format && !cfg.gguf_expert_strides)
        throw std::runtime_error("plan_vram: gguf_format requires gguf_expert_strides");

    // Phase 8E O2: parameterized hot-expert solver (identical formulas to the
    // legacy planner; `elastic_hot` selects the VMM-mapped GGUF expert bytes
    // when true).
    auto solve_hot = [&](uint64_t fixed_b, bool elastic_hot) -> int {
        int hot = 0;
        if (cfg.gguf_format) {
            const int hot_cap = std::min(cfg.hot_experts_per_layer_cap, Qwen4Config::kExperts);
            hot = hot_cap;
            uint64_t min_headroom = 0;
            if (cfg.enforce_headroom || hot_cap >= Qwen4Config::kExperts) {
                min_headroom =
                    cfg.kv_mode == 2
                        ? (p.ctx_tokens > 65536
                               ? (124ull << 20)
                               : (cfg.hot_experts_per_layer_cap <= 221 ? (16ull << 20)
                                                                       : (64ull << 20)))
                        : cfg.kv_mode >= 3
                              ? (!cfg.enforce_headroom || cfg.reserve_bytes <= (256ull << 20)
                                     ? (64ull << 20)
                                     : (p.ctx_tokens <= 8192 ? (77ull << 20) : (44ull << 20)))
                              : (28ull << 20);
            }
            auto hot_bytes = [&](int h) -> uint64_t {
                if (elastic_hot) return elastic_expert_vmm_bytes(cfg.gguf_expert_strides, h);
                return gguf_hot_arena_bytes(cfg.gguf_expert_strides, h);
            };
            while (hot > cfg.hot_experts_per_layer_floor &&
                   p.usable_vram_bytes < fixed_b + hot_bytes(hot) + min_headroom)
                --hot;
            if (hot < 0) hot = 0;
            if (hot > Qwen4Config::kExperts) hot = Qwen4Config::kExperts;
        } else {
            uint64_t avail = p.usable_vram_bytes > fixed_b ? p.usable_vram_bytes - fixed_b : 0;
            int max_total = int(avail / kExpertBytes);
            int hot_cap = std::min(cfg.hot_experts_per_layer_cap, Qwen4Config::kExperts);
            hot = std::min(hot_cap, max_total / Qwen4Config::kLayers);
            if (hot < cfg.hot_experts_per_layer_floor) hot = cfg.hot_experts_per_layer_floor;
            if (hot < 0) hot = 0;
            if (hot > Qwen4Config::kExperts) hot = Qwen4Config::kExperts;
            // Auto mode: keep enough headroom beyond the fixed reserve so
            // free_after_init >= 64 MiB. (See legacy comments below.)
            if (cfg.enforce_headroom || hot_cap >= Qwen4Config::kExperts) {
                const uint64_t min_headroom =
                    cfg.kv_mode == 2
                        ? (p.ctx_tokens > 65536
                               ? (124ull << 20)
                               : (cfg.hot_experts_per_layer_cap <= 221 ? (16ull << 20)
                                                                       : (64ull << 20)))
                        : cfg.kv_mode >= 3
                              ? (!cfg.enforce_headroom || cfg.reserve_bytes <= (256ull << 20)
                                     ? (64ull << 20)
                                     : (p.ctx_tokens <= 8192 ? (77ull << 20) : (44ull << 20)))
                              : (28ull << 20);
                while (hot > cfg.hot_experts_per_layer_floor &&
                       p.usable_vram_bytes <
                           fixed_b + uint64_t(hot) * Qwen4Config::kLayers * kExpertBytes +
                               min_headroom)
                    --hot;
            }
        }
        return hot;
    };

    int hot = solve_hot(fixed_legacy, false);
    const int hot_legacy = hot;
    const uint64_t hot_legacy_bytes = cfg.gguf_format
                                          ? gguf_hot_arena_bytes(cfg.gguf_expert_strides, hot)
                                          : uint64_t(hot) * Qwen4Config::kLayers * kExpertBytes;

    // ---- Phase 8E O2: elastic VMM KV plan (opt-in) ----
    bool elastic_active = cfg.elastic_kv && !cfg.use_mtp &&
                          p.ctx_tokens > cfg.elastic_initial_tokens;
    int init_tokens = 0;
    if (elastic_active) {
        init_tokens = (std::min(cfg.elastic_initial_tokens, p.ctx_tokens) / cfg.kv_page_size) *
                      cfg.kv_page_size;
        if (init_tokens < cfg.kv_page_size) init_tokens = cfg.kv_page_size;
        if (init_tokens >= p.ctx_tokens) elastic_active = false;
    }
    if (elastic_active) {
        const uint64_t vmm_init = elastic_kv_vmm_bytes(cfg.kv_mode, init_tokens);
        const uint64_t vmm_full = elastic_kv_vmm_bytes(cfg.kv_mode, p.ctx_tokens);
        const uint64_t plain = elastic_kv_plain_bytes(cfg.kv_mode, p.ctx_tokens);
        const uint64_t init_backed = vmm_init + plain + page_tables;
        const uint64_t fixed_el = nonkv_fixed + init_backed;
        int hot_el = solve_hot(fixed_el, cfg.gguf_format);
        if (!cfg.gguf_format) {
            // EXL3 trellis arrays are 512 KiB/expert: quantize down to a
            // multiple of 4 so every VMM array maps exactly (zero chunk
            // slack) while never dropping below the legacy full-KV plan.
            int hot4 = (hot_el / 4) * 4;
            const int need_min = ((hot_legacy + 3) / 4) * 4;
            if (hot4 < need_min) hot4 = (hot_el >= need_min) ? need_min : hot_legacy;
            hot_el = hot4;
        }
        const bool elastic_ok =
            hot_el > 0 && (cfg.gguf_format ? true : (hot_el >= hot_legacy));
        if (elastic_ok) {
            const uint64_t kv_growth_chunks = (vmm_full - vmm_init) / kElasticKvChunkBytes;
            int hot_floor = hot_el;
            if (!cfg.gguf_format) {
                int k_ev = 0;
                auto freed_chunks = [&](int k) -> uint64_t {
                    const int h = hot_el - k;
                    return uint64_t(Qwen4Config::kLayers) * 3ull *
                           uint64_t((hot_el + 3) / 4 - (h + 3) / 4);
                };
                while (k_ev < hot_el && freed_chunks(k_ev) < kv_growth_chunks) ++k_ev;
                hot_floor = hot_el - k_ev;
            } else if (hot_el > hot_legacy) {
                int k_ev = 0;
                auto freed_chunks = [&](int k) -> uint64_t {
                    const int h = hot_el - k;
                    uint64_t f = 0;
                    for (int l = 0; l < Qwen4Config::kLayers; ++l) {
                        for (int m = 0; m < 3; ++m) {
                            const uint64_t s = cfg.gguf_expert_strides[l][m];
                            const uint64_t c_hi =
                                (uint64_t(hot_el) * s + kElasticKvChunkBytes - 1) /
                                kElasticKvChunkBytes;
                            const uint64_t c_lo =
                                (uint64_t(h) * s + kElasticKvChunkBytes - 1) /
                                kElasticKvChunkBytes;
                            f += c_hi - c_lo;
                        }
                    }
                    return f;
                };
                while (k_ev < hot_el && freed_chunks(k_ev) < kv_growth_chunks) ++k_ev;
                hot_floor = hot_el - k_ev;
            }
            uint64_t hot_mapped = 0;
            if (cfg.gguf_format) {
                hot_mapped = elastic_expert_vmm_bytes(cfg.gguf_expert_strides, hot_el);
            } else {
                const uint64_t trellis_chunk = align_up_chunk(uint64_t(hot_el) * 524288ull);
                hot_mapped = uint64_t(Qwen4Config::kLayers) *
                             (3ull * trellis_chunk + uint64_t(hot_el) * 15ull * 1024ull);
            }
            p.elastic_kv = true;
            p.elastic_initial_tokens = init_tokens;
            p.elastic_hot_floor = hot_floor;
            p.elastic_cold_cap = Qwen4Config::kExperts - hot_floor;
            p.elastic_kv_vmm_initial_bytes = vmm_init;
            p.elastic_kv_vmm_full_bytes = vmm_full;
            p.elastic_kv_plain_bytes = plain;
            p.elastic_kv_initial_bytes = init_backed;
            p.elastic_hot_mapped_bytes = hot_mapped;
            hot = hot_el;
        }
    }
    (void)hot_legacy_bytes;

    p.hot_per_layer = hot;
    p.cold_per_layer = Qwen4Config::kExperts - hot;
    p.hot_experts_total = uint64_t(hot) * Qwen4Config::kLayers;
    p.cold_experts_total = uint64_t(p.cold_per_layer) * Qwen4Config::kLayers;
    p.hot_experts_bytes = cfg.gguf_format
                              ? gguf_hot_arena_bytes(cfg.gguf_expert_strides, hot)
                              : p.hot_experts_total * kExpertBytes;
    p.cold_int8_bytes = cfg.gguf_format
                            ? 0
                            : (p.elastic_kv
                                   ? uint64_t(p.elastic_cold_cap) * Qwen4Config::kLayers *
                                         kColdInt8ExpertBytes
                                   : p.cold_experts_total * kColdInt8ExpertBytes);
    const uint64_t fixed_designed =
        p.elastic_kv ? (nonkv_fixed + p.elastic_kv_initial_bytes) : fixed_legacy;
    const uint64_t hot_designed =
        (p.elastic_kv && cfg.gguf_format) ? p.elastic_hot_mapped_bytes : p.hot_experts_bytes;
    p.designed_vram_bytes = fixed_designed + hot_designed;
    p.headroom_bytes = p.usable_vram_bytes > p.designed_vram_bytes
                           ? p.usable_vram_bytes - p.designed_vram_bytes
                           : 0;

    // Host mmap view sizes (file-backed, not counted in anonymous RAM)
    p.embed_bf16 = cfg.embed_bf16;
    p.host_ngram_mmap_bytes = cfg.gguf_format
                                  ? Qwen4Config::kNgramRows * 136ull  // folded Q8_0 rows
                                  : Qwen4Config::kNgramRows *
                                        uint64_t(Qwen4Config::kNgramRowWords) * 2ull;
    p.host_embed_mmap_bytes = cfg.embed_bf16
                                  ? uint64_t(Qwen4Config::kVocab) * Qwen4Config::kHidden * 2ull
                                  : uint64_t(Qwen4Config::kVocab) * Qwen4Config::kEmbedWords * 2ull;
    return p;
}

std::string vram_plan_json(const VramPlan& p) {
    std::ostringstream o;
    o << "{"
      << "\"ctx_tokens\":" << p.ctx_tokens
      << ",\"max_seqs\":" << p.max_seqs << ",\"max_T\":" << p.max_T
      << ",\"dense_gdn_bytes\":" << p.dense_gdn_bytes
      << ",\"dense_qsa_bytes\":" << p.dense_qsa_bytes
      << ",\"dense_shared_bytes\":" << p.dense_shared_bytes
      << ",\"dense_hc_bytes\":" << p.dense_hc_bytes
      << ",\"dense_router_bytes\":" << p.dense_router_bytes
      << ",\"dense_ple_bytes\":" << p.dense_ple_bytes
      << ",\"dense_total_bytes\":" << p.dense_total_bytes
      << ",\"use_mtp\":" << (p.use_mtp ? "true" : "false")
      << ",\"mtp_dense_bytes\":" << p.mtp_dense_bytes
      << ",\"mtp_kv_cache_bytes\":" << p.mtp_kv_cache_bytes
      << ",\"mtp_bytes\":" << p.mtp_bytes
      << ",\"host_mtp_cold_int8_bytes\":" << p.host_mtp_cold_int8_bytes
      << ",\"lm_head_bytes\":" << p.lm_head_bytes
      << ",\"lm_head_bits\":" << p.lm_head_bits
      << ",\"embed_bf16\":" << (p.embed_bf16 ? "true" : "false")
      << ",\"kv_cache_bytes\":" << p.kv_cache_bytes
      << ",\"kv_mode\":" << p.kv_mode
      << ",\"kv_bytes_per_cell\":" << p.kv_bytes_per_cell
      << ",\"gdn_state_bytes\":" << p.gdn_state_bytes
      << ",\"workspace_bytes\":" << p.workspace_bytes
      << ",\"reserve_bytes\":" << p.reserve_bytes
      << ",\"expert_bytes\":" << p.expert_bytes
      << ",\"hot_per_layer\":" << p.hot_per_layer
      << ",\"cold_per_layer\":" << p.cold_per_layer
      << ",\"hot_experts_total\":" << p.hot_experts_total
      << ",\"cold_experts_total\":" << p.cold_experts_total
      << ",\"hot_experts_bytes\":" << p.hot_experts_bytes
      << ",\"cold_int8_expert_bytes\":" << p.cold_int8_expert_bytes
      << ",\"cold_int8_bytes\":" << p.cold_int8_bytes
      << ",\"designed_vram_bytes\":" << p.designed_vram_bytes
      << ",\"usable_vram_bytes\":" << p.usable_vram_bytes
      << ",\"headroom_bytes\":" << p.headroom_bytes
      << ",\"gguf_format\":" << (p.gguf_format ? "true" : "false")
      << ",\"gguf_expert_bytes_all\":" << p.gguf_expert_bytes_all
      << ",\"host_ngram_mmap_bytes\":" << p.host_ngram_mmap_bytes
      << ",\"host_embed_mmap_bytes\":" << p.host_embed_mmap_bytes
      << ",\"elastic_kv\":" << (p.elastic_kv ? "true" : "false")
      << ",\"elastic_initial_tokens\":" << p.elastic_initial_tokens
      << ",\"elastic_hot_floor\":" << p.elastic_hot_floor
      << ",\"elastic_cold_cap\":" << p.elastic_cold_cap
      << ",\"elastic_kv_vmm_initial_bytes\":" << p.elastic_kv_vmm_initial_bytes
      << ",\"elastic_kv_vmm_full_bytes\":" << p.elastic_kv_vmm_full_bytes
      << ",\"elastic_kv_plain_bytes\":" << p.elastic_kv_plain_bytes
      << ",\"elastic_kv_initial_bytes\":" << p.elastic_kv_initial_bytes
      << ",\"elastic_hot_mapped_bytes\":" << p.elastic_hot_mapped_bytes
      << "}";
    return o.str();
}

}  // namespace q4
