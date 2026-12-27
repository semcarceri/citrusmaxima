#pragma once
// Static VRAM / host-RAM budget planner for full 40-layer CitrusMaxima.
// Dense EXL3 weights (K=8 on 4.17bpw, K=6 on 4.00bpw-sc) are packed to the
// locked per-32-block dense layout (Q4/Q5/Q6/Q8); lm_head stays native EXL3
// (K=5 on 4.17bpw, K=6 on 4.00bpw-sc); routed experts are split into a static
// VRAM hot pool and host-pinned per-128 INT8-VNNI cold experts.

#include <cstdint>
#include <string>

namespace q4 {

// P5B-4: dense weight quantization modes (per-32-block FP16 scale, packed
// mma.sync.m16n8k32.s8 fragments). Sub-8-bit modes store 16 values/lane/block
// as 4-bit nibbles (lo4, uint2 = 8B/lane) plus separate coalesced high-bit
// planes: Q4 = 8B/lane signed [-7..7], Q5 = 10B/lane [-15..15] (hi1 uint16),
// Q6 = 12B/lane [-31..31] (hi2 uint32). All use the same scale table as Q8.
enum DenseQuant : uint8_t { Q8 = 0, Q4 = 1, Q5 = 2, Q6 = 3 };

struct VramPlanConfig {
    int max_ctx_tokens = 8192;      // paged KV capacity, rounded down to page size
    int kv_page_size = 128;
    int max_seqs = 1;               // recurrent state slots (GDN)
    int max_T = 16;
    int hot_experts_per_layer_cap = 204;  // 79.7% of 256
    int hot_experts_per_layer_floor = 0;
    // P5C-1: engine auto mode (opts.hot_cap <= 0). When true the planner keeps
    // >=28 MiB headroom (measured free_after_init >= ~113 MiB at 64K/128K) even
    // with a capped hot_experts_per_layer_cap (spec auto is capped at 221).
    bool enforce_headroom = false;
    uint64_t reserve_bytes = 512ull << 20;  // allocator / CUDA context headroom
    uint64_t usable_vram_bytes = 0;  // caller fills from cudaMemGetInfo (0 -> 15.60 GiB)
    // P5B-4: dense quantization selection per dense group (Q8/Q4/Q5/Q6).
    //   gdn_qkvz: GDN in_proj_qkv + in_proj_z ([12288,2048])
    //   gdn_out:  GDN out_proj ([2048,4096])
    //   qsa_qkv:  QSA q/k/v ([8192,2048], [512,2048] x2)
    //   qsa_o:    QSA o_proj ([2048,4096])
    // Locked P5B-4 production layout (chosen by 8x2048 PPL sweep, -525 MiB
    // vs all-Q8): GDN qkvz Q4_0, GDN out Q5_0, QSA q/k/v Q6_0, QSA o Q5_0.
    DenseQuant gdn_qkvz_quant = Q4;
    DenseQuant gdn_out_quant = Q5;
    DenseQuant qsa_qkv_quant = Q6;
    DenseQuant qsa_o_quant = Q5;
    // Optional per-layer expert-usage histogram [40][256] uint64 (P2c placement).
    const uint64_t* expert_freq_profile = nullptr;
    // Phase 5E: reserve native MTP drafter footprint on VRAM (dense spine +
    // 1 extra QSA INT8 paged KV/indexer layer). False for plain / dflash2-only.
    bool use_mtp = false;
    // Phase 5F-1: paged QSA KV + indexer cache format:
    //   0 = INT8 (1360 B/cell/layer, default/backward compatible)
    //   1 = Q4Rot FWHT128-rotated per-32 Q4 (720 B/cell/layer)
    //   2 = K8V4Rot K INT8 rotated + V Q4Rot + idx Q4Rot (976 B/cell/layer)
    //   3 = K6V4Rot K Q6Rot + V Q4Rot + idx Q4Rot (848 B/cell/layer)
    //   4 = K8V2Rot K INT8 + V Q2Rot + idx Q2Rot (784 B/cell/layer)
    //   5 = K6V2Rot K Q6Rot + V Q2Rot + idx Q2Rot (656 B/cell/layer)
    int kv_mode = 0;
    // Native EXL3 lm_head rate K: 5 (4.17bpw) or 6 (4.00bpw-sc).
    int lm_head_bits = 5;
    // Host-mmap embed format: false = EXL3 ring [vocab][776] (4.17bpw),
    // true = plain BF16 [vocab][2048] (4.00bpw-sc). 0 MiB VRAM either way.
    bool embed_bf16 = false;
    // ---- Phase 7A: GGUF format budget ----
    // When true, lm_head_bytes comes from gguf_lm_head_bytes (raw Q6_K) and
    // routed experts are sized from the per-layer raw GGUF strides instead of
    // the fixed EXL3 expert block size. Defaults preserve EXL3 behaviour.
    bool gguf_format = false;
    uint64_t gguf_lm_head_bytes = 0;
    // [40][3] raw bytes for one expert (gate, up, down) per layer; required
    // when gguf_format is true.
    const uint64_t (*gguf_expert_strides)[3] = nullptr;
    // ---- Phase 8E O2: elastic VMM KV cache ----
    // When true (and ctx > elastic_initial_tokens), the planner budgets only
    // the initially backed KV slice for hot-expert placement and records the
    // lendable tail capacity (elastic_hot_floor / elastic_cold_cap) needed
    // when the KV cache later grows to the full context. Default false keeps
    // the legacy plan bit-identical for existing callers.
    bool elastic_kv = false;
    int elastic_initial_tokens = 16384;
};

struct VramPlan {
    uint64_t dense_gdn_bytes = 0;
    uint64_t dense_qsa_bytes = 0;
    uint64_t dense_shared_bytes = 0;
    uint64_t dense_hc_bytes = 0;
    uint64_t dense_router_bytes = 0;
    uint64_t dense_ple_bytes = 0;
    uint64_t dense_total_bytes = 0;
    // Phase 5E MTP drafter: dense spine (~62.05 MiB: K=6 fc -> F16, layer-0
    // QSA/shared/HC Q8_0, router F16, norms) + 1 extra QSA INT8 KV layer.
    bool use_mtp = false;
    uint64_t mtp_dense_bytes = 0;
    uint64_t mtp_kv_cache_bytes = 0;
    uint64_t mtp_bytes = 0;
    uint64_t host_mtp_cold_int8_bytes = 0;  // 792 MiB pinned host layer-40 pool
    uint64_t lm_head_bytes = 0;
    int lm_head_bits = 5;
    bool embed_bf16 = false;
    uint64_t kv_cache_bytes = 0;
    uint64_t gdn_state_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint64_t expert_bytes = 0;
    uint64_t cold_int8_expert_bytes = 0;
    int hot_per_layer = 0;
    int cold_per_layer = 0;
    uint64_t hot_experts_total = 0;
    uint64_t cold_experts_total = 0;
    uint64_t hot_experts_bytes = 0;
    uint64_t cold_int8_bytes = 0;
    uint64_t designed_vram_bytes = 0;
    uint64_t usable_vram_bytes = 0;
    uint64_t headroom_bytes = 0;
    // Phase 7A: GGUF budget (raw Q6_K lm_head, variable per-layer expert blocks).
    bool gguf_format = false;
    uint64_t gguf_expert_bytes_all = 0;  // hot arena bytes at 256/256
    int ctx_tokens = 0;
    int kv_pages_per_layer = 0;
    int max_seqs = 1;
    int max_T = 16;
    int kv_mode = 0;         // 0 INT8 1360B, 1 Q4Rot 720B, 2 K8V4Rot 976B, 3 K6V4Rot 848B, 4 K8V2Rot 784B, 5 K6V2Rot 656B
    uint64_t kv_bytes_per_cell = 0;  // per QSA layer (excl. page table)
    // Host memory (mmap views are file-backed, not anonymous)
    uint64_t host_ngram_mmap_bytes = 0;
    uint64_t host_embed_mmap_bytes = 0;
    // ---- Phase 8E O2: elastic VMM KV cache ----
    bool elastic_kv = false;
    int elastic_initial_tokens = 0;
    int elastic_hot_floor = 0;   // min hot slots/layer after tail eviction
    int elastic_cold_cap = 0;    // per-layer cold pool capacity (incl. lendable tail)
    uint64_t elastic_kv_vmm_initial_bytes = 0;  // 4 VMM KV arrays at initial_tokens
    uint64_t elastic_kv_vmm_full_bytes = 0;     // 4 VMM KV arrays at ctx_tokens
    uint64_t elastic_kv_plain_bytes = 0;        // full-size plain arrays (idx pools/rings)
    uint64_t elastic_kv_initial_bytes = 0;      // vmm_initial + plain + page tables
    uint64_t elastic_hot_mapped_bytes = 0;      // VMM-backed hot expert bytes
};

uint64_t q8_matrix_bytes(int O, int I, bool residual = false);

// P5B-4: total packed bytes for one dense matrix (weights + hi plane if any +
// per-32-block f16 scale table).
uint64_t dense_matrix_bytes(int O, int I, DenseQuant q);

// Phase 7A: exact 256-byte-aligned GGUF hot-expert arena bytes for `hot`
// resident experts per layer (gate, up, down raw GGUF block arrays per layer).
uint64_t gguf_hot_arena_bytes(const uint64_t (*expert_strides)[3], int hot);

// Phase 8E O2: elastic VMM backing helpers (2 MiB chunk granularity).
// VMM bytes = the 4 large per-layer KV arrays (k_pool, k_scale, v_pool,
// v_scale) rounded up to 2 MiB chunks per array per QSA layer.
uint64_t elastic_kv_vmm_bytes(int kv_mode, int tokens, int n_layers = 10);
// Full-size plain KV arrays (compact pooled idx_pool, idx_scale, raw ring and
// ring scales) for the full context.
uint64_t elastic_kv_plain_bytes(int kv_mode, int ctx_tokens, int n_layers = 10);
// VMM(backed_tokens) + plain(ctx_tokens); excludes the page tables.
uint64_t elastic_kv_backed_bytes(int kv_mode, int ctx_tokens, int backed_tokens,
                                 int n_layers = 10);
// VMM-backed hot-expert trellis/matrix bytes for `slots` per layer across 40
// layers (3 lendable arrays per layer, each rounded to 2 MiB chunks).
uint64_t elastic_expert_vmm_bytes(const uint64_t (*expert_strides)[3], int slots);

VramPlan plan_vram(const VramPlanConfig& cfg);

// Phase 7B-2: GGUF-only dense quant spec (4 chars: gdn_qkvz, gdn_out,
// qsa_qkv, qsa_o; each one of '4','5','6','8'). EXL3 keeps the locked 4565
// VramPlanConfig defaults untouched; GGUF applies kGgufDenseSpecDefault unless
// Q4_GGUF_DENSE_SPEC overrides it in citrus_engine.cu.
constexpr const char* kGgufDenseSpecDefault = "4586";  // P7B-2d2 locked (FP16 cold path)
bool parse_dense_spec(const char* spec, VramPlanConfig& cfg);
std::string dense_spec_string(const VramPlanConfig& cfg);

std::string vram_plan_json(const VramPlan& p);

}  // namespace q4
