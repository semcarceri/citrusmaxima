#pragma once
// Qwen4 QSA (Query-Sparse Attention) CUDA subsystem (sm_86).
// H=16, H_kv=2, D=256, IMRoPE n_rot=64 sections [11,11,10,0] theta=1e7,
// Lightning Indexer H_i=4 d_i=128 pool P=4 top-512 pools (=2048 cells) past
// 2048 tokens, INT8 paged KV + indexer cache (symmetric int8 with per-32
// element FP16 scales), online-softmax attention and sigmoid output gate.

#include "format/qwen4_model.h"
#include "kernels/cuda/dense_ops.h"
#include "kernels/cuda/tree_meta.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <string>

namespace q4 {

constexpr int kQsaTreeSlots = 10;

// Phase 5F-1: paged QSA KV + indexer cache formats (bytes/cell/layer):
//   kQsaKvInt8   (default) = INT8 per-32 symmetric: K 544 + V 544 + idx 272
//                            = 1360 B (100% backward compatible).
//   kQsaKvQ4Rot            = FWHT128-rotated per-32 symmetric Q4 (nibbles
//                            offset-binary q+8 in [-7..7], FP16 per-32 scale):
//                            K 288 + V 288 + idx 144 = 720 B.
//   kQsaKvK8V4Rot         = K INT8 rotated 544 + V Q4Rot 288 + idx Q4Rot 144
//                            = 976 B.
// Phase 5I-1 ultra-compact Hadamard-rotated modes:
//   kQsaKvK6V4Rot         = K Q6Rot (384+32) + V Q4Rot 288 + idx Q4Rot 144
//                            = 848 B.
//   kQsaKvK8V2Rot         = K INT8 rotated 544 + V Q2Rot 160 + idx Q2Rot 80
//                            = 784 B.
//   kQsaKvK6V2Rot         = K Q6Rot 416 + V Q2Rot 160 + idx Q2Rot 80
//                            = 656 B.
// Q6Rot packs 32 values as 16 B low nibbles (offset-binary u=q+32) + 8 B
// high 2 bits = 24 B/group, plus f16 per-32 scale (max_abs/31). Q2Rot is
// Lloyd-Max 2-bit Gaussian (levels +-0.4528, +-1.5104 sigma, sigma=sqrt(mean
// x^2) f16 scale): 8 B/group (4 vals/byte), plus f16 sigma.
// Phase 5K-2C-2 compact 3-bit Lloyd-Max Gaussian rotated modes:
//   kQsaKvK6V3Rot = K Q6Rot 384+32 = 416 + V Q3Rot 192+32 = 224 + idx Q4Rot
//                   128+16 = 144 => 784 B/cell.
//   kQsaKvK5V3Rot = K Q5Rot 320+32 = 352 + V Q3Rot 224 + idx Q4Rot 144
//                   => 720 B/cell.
// Q3Rot is Lloyd-Max 3-bit Gaussian (8 symmetric levels +-0.245094, +-0.756005,
// +-1.343909, +-2.151946 sigma; thresholds +-0.500550, +-1.049957, +-1.747928
// sigma; sigma=sqrt(mean x^2) f16): per 32 values 8 B low-2-bit codes (4 per
// byte) + 4 B high sign bits = 12 B/group + f16 sigma. Q5Rot is per-32
// symmetric uniform u=q+16 in [-15..15] with f16 scale max_abs/15: 16 B low
// nibbles + 4 B high bits = 20 B/group + f16 scale.
constexpr int kQsaKvInt8 = 0;
constexpr int kQsaKvQ4Rot = 1;
constexpr int kQsaKvK8V4Rot = 2;
constexpr int kQsaKvK6V4Rot = 3;
constexpr int kQsaKvK8V2Rot = 4;
constexpr int kQsaKvK6V2Rot = 5;
constexpr int kQsaKvK6V3Rot = 6;
constexpr int kQsaKvK5V3Rot = 7;

// Per-cell data bytes (excluding the per-32 f16 scale tables) for each cache.
inline uint64_t qsa_kv_k_bytes(int kv_mode) {
    switch (kv_mode) {
        case kQsaKvQ4Rot: return 256ull;    // 512 vals * 4b
        case kQsaKvK6V4Rot:
        case kQsaKvK6V2Rot:
        case kQsaKvK6V3Rot: return 384ull;  // 512 vals * 6b
        case kQsaKvK5V3Rot: return 320ull;  // 512 vals * 5b
        default: return 512ull;             // INT8
    }
}
inline uint64_t qsa_kv_v_bytes(int kv_mode) {
    switch (kv_mode) {
        case kQsaKvInt8: return 512ull;
        case kQsaKvK8V2Rot:
        case kQsaKvK6V2Rot: return 128ull;  // 512 vals * 2b
        case kQsaKvK6V3Rot:
        case kQsaKvK5V3Rot: return 192ull;  // 512 vals * 3b
        default: return 256ull;             // Q4
    }
}
// Phase 7C-5B TIER 1A-1: compact contiguous pooled indexer keys. The paged
// per-cell indexer arrays are gone: raw 128-dim indexer keys only live in a
// tiny per-layer raw ring (kQsaRawRing cells, decode/tree) or a shared chunk
// scratch (prefill), while only COMPLETE pooled keys are persisted, densely
// packed per pool (pool index j = pos>>2 for a pool ending at pos = 4j+3):
//   INT8  : 128 B data (raw indexer [raw128; pooled128] half layout -> pooled
//           key was 128 int8) + 4 f16 scales = 136 B/pool = 34 B/cell.
//   Q4Rot : 64 B packed nibbles + 4 f16 scales = 72 B/pool = 18 B/cell.
//   Q2Rot : 32 B codes + 4 f16 scales = 40 B/pool = 10 B/cell.
// This shrinks the indexer cache from 144 -> 18 B/cell (-87.5%) for the
// K6V4Rot-family modes (157.5 MiB saved at 128K, 315 MiB at 256K).
constexpr int kQsaRawRing = 32;
inline uint64_t qsa_kv_idx_key_bytes(int kv_mode) {
    switch (kv_mode) {
        case kQsaKvInt8: return 128ull;     // 128 int8
        case kQsaKvK8V2Rot:
        case kQsaKvK6V2Rot: return 32ull;   // 128 vals * 2b
        default: return 64ull;              // 128 vals * 4b (Q4)
    }
}
inline uint64_t qsa_kv_idx_raw_bytes(int kv_mode) {
    return qsa_kv_idx_key_bytes(kv_mode);
}
inline uint64_t qsa_kv_idx_pool_key_bytes(int kv_mode) {
    return qsa_kv_idx_key_bytes(kv_mode);
}
// One complete pooled key + its 4 per-32 f16 scales (8 B) per pool slot.
inline uint64_t qsa_kv_idx_pool_bytes(int kv_mode) {
    return qsa_kv_idx_pool_key_bytes(kv_mode) + 8ull;
}
inline uint64_t qsa_ring_bytes(int kv_mode) {
    return uint64_t(kQsaRawRing) * (qsa_kv_idx_raw_bytes(kv_mode) + 8ull);
}
// Exact per-layer bytes for a paged QSA layer: K/V paged cells + compact
// pooled indexer array + per-layer raw indexer ring. pool_slots must equal
// ctx_tokens/4 + 2 (matches QsaContext::max_pools; even -> 16B aligned).
inline uint64_t qsa_layer_kv_bytes(int kv_mode, uint64_t ctx_tokens) {
    const uint64_t pool_slots = ctx_tokens / 4ull + 2ull;
    return ctx_tokens * (qsa_kv_k_bytes(kv_mode) + 32ull) +
           ctx_tokens * (qsa_kv_v_bytes(kv_mode) + 32ull) +
           pool_slots * qsa_kv_idx_pool_bytes(kv_mode) + qsa_ring_bytes(kv_mode);
}
// Phase 8E O2: per-array byte sizes for one paged QSA layer at `tokens`
// positions (identical to the loader carve; used by the elastic VMM KV
// allocator and the planner). The identity vs qsa_layer_kv_bytes() is
// self-checked in qsa.cu.
struct QsaKvArraySizes {
    uint64_t k_pool = 0, k_scale = 0, v_pool = 0, v_scale = 0;
    uint64_t idx_pool = 0, idx_scale = 0, idx_ring = 0, idx_ring_sc = 0;
};
inline QsaKvArraySizes qsa_kv_array_sizes(int kv_mode, uint64_t tokens) {
    QsaKvArraySizes s;
    const uint64_t pool_slots = tokens / 4ull + 2ull;
    s.k_pool = tokens * qsa_kv_k_bytes(kv_mode);
    s.k_scale = tokens * 32ull;  // 16 f16 scales per cell
    s.v_pool = tokens * qsa_kv_v_bytes(kv_mode);
    s.v_scale = tokens * 32ull;
    s.idx_pool = pool_slots * qsa_kv_idx_pool_key_bytes(kv_mode);
    s.idx_scale = pool_slots * 8ull;
    s.idx_ring = uint64_t(kQsaRawRing) * qsa_kv_idx_raw_bytes(kv_mode);
    s.idx_ring_sc = uint64_t(kQsaRawRing) * 8ull;
    return s;
}
// Effective per-cell bytes (pooled indexer cost amortized over 4 cells).
inline uint64_t qsa_kv_bytes_per_cell(int kv_mode) {
    return qsa_kv_k_bytes(kv_mode) + 32ull + qsa_kv_v_bytes(kv_mode) + 32ull +
           qsa_kv_idx_pool_bytes(kv_mode) / 4ull;
}

struct QsaContext {
    int Tmax = 16;
    int max_ctx_tokens = 4096;
    int max_pools = 0;
    // P5F-1: cache format selector (kQsaKvInt8 default / Q4Rot / K8V4Rot).
    // All forward paths (decode, tree verify, chunked prefill) honor kv_mode;
    // 0 keeps the historical INT8 kernels byte-identical.
    int kv_mode = kQsaKvInt8;
    float* qg = nullptr;        // [Tmax][8192] q_proj output ([q256; gate256] per head)
    float* kproj = nullptr;     // [Tmax][512]
    float* vproj = nullptr;     // [Tmax][512]
    float* idx_qk = nullptr;    // [Tmax][640]
    float* qn = nullptr;        // [Tmax][16][256] normed+rope q
    float* qidx = nullptr;      // [Tmax][4][128] normed+rope indexer q
    float* gated = nullptr;     // [Tmax][4096] attention output * sigmoid(gate)
    int32_t* kept_cells = nullptr;  // [Tmax][2052]
    int32_t* kept_count = nullptr;  // [Tmax]
    int32_t* sel_pools = nullptr;   // [Tmax][512]
    int32_t* sel_count = nullptr;   // [Tmax]
    float* pool_scores = nullptr;   // [Tmax][max_pools]
    float* attn_partial = nullptr;  // [Tmax][16][splits][2+256]
    int32_t* pos_dev = nullptr;     // device scalar: current absolute pos0
    // Phase 8V: optional per-cell M-RoPE positions (t,h,w), cell-major
    // [max_ctx_tokens][3]. nullptr selects the exact text path (scalar
    // position = cell index, bit-identical to Phase 8F).
    const int32_t* mrope_pos3 = nullptr;
    // Multimodal decode RoPE offset (device scalar). Text decode tokens after a
    // multimodal prompt carry uniform (t,h,w) = slot + delta; decode/verify
    // kernels add *rope_pos_off to the RoPE scalar only (KV/pool slot indexing
    // stays on the un-offset position). Zero keeps text paths bit-identical.
    int32_t* rope_pos_off = nullptr;
    int attn_splits = 16;
    // Phase 7C-5B: shared large-M prefill raw indexer reach scratch (layers run
    // sequentially; sized for the full super-chunk pf_slice of 2048 tokens).
    // Allocated at context init (worst-case INT8 raw width) and reused by all
    // layers.
    int8_t* idx_raw_l = nullptr;       // [kIdxRawCap][128] bytes
    uint16_t* idx_raw_sc_l = nullptr;  // [kIdxRawCap][4] f16
    static constexpr int kIdxRawCap = 2048;
    // Phase 7C-5B TIER 1A-2 diagnostic (env Q4_PROBE_KV_LRU=1): per-layer /
    // per-round / per-token kept_cells capture for kept-cell LRU overlap study.
    int probe_enabled = 0;
    int probe_cap_rounds = 0;
    int32_t* probe_buf = nullptr;     // [10][cap][16][2052]
    int32_t* probe_counts = nullptr;  // [10][cap][16]
    int32_t* probe_round = nullptr;   // device scalar round counter
    // Caller-managed logical sequence length tracker (MTP exact KV cells).
    int seq_len = 0;
    // P5B-2D per-QSA-layer tree node K/V/raw-indexer/pooled-key scratch
    // (10 layers x 16 nodes); committed to the paged caches along the winning
    // path after verification (tree forward never mutates the KV cache).
    // P5C-1: scratch stores quantized int8 values + per-32 f16 scales so tree
    // attention/commit use bit-identical storage to the linear path.
    int8_t* k_tree = nullptr;          // [10][16][512] int8
    uint16_t* k_tree_sc = nullptr;     // [10][16][16] f16 (per-32 scales)
    int8_t* v_tree = nullptr;          // [10][16][512] int8
    uint16_t* v_tree_sc = nullptr;     // [10][16][16] f16
    int8_t* idx_tree = nullptr;        // [10][16][128] int8 raw indexer key
    uint16_t* idx_tree_sc = nullptr;   // [10][16][4] f16 (raw scales)
    int8_t* pool_tree = nullptr;       // [10][16][128] int8 pooled key
    uint16_t* pool_tree_sc = nullptr;  // [10][16][4] f16 (pooled scales)
    // P5C-2 large-M chunked prefill buffers (allocated only when chunk > 16).
    int max_M_l = 0;
    bool owns_l = false;
    float* qg_l = nullptr;       // [max_M_l][8192]
    float* kproj_l = nullptr;    // [max_M_l][512]
    float* vproj_l = nullptr;    // [max_M_l][512]
    float* idx_qk_l = nullptr;   // [max_M_l][640]
    float* qn_l = nullptr;       // [max_M_l][16][256]
    float* qidx_l = nullptr;     // [max_M_l][4][128]
    float* gated_l = nullptr;    // [max_M_l][4096]
    // P5C-2B large-M indexer/attention scratch (single-launch score/select/attn)
    // Pool scores are token-tiled to pool_scores_rows rows so the buffer (and
    // all select metadata) can alias unused GDN prefill buffers (0 extra VRAM).
    float* pool_scores_l = nullptr;   // [pool_scores_rows][max_pools]
    int pool_scores_rows = 0;
    int32_t* kept_cells_l = nullptr;  // [max_M][2052]
    int32_t* kept_count_l = nullptr;  // [max_M]
    int32_t* sel_pools_l = nullptr;   // [max_M][512]
    int32_t* sel_count_l = nullptr;   // [max_M]
    bool owns_aux = false;
    bool decode_overlaid = false;  // P5J: decode scratch carved from engine arena
};

// Per-layer pointers for the single-launch winning-path QSA cache commit.
struct QsaCommitDesc {
    int32_t nlayers = 0;
    int32_t start = 0;
    int kv_mode = kQsaKvInt8;  // P5F-1 cache format of tree scratch + pools
    RollbackPath path;
    const int8_t* k_tree = nullptr;
    const uint16_t* k_tree_sc = nullptr;
    const int8_t* v_tree = nullptr;
    const uint16_t* v_tree_sc = nullptr;
    const int8_t* idx_tree = nullptr;
    const uint16_t* idx_tree_sc = nullptr;
    const int8_t* pool_tree = nullptr;
    const uint16_t* pool_tree_sc = nullptr;
    int8_t* k_pool[kQsaTreeSlots] = {};
    uint16_t* k_scale[kQsaTreeSlots] = {};
    int8_t* v_pool[kQsaTreeSlots] = {};
    uint16_t* v_scale[kQsaTreeSlots] = {};
    int8_t* idx_pool[kQsaTreeSlots] = {};
    uint16_t* idx_scale[kQsaTreeSlots] = {};
    int8_t* idx_ring[kQsaTreeSlots] = {};
    uint16_t* idx_ring_sc[kQsaTreeSlots] = {};
    const int32_t* page_table[kQsaTreeSlots] = {};
};

bool qsa_context_init(QsaContext& c, int Tmax, int max_ctx_tokens, cudaStream_t stream,
                      std::string& err);
void qsa_context_free(QsaContext& c);
// P5J: decode-scratch overlay helpers (engine prefill arena aliasing). Rebinds
// all T<=16 decode buffers (not pos_dev) into `base`; returns end pointer.
uint64_t qsa_decode_overlay_bytes(const QsaContext& c);
void* qsa_decode_overlay_rebind(QsaContext& c, void* base);

// Forward one QSA layer for T tokens at absolute positions pos0..pos0+T-1 of a
// single sequence. Appends K/V/raw indexer keys to the paged caches, completes
// any pools ending in this chunk, runs indexer top-512 selection, attention,
// output gate, and o_proj into y_out [T][2048].
// page_table: per-layer page table [pages] (logical -> physical page).
void qsa_forward_launch(const QsaLayerGpu& W, const int32_t* page_table, int pages,
                        const float* x, int T, int pos0, QsaContext& c,
                        const DenseScratch& dense, float* y_out, cudaStream_t stream);

// Graph-capturable variant: positions come from c->pos_dev (updated by the
// caller on-stream before replay). compute_pool_scores selects whether the
// indexer scoring kernel is included in the stream sequence.
void qsa_forward_launch_dev(const QsaLayerGpu& W, const int32_t* page_table, int pages,
                            const float* x, int T, QsaContext& c, const DenseScratch& dense,
                            float* y_out, bool compute_pool_scores, cudaStream_t stream);

// P5C-2 large-M (T>16) prefill path: separate large projection/query buffers,
// tiled indexer pool-score kernel (16 queries share each loaded pooled-key
// block), and per-16-token select+attention batches reusing the T<=16 scratch.
bool qsa_prefill_scratch_init(QsaContext& c, int max_M, cudaStream_t stream,
                              std::string& err);
void qsa_prefill_scratch_free(QsaContext& c);
// Release the optional full-T pool-score prefill cache (allocated on demand
// only while free VRAM stays above the elastic headroom reserve).
void qsa_prefill_cache_release();
// Alias large-M QSA scratch into external scratch regions (engine shares with
// the GDN prefill context; GDN and QSA layers are mutually exclusive):
//   qg_buf >= max_M*8192 floats, gated_buf >= max_M*4096 floats,
//   rest_buf >= max_M*6272 floats carved into kproj/vproj/idx_qk/qn/qidx.
// aux_meta_buf (aux_meta_words int32-sized) holds kept_cells/sel_pools/counts;
// pool_buf (pool_words floats) holds the token-tiled pool_scores.
void qsa_prefill_scratch_alias(QsaContext& c, int max_M, float* qg_buf, float* gated_buf,
                               float* rest_buf, float* aux_meta_buf, size_t aux_meta_words,
                               float* pool_buf, size_t pool_words);
// Zero-allocation share of the large-M prefill scratch views from another
// initialized QSA context (e.g. MTP reusing the target engine's QSA prefill
// buffers; callers guarantee the two contexts never run concurrently).
void qsa_prefill_scratch_share(QsaContext& dst, const QsaContext& src);
void qsa_forward_prefill_launch_dev(const QsaLayerGpu& W, const int32_t* page_table,
                                    int pages, const float* x, int T, int pos0,
                                    QsaContext& c, PrefillDenseScratch& dense, float* y_out,
                                    bool compute_pool_scores, cudaStream_t stream);

// P5B-2D tree verification variant: reads start/depth/parent from the device
// TreeMeta (captured as a tiny H2D memcpy in the tree graphs). Q/K/V/indexer
// rows are RoPE'd at pos = start + depth[t]; intra-tree visibility follows the
// node ancestor chains / mask; tree K/V is written to per-layer scratch and
// committed to the paged cache only along the winning path.
void qsa_forward_tree_launch_dev(const QsaLayerGpu& W, const int32_t* page_table, int pages,
                                 const float* x, int T, QsaContext& c, const DenseScratch& dense,
                                 float* y_out, bool compute_pool_scores,
                                 const TreeMeta* meta_dev, cudaStream_t stream);

// Writes the winning path's tree K/V/raw-indexer/pooled keys into the paged
// KV caches at absolute positions start..start+produced-1 (all QSA layers).
void qsa_tree_commit_launch(const QsaCommitDesc& desc, cudaStream_t stream);

}  // namespace q4
