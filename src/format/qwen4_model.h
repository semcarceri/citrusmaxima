#pragma once
// CitrusMaxima full Qwen4-35B-A3B EXL3 checkpoint schema + loader.
// Loads the exact HF/EXL3 tensor layout (40 trunk layers, embed, lm_head,
// ngram table, PLE, HC, routers, shared experts, 10,240 routed experts).
// Zero-copy views into mmap'd safetensors shards.

#include "format/gguf_loader.h"
#include "format/model.h"
#include "format/safetensors.h"
#include "kernels/cuda/moe_exl3.h"
#include "memory/elastic_kv.h"
#include "memory/vram_planner.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace q4 {

struct Qwen4Config {
    static constexpr int kHidden = 2048;
    static constexpr int kVocab = 248320;
    static constexpr int kLayers = 40;
    static constexpr int kExperts = 256;
    static constexpr int kTopK = 8;
    static constexpr int kMoeInter = 512;
    static constexpr int kSharedInter = 512;
    static constexpr int kHc = 4;
    static constexpr int kHcRank = 256;
    static constexpr int kFullDim = kHc * kHidden;  // 8192

    // QSA full attention
    static constexpr int kHeads = 16;
    static constexpr int kKvHeads = 2;
    static constexpr int kHeadDim = 256;
    static constexpr int kIndexerHeads = 4;
    static constexpr int kIndexerDim = 128;
    static constexpr int kIndexerBudget = 2048;
    static constexpr int kIndexerRatio = 4;
    static constexpr int kRopeNrot = 64;
    static constexpr float kRopeTheta = 1e7f;
    static constexpr int kRopeSection[4] = {11, 11, 10, 0};

    // Gated DeltaNet
    static constexpr int kGdnHeadsQk = 16;
    static constexpr int kGdnHeadsV = 32;
    static constexpr int kGdnDim = 128;
    static constexpr int kGdnConvK = 4;
    static constexpr int kGdnConvDim = 2 * kGdnHeadsQk * kGdnDim + kGdnHeadsV * kGdnDim;  // 8192
    static constexpr int kGdnValueDim = kGdnHeadsV * kGdnDim;                              // 4096

    // Layer-1 PLE / ngram
    static constexpr int kPleLayer = 1;
    static constexpr int kPleConvK = 4;
    static constexpr int kPleEmbedDim = 2048;
    static constexpr int kNgramSize = 3;
    static constexpr int kHeadsPerNgram = 8;
    static constexpr int kNgramHeads = 16;
    static constexpr int kNgramDim = 128;
    static constexpr int kNgramK = 8;
    static constexpr int kNgramShards = 128;
    static constexpr int64_t kNgramShardRows = 1250028;
    static constexpr int64_t kNgramRows = 160003584;
    static constexpr int kNgramRowWords = 1 + kNgramDim * kNgramK / 16;  // 65

    // Token embedding row ring codec (8 groups x 256 dims, K=6)
    static constexpr int kEmbedGroups = 8;
    static constexpr int kEmbedGroupDim = 256;
    static constexpr int kEmbedK = 6;
    static constexpr int kEmbedWordsPerGroup = 1 + kEmbedGroupDim * kEmbedK / 16;  // 97
    static constexpr int kEmbedWords = kEmbedGroups * kEmbedWordsPerGroup;         // 776

    static constexpr float kRmsEps = 1e-6f;
    static constexpr int kEosTokenId = 248044;
};

struct EmbedHost {
    // EXL3 4.17bpw ring codec (K=6 per 256-dim group): [vocab][776] int16
    // words (scale + 96-word ring per group) + [8][256] f16 +/-1 signs.
    // Kept for 4.17bpw backwards compatibility (weight_bf16 == nullptr).
    const uint16_t* trellis = nullptr;
    const uint16_t* signs = nullptr;
    // 4.00bpw-sc: plain BF16 [vocab][2048] (host mmap, 0 MiB VRAM); converted
    // BF16 -> FP32 row on lookup. Non-null selects this path.
    const uint16_t* weight_bf16 = nullptr;
    bool is_bf16() const { return weight_bf16 != nullptr; }
};

struct NgramHost {
    const uint16_t* head_bias = nullptr;       // [16][128] f16
    const int64_t* head_offsets = nullptr;     // [16]
    const int64_t* head_vocab_sizes = nullptr; // [16]
    const int64_t* layer_multipliers = nullptr; // [3]
    std::vector<const uint16_t*> shard_rows;   // [128] row 0 of each shard trellis
    // Phase 7A GGUF: shard 2 is `per_layer_token_embd.weight` ([128, 160003584]
    // Q8_0) with the per-head bias already folded into every row. Non-null
    // selects the plain Q8_0 row decoder (zero bias addition).
    const uint8_t* q8_rows = nullptr;
    int64_t q8_row_bytes = 0;   // 136 bytes (4 x 34-byte Q8_0 blocks)
    int64_t q8_rows_total = 0;  // 160003584
};

struct PleHost {
    const uint16_t* key_proj = nullptr;    // f16 [8192][2048]
    const uint16_t* value_proj = nullptr;  // f16 [2048][2048]
    const uint16_t* conv1d = nullptr;      // f16 [8192][4]
    const uint16_t* norm_key = nullptr;    // bf16 [8192] raw zero-centred
    const uint16_t* norm_query = nullptr;  // bf16 [8192]
    const uint16_t* norm_conv = nullptr;   // bf16 [8192]
    int layer_index = Qwen4Config::kPleLayer;
};

struct GdnLayerHost {
    Exl3MatrixHost in_proj_qkv;  // [I=2048, O=8192] K=8 (4.17bpw) | K=6 (4.00bpw-sc)
    Exl3MatrixHost in_proj_z;    // [I=2048, O=4096] K=8 | K=6
    Exl3MatrixHost out_proj;     // [I=4096, O=2048] K=8 | K=6
    // (see Q8MatrixGpu residual flags in loader/planner)
    const uint16_t* conv1d = nullptr;   // bf16 [8192][4]
    const uint16_t* A_log = nullptr;    // bf16 [32]
    const uint16_t* dt_bias = nullptr;  // bf16 [32]
    const uint16_t* in_proj_a = nullptr; // f16 [32][2048]
    const uint16_t* in_proj_b = nullptr; // f16 [32][2048]
    const uint16_t* norm = nullptr;      // bf16 [128] raw gamma (no +1 fold)
};

struct QsaLayerHost {
    Exl3MatrixHost q_proj;        // [I=2048, O=8192] K=8 (4.17bpw) | K=6 (4.00bpw-sc)
    Exl3MatrixHost k_proj;        // [I=2048, O=512] K=8 | K=6
    Exl3MatrixHost v_proj;        // [I=2048, O=512] K=8 | K=6
    Exl3MatrixHost o_proj;        // [I=4096, O=2048] K=8 | K=6
    Exl3MatrixHost index_qk_proj; // [I=2048, O=640] K=8 | K=6 ([q H_i*d_i; k d_i])
    const uint16_t* q_norm = nullptr;  // bf16 [256] zero-centred
    const uint16_t* k_norm = nullptr;  // bf16 [256]
    const uint16_t* iq_norm = nullptr; // bf16 [128]
    const uint16_t* ik_norm = nullptr; // bf16 [128]
};

struct SharedHost {
    Exl3MatrixHost gate_proj;  // [I=2048, O=512] K=8 (4.17bpw) | K=6 (4.00bpw-sc)
    Exl3MatrixHost up_proj;    // [I=2048, O=512] K=8 | K=6
    Exl3MatrixHost down_proj;  // [I=512, O=2048] K=8 | K=6
    const uint16_t* gate_weight = nullptr;  // f16 [2048] (shared_expert_gate)
};

struct Qwen4LayerHost {
    int index = 0;
    bool is_gdn = false;
    GdnLayerHost gdn;
    QsaLayerHost qsa;
    HcHost hc_attn;
    HcHost hc_mlp;
    SharedHost shared;
    const uint16_t* router = nullptr;  // f16 [256][2048]
    int expert_base = 0;               // index into Qwen4Model::experts
};

enum class ModelFormat : uint8_t { EXL3 = 0, GGUF = 1 };

struct GgufLmHeadHost {
    uint32_t ggml_type = 0;
    const uint8_t* raw = nullptr;
    uint64_t bytes = 0;
    uint64_t row_bytes = 0;
    int I = 0, O = 0;
};

struct GgufExpertGroupHost {
    uint32_t ggml_type = 0;
    uint64_t expert_stride_bytes = 0;
    const uint8_t* raw_ptr = nullptr;
    int n_experts = 0;
};

// Raw GGUF tensor view (mmap-backed, zero-copy). ne0 is the contiguous
// element dimension; for dense matrices rows = ne1 (output dim) and each row
// holds ne0 contiguous elements.
struct GgufTensorHost {
    uint32_t ggml_type = 0;
    const uint8_t* data = nullptr;
    uint64_t row_bytes = 0;
    uint64_t nbytes = 0;
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    int64_t ne2 = 1;
};

struct GgufGdnLayerHost {
    GgufTensorHost qkv_gate;    // combined q/k/v/z [12288, 2048] Q8_0
    GgufTensorHost out;         // ssm_out [2048, 4096] Q8_0 (v-head cols)
    GgufTensorHost beta_alpha;  // [64, 2048] BF16 (0..31 beta, 32..63 alpha)
    GgufTensorHost conv1d;      // [8192, 4] F32 (ne0=4 taps, ne1=8192 ch)
    GgufTensorHost ssm_a;       // [32] F32 = -exp(A_log)
    GgufTensorHost ssm_dt;      // [32] F32
    GgufTensorHost ssm_norm;    // [128] F32 raw gamma (no +1)
};

struct GgufQsaLayerHost {
    GgufTensorHost q, k, v, o;
    GgufTensorHost indexer_q, indexer_k;
    GgufTensorHost q_norm, k_norm, iq_norm, ik_norm;
};

struct GgufHcLayerHost {
    GgufTensorHost down_inject;  // [down rows; inject rows] Q8_0
    GgufTensorHost up;           // [8192, 256] Q8_0
    GgufTensorHost norm;         // [8192] F32 gamma = 1 + raw
};

struct GgufSharedHost {
    GgufTensorHost gate, up, down;
    GgufTensorHost gate_weight;
};

struct GgufLayerHost {
    bool is_gdn = false;
    GgufGdnLayerHost gdn;
    GgufQsaLayerHost qsa;
    GgufHcLayerHost hc_attn, hc_mlp;
    GgufSharedHost shared;
    GgufTensorHost router;  // [256, 2048] F32
    GgufExpertGroupHost gate_exps;
    GgufExpertGroupHost up_exps;
    GgufExpertGroupHost down_exps;
};

struct GgufModelHost {
    GgufFile file;
    GgufTensorHost embed;   // token_embd.weight [248320, 2048] BF16
    GgufLmHeadHost lm_head; // output.weight [248320, 2048] Q6_K
    GgufHcLayerHost head_hc; // down_inject holds output_hc_down [256, 8192]
    GgufTensorHost ple_key, ple_value, ple_conv1d;
    GgufTensorHost ple_norm_key, ple_norm_query, ple_norm_conv;
    GgufTensorHost ngram_rows;  // shard 2 per_layer_token_embd.weight Q8_0
    std::vector<GgufLayerHost> layers;  // 40
    // Owned canonical HF/EXL3-order PLE host copies (F16 weights, raw BF16
    // zero-centred norms) so the CPU PLE path and reference run unchanged.
    std::vector<uint16_t> ple_key_f16, ple_value_f16, ple_conv_f16;
    std::vector<uint16_t> ple_norm_key_raw, ple_norm_query_raw, ple_norm_conv_raw;
    // Owned PLE ngram metadata copied from the GGUF KV arrays.
    std::vector<int64_t> head_offsets;
    std::vector<int64_t> head_vocab_sizes;
    std::vector<int64_t> layer_multipliers;
    uint64_t consumed_tensors = 0;
    uint64_t unmapped_tensors = 0;
};

struct Qwen4Model {
    Qwen4Config cfg;
    ModelFormat format = ModelFormat::EXL3;
    SafetensorsCollection ckpt;
    std::unique_ptr<SafetensorsFile> ngram_file;  // holds ngram mmap alive
    EmbedHost embed;
    Exl3MatrixHost lm_head;  // [I=2048, O=248320] native EXL3 K=5 (4.17bpw) | K=6 (4.00bpw-sc)
    HcHost head_hc;          // no inject; down/up/norm
    PleHost ple;
    NgramHost ngram;
    std::vector<Qwen4LayerHost> layers;  // 40
    std::vector<ExpertHost> experts;     // 40 * 256, layer-major
    int n_gdn = 0, n_qsa = 0;
    int dense_bits = 0;      // uniform EXL3 rate K of the 260 dense matrices (6 or 8)
    uint64_t total_tensors = 0;
    // Phase 7A: GGUF host tensors (valid when format == GGUF).
    GgufModelHost gguf;
};

// Loads and validates every tensor of the Qwen4 checkpoint (EXL3 directory or
// GGUF v3 file). Auto-detects the format. No GPU work; host mmap views only.
bool load_qwen4_schema(const std::string& model_dir, Qwen4Model& out, std::string& err);

// Alias kept for callers that want an explicit open-by-path entry point.
bool open_qwen4_model(const std::string& path, Qwen4Model& out, std::string& err);

// W5A: EXL3 PLE n-gram shard mapping helpers (safetensors mmap). Mirrors the
// GGUF L1 page-policy / background prefault path: MADV_RANDOM avoids
// multi-MiB readahead on the random n-gram row table; prefetch warms the OS
// page cache and process page tables before the first request.
struct NgramPrefetchResult {
    bool ok = false;
    bool skipped = false;
    size_t bytes = 0;
    size_t resident_bytes = 0;
    double resident_frac = 0.0;
    std::string err;
};
bool advise_qwen4_ngram_mapping(const Qwen4Model& model, bool willneed);
NgramPrefetchResult prefetch_qwen4_ngram(const Qwen4Model& model, int nthreads,
                                         size_t chunk_bytes, bool skip_if_resident);
// Wave 7B: pin the n-gram shard span in host RAM (mlock) so randomly accessed
// rows never pay page-cache reclaim/page faults at long-context decode.
bool lock_qwen4_ngram_mapping(const Qwen4Model& model, size_t& locked_bytes,
                              std::string& err);

// ---- Phase 5E: native MTP sidecar (mtp4.safetensors, 3,131 tensors) ----
struct MtpLayerHost {
    QsaLayerHost qsa;
    HcHost hc_attn;
    HcHost hc_mlp;
    SharedHost shared;
    const uint16_t* router = nullptr;  // f16 [256][2048]
    int expert_base = 0;
};

struct MtpModel {
    std::unique_ptr<SafetensorsFile> file;      // mmap owner when payloads are aligned
    std::unique_ptr<uint8_t[]> aligned_data;    // owned realigned copy (mtp4 has an unpadded header)
    const uint16_t* pre_fc_norm_embedding = nullptr;  // BF16 [2048]
    const uint16_t* pre_fc_norm_hidden = nullptr;     // F16 [8192]
    Exl3MatrixHost fc_embedding;  // EXL3 K=6 [I=2048, O=2048]
    Exl3MatrixHost fc_hidden;     // EXL3 K=6 [I=2048, O=2048]
    MtpLayerHost layer0;          // exact QSA + attn/mlp HC + MoE (256 routed K=4)
    HcHost head_hc;               // mtp.hyper_connection_mixer (no inject)
    std::vector<ExpertHost> experts;  // 256 routed experts
    uint64_t total_tensors = 0;
};

// Loads <model_dir>/mtp4.safetensors zero-copy: validates all 3,131 tensors and
// every shape/dtype/mul1 marker. Host mmap views only, no GPU work.
bool load_mtp_schema(const std::string& model_dir, MtpModel& out, std::string& err);

// ---- Shared ring/embed/ngram row decoders (host, exact) ----
// Decodes one token-embedding row (E=2048) from the row ring codec into out[2048].
// References are in qwen4_model.cpp: scale + K=6 ring per 256-group, normalized
// H256, multiply by signs group. Implemented with a prebuilt 65536-entry LUT.
void embed_decode_row(const EmbedHost& embed, int token, float* out_2048);

// Decodes one 128-dim ngram ring row (row r in global table) plus head bias.
void ngram_decode_row(const NgramHost& ngram, int64_t row, int head, float* out_128);

// Builds the 65536-entry mul1 FP32 LUT (initialized on first use).
const float* mul1_lut_f32();

// ===========================================================================
// GPU resident model (40 layers) + parallel loader
// ===========================================================================

struct Q8MatrixGpu {
    int8_t* w = nullptr;       // packed mma fragments (packed=true) or [O][I] row-major
    uint16_t* scale = nullptr; // packed half2 [O/16][I/32][8] or [O][I/32] f16 bits
    // P5B-4: coalesced high-bit plane for packed Q5 (uint16_t[O/16][nb][32],
    // 1 sign bit/value) / Q6 (uint32_t[O/16][nb][32], 2 high bits/value).
    // Null for Q8/Q4.
    uint8_t* hi = nullptr;
    // Legacy residual fields kept only so dflash2.cpp (Phase 5B) still compiles;
    // always null in the clean Q8_0 path.
    uint8_t* wres = nullptr;
    uint16_t* rscale = nullptr;
    int I = 0, O = 0;
    // True: mma.sync.m16n8k32 packed layout (Qwen4 dense + HC + PLE).
    // False: row-major Q8_0 (DFlash2 draft weights, HC inject).
    bool packed = false;
    // P5B-4: dense quantization mode (Q8/Q4/Q5/Q6); packed modes Q4/Q5/Q6
    // share the m16n8k32 tile layout with lo4 uint2 fragments in w.
    DenseQuant quant = Q8;
};

struct F16MatrixGpu {
    uint16_t* w = nullptr;  // [O][I] row-major f16 bits
    int I = 0, O = 0;
};

struct Exl3Gpu {
    uint32_t* trellis = nullptr;  // [I/16][O/16][tile_words/2] u32
    uint16_t* suh = nullptr;      // f16 bits [I]
    uint16_t* svh = nullptr;      // f16 bits [O]
    int I = 0, O = 0, bits = 0;
    // Phase 7B: raw GGUF lm_head weights (Q6_K blocks) when is_gguf is true.
    // trellis/suh/svh stay null in that mode; O == vocab, I == 2048.
    bool is_gguf = false;
    const uint8_t* gguf_raw = nullptr;
    uint32_t gguf_type = 0;
    uint64_t gguf_row_bytes = 0;
};

struct GdnLayerGpu {
    // P5B-3B-1: qkv ([8192,2048]) and z ([4096,2048]) packed Q8_0 weights are
    // allocated as one contiguous [12288,2048] matrix (qkvz: same bytes, zero
    // extra VRAM) so a single fused GEMM launch computes both; qkv/z are views.
    Q8MatrixGpu qkvz;
    Q8MatrixGpu qkv, z, out;
    uint16_t* in_a = nullptr;   // f16 [32][2048]
    uint16_t* in_b = nullptr;   // f16 [32][2048]
    float* conv = nullptr;      // f32 [8192*4]
    float* A = nullptr;         // f32 [32] = -exp(A_log)
    float* dt = nullptr;        // f32 [32]
    float* norm = nullptr;      // f32 [128] raw gamma (no +1)
    float* rec_state = nullptr; // f32 [32][128][128]
    float* conv_state = nullptr; // f32 [8192][3] history (oldest first per channel)
};

struct QsaLayerGpu {
    int slot = 0;  // 0..9 index among QSA layers (page-table slice)
    Q8MatrixGpu q, k, v, o;
    uint16_t* index_qk = nullptr;  // f16 [640][2048]
    float* q_norm_g = nullptr;     // f32 [256] gamma=1+w
    float* k_norm_g = nullptr;     // f32 [256]
    float* iq_norm_g = nullptr;    // f32 [128]
    float* ik_norm_g = nullptr;    // f32 [128]
    // P5C-1: INT8 paged KV + indexer caches (symmetric int8 per 32 elements
    // with per-32 FP16 scales), fixed 128-token pages.
    int8_t* k_pool = nullptr;      // paged [pages][128][512] int8
    uint16_t* k_scale = nullptr;   // paged [pages][128][16] f16 scales
    int8_t* v_pool = nullptr;      // paged [pages][128][512] int8
    uint16_t* v_scale = nullptr;   // paged [pages][128][16] f16 scales
    // Phase 7C-5B: compact pooled indexer cache (72 B/pool for Q4): contiguous
    // [pool_slots] entries where slot j = pos>>2 holds the pooled key of the
    // pool ending at position 4j+3. Raw indexer keys live in a per-layer ring
    // (decode/tree) or the shared prefill scratch, never in paged memory.
    int8_t* idx_pool = nullptr;       // [max_pools][128/64/32 B] compact pooled keys
    uint16_t* idx_scale = nullptr;    // [max_pools][4] pooled f16 scales (8 B)
    int8_t* idx_ring = nullptr;       // [kQsaRawRing][128/64/32 B] raw ring
    uint16_t* idx_ring_sc = nullptr;  // [kQsaRawRing][4] raw f16 scales
};

struct SharedGpu {
    Q8MatrixGpu gate, up, down;  // P5a clean per-32-block Q8_0 (was FP16)
    uint16_t* gate_weight = nullptr;  // f16 [2048] (owned by router+gate matrix)
};

struct HcGpu {
    // P5A-Core: all 81 HC mixers quantized FP16 -> Q8_0 (+307 MiB VRAM).
    Q8MatrixGpu down;      // packed Q8_0: O=R=256, I=H=8192
    Q8MatrixGpu up;        // packed Q8_0: O=H=8192, I=R=256
    Q8MatrixGpu inject;    // row-major Q8_0: O=4, I=H=8192 (null for head)
    uint16_t* norm = nullptr;  // f16 [8192] raw zero-centred
};

// Host helper (also used by HC microbench/host-init): quantize row-major F16
// [O][I] to Q8_0 packed mma fragments (packed=true) or row-major (false).
void quantize_f16_matrix_to_q8_host(const uint16_t* src, int O, int I, int8_t* dst_w,
                                    uint16_t* dst_sc, bool packed);

struct GgufLmHeadGpu {
    uint8_t* raw = nullptr;     // Q6_K raw blocks [O][row_bytes]
    uint32_t ggml_type = 0;
    uint64_t bytes = 0;
    uint64_t row_bytes = 0;
    int I = 0, O = 0;
};

struct GgufMoeGpu {
    uint32_t gate_type = 0, up_type = 0, down_type = 0;
    uint64_t gate_stride = 0, up_stride = 0, down_stride = 0;
    uint8_t* gate = nullptr;  // [n_hot][gate_stride] hot GGUF blocks (L32 or raw)
    uint8_t* up = nullptr;
    uint8_t* down = nullptr;
    int n_hot = 0;
    // Phase 8B (O1): bit0 gate / bit1 up / bit2 down repacked into the
    // 128B-aligned L32 SoA layout (same bytes per expert, zero padding).
    uint32_t repack_mask = 0;
    std::vector<int> hot_ids;   // slot -> original expert id
    std::vector<int> cold_ids;  // slot -> original expert id
    // Host raw GGUF tensor base pointers for non-resident cold experts
    // (Phase 7B cold MoE reads: raw_ptr + expert_id * expert_stride_bytes).
    GgufExpertGroupHost cold_gate, cold_up, cold_down;
};

struct Qwen4LayerGpu {
    bool is_gdn = false;
    GdnLayerGpu gdn;
    QsaLayerGpu qsa;
    SharedGpu shared;
    HcGpu hc_attn, hc_mlp;
    uint16_t* router = nullptr;      // f16 [256][2048]
    GpuMoeWeights hot_moe;           // resident experts 0..hot_per_layer-1
    int hot_count = 0;
    int cold_base = 0;               // slot offset into host cold arrays
    int cold_count = 0;
    GgufMoeGpu gguf_moe;             // Phase 7A raw GGUF expert placement
};

struct Qwen4Gpu {
    VramPlan plan;
    bool is_gguf = false;                 // Phase 7B: GGUF checkpoint placement
    std::vector<Qwen4LayerGpu> layers;  // 40
    Exl3Gpu lm_head;
    GgufLmHeadGpu gguf_lm_head;         // Phase 7A: raw Q6_K lm_head blocks
    HcGpu head_hc;
    Q8MatrixGpu ple_key, ple_value;
    uint16_t* ple_conv = nullptr;         // f16 [8192*4]
    float* ple_norm_key = nullptr;        // f32 [8192] gamma=1+w
    float* ple_norm_query = nullptr;      // f32 [8192]
    float* ple_norm_conv = nullptr;       // f32 [8192]
    // Device arenas
    uint8_t* dense_arena = nullptr;
    uint8_t* lm_head_arena = nullptr;
    uint8_t* kv_arena = nullptr;
    uint8_t* gdn_state_arena = nullptr;
    uint8_t* hot_arena = nullptr;
    // ---- Phase 8E O2: elastic VMM KV + lendable hot-expert tail ----
    std::unique_ptr<ElasticKvAllocator> elastic;  // null in legacy mode
    uint8_t* hot_aux_arena = nullptr;  // EXL3 elastic: regular suh/svh arena
    bool kv_elastic = false;
    bool page_table_owned = false;     // page_table is a separate cudaMalloc
    bool cold_mmap = false;            // cold pool is a lazy MAP_NORESERVE arena
    void* cold_mmap_base = nullptr;
    size_t cold_mmap_bytes = 0;
    int32_t* page_table = nullptr;        // [10 * pages_per_layer]
    // Device compact slot maps [40][256] int16: hot_map/ cold_map
    // (hot_map[e] = hot VRAM slot or -1; cold_map[e] = host cold slot or -1).
    int16_t* hot_slot_map = nullptr;
    int16_t* cold_slot_map = nullptr;
    std::vector<int16_t> hot_slot_map_host;
    std::vector<int16_t> cold_slot_map_host;
    // Host-pinned cold-expert INT8-VNNI pool (EXL3) / FP16 pool (GGUF)
    int8_t* cold_w = nullptr;
    uint16_t* cold_scales = nullptr;
    int16_t* cold_rowsums = nullptr;
    uint16_t* cold_fp16 = nullptr;  // Phase 7B-2d2: GGUF row-major FP16 cold pool
    bool cold_pinned = false;
    bool cold_registered = false;  // cold_w owned by posix_memalign + cudaHostRegister
    uint64_t cold_bytes = 0;
};

struct Qwen4LoadStats {
    double schema_s = 0, plan_s = 0, alloc_s = 0, dense_pack_s = 0, dense_upload_s = 0;
    double lm_upload_s = 0, hot_upload_s = 0, cold_alloc_s = 0, cold_pack_s = 0;
    double total_s = 0;
    uint64_t mem_free_before = 0, mem_total = 0, mem_free_after = 0;
    uint64_t hot_experts_uploaded = 0, cold_experts_packed = 0;
};

bool load_qwen4_gpu(const Qwen4Model& model, const VramPlanConfig& cfg, Qwen4Gpu& gpu,
                    Qwen4LoadStats* stats, std::string& err);
void free_qwen4_gpu(Qwen4Gpu& gpu);

// Decoded embed row helper with the prebuilt LUT (already declared above).

}  // namespace q4
