#pragma once
// AVX-512 host-side expert matvec for MoE cache misses (Xeon W-11955M).
// Falls back to scalar m5::matvec_ref when AVX-512 is unavailable.
#include <cstddef>
#include <cstdint>

namespace m5 {

bool host_avx512_available();

// y[N] = alpha * (W[K,N] * x) with optional clamped_relu2 on output.
// Supports IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S (other types fall back to matvec_ref).
void host_matvec_avx512(uint32_t type, const uint8_t* W, uint64_t row_bytes, int64_t K,
                        int64_t N, const float* x, float* y, float alpha = 1.f,
                        bool act = false);

// Full routed expert: eup = act(up * x); edown = down * eup; acc += w * edown.
void host_expert_forward(uint32_t up_type, const uint8_t* up_w, uint64_t up_row_bytes,
                         uint32_t down_type, const uint8_t* down_w, uint64_t down_row_bytes,
                         int64_t K, int64_t N, const float* x, float* eup, float* edown,
                         float* acc, float w, int nthreads = 0);

// Batch of routed-expert jobs for one layer (same quant types across experts):
// eup_batch/edown_batch are caller-provided scratch of sizes njobs*N, njobs*K.
// Accumulates into acc_flat[M*K]; job_tok[j] in [0,M) selects the token row.
// Jobs with identical expert pointers are grouped (up to 8 tokens) so weights
// are decoded once and shared across those tokens. Accumulation per token is
// deterministic (ascending job index), independent of thread count/grouping.
void host_experts_layer(uint32_t up_type, uint64_t up_row_bytes, uint32_t down_type,
                        uint64_t down_row_bytes, int64_t K, int64_t N, int M, int njobs,
                        const uint8_t* const* up_ptrs, const uint8_t* const* down_ptrs,
                        const float* const* xs, const float* wts, const int* job_tok,
                        float* acc_flat, float* eup_batch, float* edown_batch,
                        int nthreads = 0);

// Convenience batch API for M tokens (1..8; larger M falls back per job) that
// all route to the SAME expert weights: decodes weights once per row and
// applies them to all M token vectors. Each token's input is xs[t] (length K);
// wts[t] is the routing weight. Accumulates wts[t]*down(act(up(xs[t]))) into
// acc_flat[t*K + r] (beta=1: caller pre-initialises acc_flat). eup_scratch and
// edown_scratch are optional (pass nullptr to use thread-local scratch);
// otherwise they must hold M*N and M*K floats. Deterministic per token and
// thread-safe (scratch is thread_local when null).
void host_expert_batch(uint32_t up_type, const uint8_t* up_w, uint64_t up_row_bytes,
                       uint32_t down_type, const uint8_t* down_w, uint64_t down_row_bytes,
                       int64_t K, int64_t N, int M, const float* const* xs, const float* wts,
                       float* acc_flat, float* eup_scratch = nullptr,
                       float* edown_scratch = nullptr, int nthreads = 0);

// ---------------------------------------------------------------------------
// [PROTOTYPE / G1 experiment] Column-major nibble-packed down projection.
// Packs an IQ3_S / IQ3_XXS / IQ2_S down tensor (K output rows x N input cols,
// N/256 blocks, K%32==0, N%256==0) into a column-tile layout with 4-bit
// signed grid-level codes per weight (column-major, 32-row chunks) plus odd
// scale and fp16 block-scale metadata. Enables skipping input columns whose
// quantised activation is zero. Not wired into host_experts_layer.
// Returns required bytes (0 if unsupported dims/type).
size_t host_down_repack_bytes(uint32_t down_type, int64_t K, int64_t N);
bool host_down_repack_pack(uint32_t down_type, const uint8_t* W, uint64_t row_bytes,
                           int64_t K, int64_t N, uint8_t* out, size_t out_bytes);
// mt (1..4) tokens routed to the same expert: ys[t][K] = down * xs[t][N]
// (raw projection, before routing weight). Bit-exact with the current VNNI
// down kernel (host_down_dense_mt / host_matvec_avx512 act=false).
void host_down_repack_mt(uint32_t down_type, const uint8_t* packed, int64_t K, int64_t N,
                         int mt, const float* const* xs, float* const* ys, int nthreads = 0);
// Reference/benchmark helper: current-layout down kernel for 1..4 tokens
// sharing one expert (same arithmetic as host_experts_layer down phase).
void host_down_dense_mt(uint32_t down_type, const uint8_t* W, uint64_t row_bytes, int64_t K,
                        int64_t N, int mt, const float* const* xs, float* const* ys,
                        int nthreads = 0);
// Portable scalar references (m5_host_down_portable.cpp) used by the host-only
// m5_host_down_sidecar --verify path. Dense and packed variants use identical
// float arithmetic/accumulation order, so a lossless repack yields bit-exact
// outputs on any CPU.
void host_down_dense_ref(uint32_t down_type, const uint8_t* W, uint64_t row_stride, int64_t K,
                         int64_t N, int mt, const float* const* xs, float* const* ys);
void host_down_repack_ref(uint32_t down_type, const uint8_t* packed, int64_t K, int64_t N,
                          int mt, const float* const* xs, float* const* ys);

// ---------------------------------------------------------------------------
// Repacked-up sidecar ("M5UPSC01"): per expert row-major 4-bit nibble-code
// chunks (134 B per 256 weights = d2 + scale-nibbles4 + codes128) for IQ3_S /
// IQ3_XXS up matrices, enabling PRMT LUT decode instead of 512-entry table
// gathers on the host miss path.  Bit-identical integers/factors to the raw
// layout (verified by checksum on real experts).
// ---------------------------------------------------------------------------
constexpr uint32_t kHostUpSidecarVersion = 1;
constexpr uint32_t kHostUpChunkBytes = 134;  // d fp16 (2) + scale nibbles (4) + codes (128)
struct HostUpSidecarHeader {
    char magic[8];  // "M5UPSC01"
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t chunk_bytes;  // 134
    uint32_t reserved32;
    int64_t K;  // 768 (input cols per row)
    int64_t N;  // 4096 (rows)
    uint64_t table_offset;
    uint64_t table_entries;
    uint64_t data_offset;
    uint64_t total_bytes;
    uint64_t table_checksum;
    uint64_t reserved[3];
    char model_tag[64];
};
struct HostUpSidecarEntry {
    uint64_t offset;  // 0 = absent/fallback
    uint64_t reserved;
    uint32_t up_type;
    uint32_t flags;  // bit0 present
};
static_assert(sizeof(HostUpSidecarEntry) == 24, "up sidecar entry layout");
struct HostUpSidecar;
HostUpSidecar* host_up_sidecar_open(const char* path, int verify_manifest = 1);
void host_up_sidecar_close(HostUpSidecar* sc);
const HostUpSidecarHeader* host_up_sidecar_header(const HostUpSidecar* sc);
bool host_up_sidecar_verify_checksums(const HostUpSidecar* sc);
const uint8_t* host_up_sidecar_lookup(const HostUpSidecar* sc, int layer, int expert,
                                      uint32_t up_type, int64_t K, int64_t N);
// Pack one up expert tensor (rows N, K cols, block 256) into the M5UPSC01
// record layout (N * (K/256) * 134 bytes).  Supported types: IQ3_S, IQ3_XXS.
size_t host_up_pack_bytes(uint32_t up_type, int64_t K, int64_t N);
bool host_up_pack_record(uint32_t up_type, const uint8_t* W, uint64_t row_bytes, int64_t K,
                         int64_t N, uint8_t* out, size_t out_bytes);
// Reference row-dot of the packed layout for self-check/benchmark (MT tokens).
void host_up_packed_mt(uint32_t up_type, const uint8_t* packed, int64_t K, int64_t N,
                       int mt, const float* const* xs, float* const* ys, int nthreads = 0);

// ---------------------------------------------------------------------------
// Repacked-down sidecar format ("M5DNSC01"), mmap loader and integrated layer API.
//
// File layout (little-endian x86-64):
//   [0, header_bytes)                   HostDownSidecarHeader
//   [table_offset, table_offset+24*E)   E = num_layers*num_experts entries
//   [data_offset, total_bytes)          packed records, each record_bytes,
//                                       data_offset 4096-byte aligned; present
//                                       records are 4096-byte aligned as well
// Entry index = layer*num_experts + expert.  Missing experts have offset=0,
// down_type=0 and fall back to the dense GGUF mmap path.  Entry checksum is
// host_down_sidecar_checksum() over the record bytes; header table_checksum is
// the same function over the entry table bytes.
// ---------------------------------------------------------------------------
constexpr uint32_t kHostDownSidecarVersion = 1;
constexpr uint32_t kHostDownSidecarChecksumAlgo = 1;  // FNV1a64 word-mix (below)
constexpr uint32_t kHostDownSidecarFlagChecksums = 1u;

struct HostDownSidecarHeader {
    char magic[8];              // "M5DNSC01"
    uint32_t version;           // 1
    uint32_t header_bytes;      // sizeof(HostDownSidecarHeader)
    uint32_t flags;             // bit0: per-record checksums present
    uint32_t num_layers;        // model layer indexing space
    uint32_t num_experts;       // experts per layer (e.g. 512)
    uint32_t record_bytes;      // 138*K*(N/256), same for all supported types
    uint32_t checksum_algo;     // 1
    int64_t K;                  // latent (768)
    int64_t N;                  // expert hidden (4096)
    uint64_t table_offset;      // absolute file offset of entries
    uint64_t table_entries;     // num_layers*num_experts
    uint64_t data_offset;       // absolute file offset of first record (4096 aligned)
    uint64_t total_bytes;       // file size
    uint64_t table_checksum;    // checksum over entry table bytes
    uint64_t reserved[4];
    char model_tag[64];         // free-form (e.g. GGUF basename)
};

struct HostDownSidecarEntry {
    uint64_t offset;            // absolute file offset; 0 = absent/fallback
    uint64_t checksum;          // checksum of record bytes (0 if absent)
    uint32_t down_type;         // m5 QuantType; 0 if absent
    uint32_t flags;             // bit0 present, reserved otherwise
};
static_assert(sizeof(HostDownSidecarEntry) == 24, "sidecar entry layout");

uint64_t host_down_sidecar_checksum(const uint8_t* data, size_t bytes);

struct HostDownSidecar;  // opaque mmap handle

// Opens/maps a sidecar read-only. verify_manifest validates magic, version,
// dims, table checksum, and record bounds. Returns nullptr on failure with a
// message in err (if err && errlen).
HostDownSidecar* host_down_sidecar_open(const char* path, int verify_manifest = 1,
                                        char* err = nullptr, size_t errlen = 0);
void host_down_sidecar_close(HostDownSidecar* sc);
const HostDownSidecarHeader* host_down_sidecar_header(const HostDownSidecar* sc);
// Returns pointer to the packed record for (layer, expert) only when present
// and matching down_type/K/N; otherwise nullptr (caller falls back to dense).
const uint8_t* host_down_sidecar_lookup(const HostDownSidecar* sc, int layer, int expert,
                                        uint32_t down_type, int64_t K, int64_t N);
// Optional full verification of all present record checksums (reads file).
bool host_down_sidecar_verify_checksums(const HostDownSidecar* sc, char* err = nullptr,
                                        size_t errlen = 0);

// Engine integration entry point: identical semantics/arguments to
// host_experts_layer(...) plus sidecar routing metadata.  Up phase always uses
// the passed up_ptrs (GGUF mmap).  Down phase uses the repacked sidecar record
// for job j when sidecar contains (layer_index, job_expert_ids[j]), its type
// matches down_type and K/N, the job's down expert group size is <=4, and VNNI
// is available; otherwise that expert group falls back to the dense down
// path.  Outputs are bit-identical to host_experts_layer (verified maxdiff=0).
// job_expert_ids may be null when sidecar is null.  layer_index is M5Layer::index.
void host_experts_layer_down_repacked(
    uint32_t up_type, uint64_t up_row_bytes, uint32_t down_type, uint64_t down_row_bytes,
    int64_t K, int64_t N, int M, int njobs, const uint8_t* const* up_ptrs,
    const uint8_t* const* down_ptrs, const float* const* xs, const float* wts,
    const int* job_tok, const int* job_expert_ids, int layer_index,
    const HostDownSidecar* sidecar, float* acc_flat, float* eup_batch, float* edown_batch,
    int nthreads = 0, const HostUpSidecar* up_sidecar = nullptr);

}  // namespace m5
