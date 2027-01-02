// Muse Glimmer 1.5 30B GPU engine implementation (single CUDA TU).
#include "mg/mg_gpu.h"

#include "mg/mg_fast_decode.cuh"
#include "mg/mg_fast_kv_decode.cuh"
#include "mg/mg_fast_kv_decode_v2.cuh"
#include "mg/mg_fast_ops.cuh"
#include "mg/mg_fast_verify.cuh"
#include "mg/mg_fast_verify_s8rf.cuh"
#include "mg/mg_head.cuh"
#include "mg/mg_kernels.cuh"
#include "mg/mg_quant.cuh"
#include "mg/mg_s8_coarse_kernels.cuh"
#include "mg/mg_s8_quant.cuh"
#include "mg/mg_tc_s8_coarse_gemm.cuh"
#include "mg/mg_tc_attn.cuh"
#include "mg/mg_tc_blocked_gemm.cuh"
#include "mg/mg_tc_f16acc_gemm.cuh"
#include "mg/mg_tc_gemm.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mg {

namespace {

constexpr int kProfPairs = 24000;

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

bool check_cuda(const char* where, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(where) + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool cuda_alloc(void** p, size_t bytes, const char* name, std::string& err) {
    if (bytes == 0) {
        *p = nullptr;
        return true;
    }
    cudaError_t e = cudaMalloc(p, bytes);
    if (e != cudaSuccess) {
        err = std::string("cudaMalloc ") + name + " (" + std::to_string(bytes) +
              " B): " + cudaGetErrorString(e);
        *p = nullptr;
        return false;
    }
    return true;
}

struct DevMat {
    const uint8_t* d = nullptr;
    uint32_t type = 0;
    int64_t rows = 0;  // output rows N
    int64_t cols = 0;  // input cols K (continuous dim ne0)
};

struct DevLayer {
    const float* attn_norm = nullptr;
    const float* post_attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* post_ffn_norm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    DevMat q, k, v, gate, o, ffn_gate, ffn_up, ffn_down;
};

// ---------------------------------------------------------------------------
// type dispatch wrappers
// ---------------------------------------------------------------------------
template <int QT>
void launch_dequant_f16_t(const uint8_t* src, int64_t nelems, __half* dst,
                          cudaStream_t stream) {
    const int64_t chunks = nelems / 8;
    const int blocks = int((chunks + 255) / 256);
    cu::dequant_to_f16_kernel<QT><<<blocks, 256, 0, stream>>>(src, nelems, dst);
}

template <int QT>
void launch_dequant_f32_t(const uint8_t* src, int64_t nelems, float* dst,
                          cudaStream_t stream) {
    const int64_t chunks = nelems / 8;
    const int blocks = int((chunks + 255) / 256);
    cu::dequant_to_f32_kernel<QT><<<blocks, 256, 0, stream>>>(src, nelems, dst);
}

template <int QT>
void launch_dequant_f16_blk_t(const uint8_t* src, __half* dst, int O, int K,
                              cudaStream_t stream) {
    const int gx = (K + 2047) / 2048;  // 256 threads x 8 elements per row-chunk block
    cu::dequant_to_f16_blocked_kernel<QT>
        <<<dim3(gx, O), 256, 0, stream>>>(src, dst, O, K);
}

#define MG_DISPATCH_QT(type, fn, ...)                                                        \
    switch (type) {                                                                          \
        case T_F32: fn<T_F32>(__VA_ARGS__); break;                                           \
        case T_F16: fn<T_F16>(__VA_ARGS__); break;                                           \
        case T_BF16: fn<T_BF16>(__VA_ARGS__); break;                                         \
        case T_Q8_0: fn<T_Q8_0>(__VA_ARGS__); break;                                         \
        case T_Q2_0: fn<T_Q2_0>(__VA_ARGS__); break;                                         \
        case T_Q2_K: fn<T_Q2_K>(__VA_ARGS__); break;                                         \
        case T_Q3_K: fn<T_Q3_K>(__VA_ARGS__); break;                                         \
        case T_Q4_K: fn<T_Q4_K>(__VA_ARGS__); break;                                         \
        case T_IQ2_XXS: fn<T_IQ2_XXS>(__VA_ARGS__); break;                                   \
        case T_IQ2_XS: fn<T_IQ2_XS>(__VA_ARGS__); break;                                     \
        case T_IQ3_XXS: fn<T_IQ3_XXS>(__VA_ARGS__); break;                                   \
        case T_IQ1_S: fn<T_IQ1_S>(__VA_ARGS__); break;                                       \
        case T_IQ3_S: fn<T_IQ3_S>(__VA_ARGS__); break;                                       \
        case T_IQ2_S: fn<T_IQ2_S>(__VA_ARGS__); break;                                       \
        case T_IQ4_XS: fn<T_IQ4_XS>(__VA_ARGS__); break;                                     \
        case T_IQ1_M: fn<T_IQ1_M>(__VA_ARGS__); break;                                       \
        default: break;                                                                      \
    }

void launch_dequant_f16(uint32_t type, const uint8_t* src, int64_t nelems, __half* dst,
                        cudaStream_t stream) {
    MG_DISPATCH_QT(type, launch_dequant_f16_t, src, nelems, dst, stream);
}
void launch_dequant_f32(uint32_t type, const uint8_t* src, int64_t nelems, float* dst,
                        cudaStream_t stream) {
    MG_DISPATCH_QT(type, launch_dequant_f32_t, src, nelems, dst, stream);
}
void launch_dequant_f16_blk(uint32_t type, const uint8_t* src, __half* dst, int O, int K,
                            cudaStream_t stream) {
    MG_DISPATCH_QT(type, launch_dequant_f16_blk_t, src, dst, O, K, stream);
}

template <int QT>
void launch_gemv_t(const uint8_t* W, int64_t N, int64_t K, const float* x, float* y,
                   cudaStream_t stream) {
    const int blocks = int((N + 7) / 8);
    cu::gemv_kernel<QT><<<blocks, 256, 0, stream>>>(W, N, K, x, y);
}
void launch_gemv(uint32_t type, const uint8_t* W, int64_t N, int64_t K, const float* x,
                 float* y, cudaStream_t stream) {
    MG_DISPATCH_QT(type, launch_gemv_t, W, N, K, x, y, stream);
}

template <int QT, bool SMEMTAB>
void fd_gemv_qt(const uint8_t* W, int64_t N, int64_t K, const int8_t* qx, const float* dx,
                const float* sx8, float* y, cudaStream_t stream) {
    const int64_t rb = int64_t(row_bytes(QT, uint64_t(K)));
    // Lane-16 decode (16 elems/lane, shared metadata): +13..46% over lane-8.
    // Q3_K uses the 2-row-per-warp variant (runtime alignment split); all
    // other types use the 2-chunk-per-warp variant. Small-N projections keep
    // the split-K lane-8 kernel for occupancy.
    if (N > 512 && (K % 256) == 0) {
        if constexpr (QT == T_Q3_K) {
            fd::launch_gemv16<QT>(W, N, K, qx, dx, sx8, y, SMEMTAB, stream);
        } else {
            fd::launch_gemv16c<QT>(W, N, K, qx, dx, sx8, y, SMEMTAB, stream);
        }
        return;
    }
    if (N <= 512) {
        fd::gemv_q8_splitk_kernel<QT><<<int(N), 128, 0, stream>>>(W, rb, N, K, qx, dx, sx8, y);
    } else {
        const int blocks = int((N + 15) / 16);
        const int smem = SMEMTAB ? fd::kTabBytes<QT>() : 0;
        fd::gemv_q8_kernel<QT, 2, 8, SMEMTAB, true>
            <<<blocks, 256, smem, stream>>>(W, rb, N, K, qx, dx, sx8, y);
    }
}
void fd_gemv(uint32_t type, const uint8_t* W, int64_t N, int64_t K, const int8_t* qx,
             const float* dx, const float* sx8, float* y, cudaStream_t stream) {
    switch (type) {
        case T_Q8_0: fd_gemv_qt<T_Q8_0, false>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_Q2_0: fd_gemv_qt<T_Q2_0, true>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_Q2_K: fd_gemv_qt<T_Q2_K, false>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_Q3_K: fd_gemv_qt<T_Q3_K, false>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_Q4_K: fd_gemv_qt<T_Q4_K, false>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_IQ2_XXS: fd_gemv_qt<T_IQ2_XXS, true>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_IQ2_XS: fd_gemv_qt<T_IQ2_XS, true>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_IQ3_XXS: fd_gemv_qt<T_IQ3_XXS, true>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_IQ1_S: fd_gemv_qt<T_IQ1_S, true>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_IQ3_S: fd_gemv_qt<T_IQ3_S, true>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_IQ2_S: fd_gemv_qt<T_IQ2_S, true>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_IQ4_XS: fd_gemv_qt<T_IQ4_XS, false>(W, N, K, qx, dx, sx8, y, stream); break;
        case T_IQ1_M: fd_gemv_qt<T_IQ1_M, true>(W, N, K, qx, dx, sx8, y, stream); break;
        default: break;
    }
}

// Verify GEMM dispatch (M = 2..16):
//   * fsr: register-fed INT8 TC kernel with warp-private SMEM tile
//     (mg_fast_verify_s8rf.cuh), exact against the M=1 dp4a GEMV contract.
//     It beats every alternative on all 13 quant types and on whole-body
//     M=16 verify at the locked profile (M6 gated A/B), and it is the only
//     shipped M=2..16 K%256==0 verify GEMM (the slower M5 Way-2 and M6 fv16
//     shuffle kernels were removed in M7 to cut compile time/ptxas work).
//   * fallback: MMA ver2 kernel when K % 256 != 0.
// M6 Rank 1: token-shared M=16 k8v4rot attention (mg_fast_kv_decode_v2.cuh).
// Default ON after the M6 A/B; MG_ATTN_V2=0 selects the legacy 2-token/CTA
// kernel for A/B comparison (value read once per process).
int attn_v2_env() {
    static const int v = [] {
        const char* e = std::getenv("MG_ATTN_V2");
        return e ? std::atoi(e) : 1;
    }();
    return v;
}

template <int QT>
void ver_gemm_t(const uint8_t* W, int64_t N, int64_t K, int T, const int8_t* qx,
                const float* dx, const float* sx8, float* y, float* scratch,
                cudaStream_t stream) {
    if ((K % 256) == 0) {
        fsr::launch_verify_rf<QT>(W, N, K, T, qx, dx, sx8, y, scratch, stream);
    } else {
        fv::launch_ver2_t<QT>(W, N, K, T, qx, dx, sx8, y, stream);
    }
}
void ver_gemm(uint32_t type, const uint8_t* W, int64_t N, int64_t K, int T, const int8_t* qx,
              const float* dx, const float* sx8, float* y, float* scratch,
              cudaStream_t stream) {
    switch (type) {
        case T_Q8_0: ver_gemm_t<T_Q8_0>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_Q2_0: ver_gemm_t<T_Q2_0>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_Q2_K: ver_gemm_t<T_Q2_K>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_Q3_K: ver_gemm_t<T_Q3_K>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_Q4_K: ver_gemm_t<T_Q4_K>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_IQ2_XXS: ver_gemm_t<T_IQ2_XXS>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_IQ2_XS: ver_gemm_t<T_IQ2_XS>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_IQ3_XXS: ver_gemm_t<T_IQ3_XXS>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_IQ1_S: ver_gemm_t<T_IQ1_S>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_IQ3_S: ver_gemm_t<T_IQ3_S>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_IQ2_S: ver_gemm_t<T_IQ2_S>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_IQ4_XS: ver_gemm_t<T_IQ4_XS>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        case T_IQ1_M: ver_gemm_t<T_IQ1_M>(W, N, K, T, qx, dx, sx8, y, scratch, stream); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------
// M3 DFlash-2 target hidden tap capture (layers [1,13,25,37,49]) and SWA ring
// snapshot/restore for speculative rollback.
// ---------------------------------------------------------------------------
constexpr int kTapRingRows = 2048;

__global__ void __launch_bounds__(256) tap_copy_kernel(
    const float* __restrict__ x, int T, int pos_scalar, const int* __restrict__ pos_dev,
    float* __restrict__ ring, int slot_idx) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int p0 = (pos_dev != nullptr) ? *pos_dev : pos_scalar;
    const int slot = (p0 + t) & (kTapRingRows - 1);
    const int tid = int(threadIdx.x);
    const float* src = x + size_t(t) * size_t(kHidden);
    float* dst = ring + (size_t(slot) * 5 + size_t(slot_idx)) * size_t(kHidden);
    // kHidden = 6656 = 1664 float4 (exact).
    for (int i = tid; i < kHidden / 4; i += 256) {
        *reinterpret_cast<float4*>(dst + size_t(i) * 4) =
            *reinterpret_cast<const float4*>(src + size_t(i) * 4);
    }
}

__global__ void __launch_bounds__(256) tap_copy_f16_kernel(
    const __half* __restrict__ x, int T, int pos_scalar, float* __restrict__ ring,
    int slot_idx) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int slot = (pos_scalar + t) & (kTapRingRows - 1);
    const int tid = int(threadIdx.x);
    const __half* src = x + size_t(t) * size_t(kHidden);
    float* dst = ring + (size_t(slot) * 5 + size_t(slot_idx)) * size_t(kHidden);
    for (int i = tid; i < kHidden; i += 256) dst[i] = __half2float(src[i]);
}

__global__ void __launch_bounds__(256) swa_snapshot_kernel(
    const uint16_t* __restrict__ swa, int n_swa, int pos0, int T, uint16_t* __restrict__ snap) {
    const int t = int(blockIdx.x);
    const int l = int(blockIdx.y);
    if (t >= T || l >= n_swa) return;
    const int slot = (pos0 + t) & (kSwaWindow - 1);
    const int tid = int(threadIdx.x);
    const uint16_t* base = swa + size_t(l) * 2 * size_t(kSwaWindow) * 256;
    uint16_t* dst = snap + (size_t(l) * 16 + size_t(t)) * 512;
    for (int i = tid; i < 512; i += 256) {
        const int h = i >> 8;
        const int d = i & 255;
        dst[i] = base[(size_t(h) * size_t(kSwaWindow) + size_t(slot)) * 256 + size_t(d)];
    }
}

__global__ void __launch_bounds__(256) swa_restore_kernel(
    uint16_t* __restrict__ swa, int n_swa, int pos0, int t_begin, int T,
    const uint16_t* __restrict__ snap) {
    const int t = t_begin + int(blockIdx.x);
    const int l = int(blockIdx.y);
    if (t >= T || l >= n_swa) return;
    const int slot = (pos0 + t) & (kSwaWindow - 1);
    const int tid = int(threadIdx.x);
    uint16_t* base = swa + size_t(l) * 2 * size_t(kSwaWindow) * 256;
    const uint16_t* src = snap + (size_t(l) * 16 + size_t(t)) * 512;
    for (int i = tid; i < 512; i += 256) {
        const int h = i >> 8;
        const int d = i & 255;
        base[(size_t(h) * size_t(kSwaWindow) + size_t(slot)) * 256 + size_t(d)] = src[i];
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------
struct MgGpu::Impl {
    const MgModel* model = nullptr;
    MgGpuOptions opts;
    cudaStream_t stream = nullptr;
    bool prof_on = false;

    // Profiler event pool.
    std::vector<cudaEvent_t> ev_start;
    std::vector<cudaEvent_t> ev_end;
    std::vector<MgStage> ev_stage;
    int prof_n = 0;

    // Weights (device copy of everything except token_embd).
    uint8_t* weights = nullptr;
    size_t weights_bytes = 0;
    DevLayer layers[kLayers];
    const uint8_t* output_w = nullptr;
    uint32_t output_type = 0;
    uint64_t output_row_bytes = 0;
    const float* output_norm = nullptr;
    const uint8_t* token_embd_host = nullptr;

    int max_chunk = 1024;
    int max_ctx = 8192;
    int head_block_rows = 4096;
    int swa_idx[kLayers];
    int glob_idx[kLayers];
    int n_swa = 0;
    int n_glob = 0;

    // Activation workspace.
    float* x_buf = nullptr;
    __half* h_f16 = nullptr;
    float* h_f32 = nullptr;
    float* q_buf = nullptr;
    float* k_buf = nullptr;
    float* v_buf = nullptr;
    float* gate_buf = nullptr;
    float* attn_out = nullptr;
    __half* act_f16 = nullptr;
    float* o_buf = nullptr;
    float* fg_buf = nullptr;
    float* fu_buf = nullptr;
    float* ffn_out = nullptr;
    float* xfin_f32 = nullptr;
    __half* xfin_f16 = nullptr;
    __half* cur_kv = nullptr;
    __half* scratch_f16 = nullptr;
    // M5 W8A8 coarse-group prefill scratch (allocated only when enabled).
    int8_t* s8_w = nullptr;     // blocked weight codes [ceil(O/128)][K/64][128][64]
    float* s8_sw = nullptr;     // blocked weight scales
    int8_t* s8_x = nullptr;     // blocked activation codes (BN=256)
    float* s8_sx = nullptr;     // blocked activation scales
    bool use_s8_prefill() const {
        return opts.prefill_s8_coarse && !opts.prefill_exact && !opts.prefill_f16acc;
    }
    int8_t* fd_qx = nullptr;   // fast-decode q8_1 activation codes [T][K]
    float* fd_dx = nullptr;    // q8_1 per-32 scales [T][K/32]
    float* fd_sx8 = nullptr;   // q8_1 exact per-8 float sums [T][K/8]
    uint8_t* head_soa = nullptr;   // IQ4_XS SoA head (lazy, 714 MB)
    bool head_soa_built = false;
    __half* q_rot_buf = nullptr;   // rotated Q fp16 [16][32][256]
    float* partial_dec_k8 = nullptr;  // [32][96][260]
    float* partial_ver_nat = nullptr; // [16][32][16][130]
    float* partial_ver_k8 = nullptr;  // [16][32][48][260]
    float* ver_split_scratch = nullptr;  // up to [48][16][512] / [4][16][8192] split-K partials
    float* verify_logits = nullptr;   // [16][kVocab] (lazy)
    int32_t* verify_argmax = nullptr; // [16]
    bool verify_bufs_ready = false;
    float* logits_blk = nullptr;
    float* logits_dev = nullptr;
    float* partial = nullptr;
    float* stats_max = nullptr;
    float* stats_sum = nullptr;
    float* stats_tgt = nullptr;
    int* pos_dev = nullptr;
    int* pos_host_pin = nullptr;
    float* embed_host_pin = nullptr;
    cudaGraphExec_t graph_decode = nullptr;
    cudaGraphExec_t graph_verify[17] = {};
    bool decode_graph_ready = false;
    bool verify_graph_ready[17] = {};
    bool capturing_graph = false;
    // Per-graph captured event pools (each graph owns its own event nodes so
    // multiple captured graphs never overwrite each other's profile slots).
    struct GraphProf {
        std::vector<cudaEvent_t> s;
        std::vector<cudaEvent_t> e;
        std::vector<MgStage> stage;
        int n_cap = 0;
        uint64_t launches = 0;
        bool ready = false;
    };
    GraphProf gprof_decode;
    GraphProf gprof_verify[17];
    GraphProf* cur_gp = nullptr;
    int32_t* targets_dev = nullptr;
    int32_t* argmax_idx_dev = nullptr;
    float* argmax_val_dev = nullptr;
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;
    // Number of [64] rows in rope_cos/rope_sin: max_ctx + 16 so the DFlash-2
    // drafter (which drafts up to 15 positions past the anchor) can share the
    // same table by pointer (0 extra VRAM).
    int rope_rows = 0;
    std::vector<float> host_embed;

    // KV caches.
    __half* swa_cache = nullptr;      // [n_swa][2][2048][256] half
    __half* glob_cache_fp16 = nullptr;  // [n_glob][2][max_ctx][256] half (fp16 mode)
    uint8_t* glob_cache_k8 = nullptr;   // [n_glob][max_ctx][416] bytes (k8v4 mode)
    // k8v4 lossless expansion scratch: aliases act_f16 (act_f16 is dead during
    // attention; allocation is max(blocked act_f16, 2*max_ctx*256*2)).
    __half* temp_cache = nullptr;

    // M3: DFlash-2 target hidden tap ring + SWA verify snapshot.
    bool taps_on = false;
    int tap_point = 0;  // diagnostic: 0=layer output,1=post-attn resid,2=layer input,3=attn-norm out,4=ffn-norm out
    float* tap_ring = nullptr;  // [2048][5][6656] F32
    int tap_slot[kLayers] = {};  // layer -> dflash slot (0..4) or -1
    uint16_t* swa_snap = nullptr;  // [n_swa][16][512] half
    int last_verify_pos = -1;
    int last_verify_T = 0;

    int pos = 0;
    uint64_t tokens_profiled = 0;

    // Prof helper methods (normal path + graph-captured event nodes).
    void ensure_gp(GraphProf& gp) {
        if (gp.ready) return;
        const int n = 1024;
        gp.s.resize(size_t(n));
        gp.e.resize(size_t(n));
        gp.stage.resize(size_t(n));
        for (int i = 0; i < n; ++i) {
            cudaEventCreate(&gp.s[size_t(i)]);
            cudaEventCreate(&gp.e[size_t(i)]);
        }
        gp.ready = true;
    }
    void free_gp(GraphProf& gp) {
        for (size_t i = 0; i < gp.s.size(); ++i) {
            if (gp.s[i]) cudaEventDestroy(gp.s[i]);
            if (gp.e[i]) cudaEventDestroy(gp.e[i]);
        }
        gp.s.clear();
        gp.e.clear();
        gp.stage.clear();
        gp.n_cap = 0;
        gp.launches = 0;
        gp.ready = false;
    }
    void pbegin(MgStage s) {
        if (!prof_on) return;
        if (capturing_graph) {
            if (!cur_gp) return;
            if (cur_gp->n_cap >= int(cur_gp->s.size())) return;
            cudaEventRecordWithFlags(cur_gp->s[size_t(cur_gp->n_cap)], stream,
                                     cudaEventRecordExternal);
            cur_gp->stage[size_t(cur_gp->n_cap)] = s;
            return;
        }
        if (prof_n >= kProfPairs) return;
        cudaEventRecord(ev_start[size_t(prof_n)], stream);
        ev_stage[size_t(prof_n)] = s;
    }
    void pend() {
        if (!prof_on) return;
        if (capturing_graph) {
            if (!cur_gp) return;
            if (cur_gp->n_cap >= int(cur_gp->e.size())) return;
            cudaEventRecordWithFlags(cur_gp->e[size_t(cur_gp->n_cap)], stream,
                                     cudaEventRecordExternal);
            ++cur_gp->n_cap;
            return;
        }
        if (prof_n >= kProfPairs) return;
        cudaEventRecord(ev_end[size_t(prof_n)], stream);
        ++prof_n;
    }
    void prof_flush(MgGpuMetrics& m) {
        if (!prof_on) return;
        cudaStreamSynchronize(stream);
        double total = 0.0;
        for (int i = 0; i < prof_n; ++i) {
            float ms = 0.f;
            cudaEventElapsedTime(&ms, ev_start[size_t(i)], ev_end[size_t(i)]);
            m.stage_ms[static_cast<int>(ev_stage[size_t(i)])] += double(ms);
            total += double(ms);
        }
        auto flush_gp = [&](GraphProf& gp) {
            if (gp.launches > 0 && gp.n_cap > 0) {
                const double mult = double(gp.launches);
                for (int i = 0; i < gp.n_cap; ++i) {
                    float ms = 0.f;
                    cudaEventElapsedTime(&ms, gp.s[size_t(i)], gp.e[size_t(i)]);
                    m.stage_ms[static_cast<int>(gp.stage[size_t(i)])] += double(ms) * mult;
                    total += double(ms) * mult;
                }
            }
            gp.launches = 0;
        };
        flush_gp(gprof_decode);
        for (int t = 0; t < 17; ++t) flush_gp(gprof_verify[t]);
        m.total_ms += total;
        prof_n = 0;
    }

    bool cuda_ok(const char* where, std::string& err) { return check_cuda(where, err); }

    void host_embed_norm_to(const uint32_t* tokens, int T, float* dst) {
        const int H = kHidden;
        for (int t = 0; t < T; ++t) {
            const uint32_t id = tokens[t];
            const uint16_t* row =
                reinterpret_cast<const uint16_t*>(token_embd_host + size_t(id) * H * 2);
            float* out = dst + size_t(t) * H;
#if defined(__AVX2__)
            // H = 6656 = 416 x 16 bf16 elements (exact multiple of 16).
            __m256 acc = _mm256_setzero_ps();
            for (int j = 0; j < H; j += 16) {
                const __m256i u =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + j));
                const __m256 f0 = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u)), 16));
                const __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u, 1)), 16));
                acc = _mm256_fmadd_ps(f0, f0, acc);
                acc = _mm256_fmadd_ps(f1, f1, acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            lo = _mm_add_ps(lo, hi);
            lo = _mm_hadd_ps(lo, lo);
            lo = _mm_hadd_ps(lo, lo);
            const float sum = _mm_cvtss_f32(lo);
            const float inv = 1.0f / sqrtf(sum / float(H) + kEpsPre);
            const __m256 vinv = _mm256_set1_ps(inv);
            for (int j = 0; j < H; j += 16) {
                const __m256i u =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + j));
                const __m256 f0 = _mm256_mul_ps(
                    _mm256_castsi256_ps(
                        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u)),
                                          16)),
                    vinv);
                const __m256 f1 = _mm256_mul_ps(
                    _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u, 1)), 16)),
                    vinv);
                _mm256_storeu_ps(out + j, f0);
                _mm256_storeu_ps(out + j + 8, f1);
            }
#else
            float sum = 0.f;
            for (int j = 0; j < H; ++j) {
                const float v = bf16_to_f32(row[j]);
                sum += v * v;
            }
            const float inv = 1.0f / sqrtf(sum / float(H) + kEpsPre);
            for (int j = 0; j < H; ++j) {
                out[j] = bf16_to_f32(row[j]) * inv;
            }
#endif
        }
    }    void host_embed_norm(const uint32_t* tokens, int T) {
        host_embed_norm_to(tokens, T, host_embed.data());
    }
    void set_pos_dev(int p) {
        *pos_host_pin = p;
        cudaMemcpyAsync(pos_dev, pos_host_pin, sizeof(int), cudaMemcpyHostToDevice, stream);
    }

    // Dequantize one matrix tensor to scratch FP16 and run the prefill TC GEMM.
    // exact: M1 row-major layout + tcg::f16_gemm_kernel (FP32 accumulate).
    // default: blocked layout + blk::gemm_kernel (128x256x32, FP32 accumulate).
    // prefill_f16acc: blocked layout + f16acc::launch_gemm (FP16 accumulate
    //                 with K_flush, diagnostic).
    void project_prefill(const DevMat& m, const __half* X, int M, float* Y,
                         MgStage gemm_stage) {
        const int O = int(m.rows);
        const int K = int(m.cols);
        if (use_s8_prefill()) {
            // M5 W8A8 coarse-group path: re-quantize the projection into the
            // blocked s8 scratch, then INT8-TC GEMM against the blocked s8
            // activation produced by the preceding norm/gate/SwiGLU stage.
            pbegin(MgStage::Dequant);
            s8c::launch_dequant_s8_blk(m.type, m.d, s8_w, s8_sw, O, K, opts.s8_group,
                                       stream);
            pend();
            pbegin(gemm_stage);
            if (opts.s8_magic)
                s8c::launch_gemm_magic(s8_w, s8_sw, s8_x, s8_sx, O, M, K, Y,
                                       opts.s8_group, stream);
            else
                s8c::launch_gemm(s8_w, s8_sw, s8_x, s8_sx, O, M, K, Y, opts.s8_group,
                                 stream);
            pend();
            return;
        }
        (void)X;
        pbegin(MgStage::Dequant);
        if (opts.prefill_exact)
            launch_dequant_f16(m.type, m.d, m.rows * m.cols, scratch_f16, stream);
        else
            launch_dequant_f16_blk(m.type, m.d, scratch_f16, O, K, stream);
        pend();
        pbegin(gemm_stage);
        if (opts.prefill_exact) {
            tcg::launch_f16_gemm(reinterpret_cast<const uint16_t*>(scratch_f16), O,
                                 reinterpret_cast<const uint16_t*>(X), M, K, Y, stream);
        } else if (opts.prefill_f16acc) {
            f16acc::launch_gemm(reinterpret_cast<const uint16_t*>(scratch_f16),
                                reinterpret_cast<const uint16_t*>(X), O, M, K, Y,
                                opts.k_flush, stream);
        } else {
            blk::launch_gemm(reinterpret_cast<const uint16_t*>(scratch_f16),
                             reinterpret_cast<const uint16_t*>(X), O, M, K, Y, stream);
        }
        pend();
    }

    bool layer_prefill(int l, int T, int p0, std::string& err) {
        const DevLayer& dl = layers[l];
        const bool swa = kSlidingWindowPattern[l];
        const bool exact = opts.prefill_exact;
        const bool s8p = use_s8_prefill();
        const bool tc_attn = !exact && !opts.attn_fp32_accum;
        // M8 prefix reuse: align TC-attention CTA grouping to the absolute
        // 8-token grid so any warm/partial chunk start is bit-identical to a
        // cold prefill from position 0 (q_skip == 0 when p0 is 8-aligned).
        const int q_skip = p0 & 7;
        const int H = kHidden;
        const int F = kFfn;
        const int QD = kQDim;
        const int64_t tQ = int64_t(T) * QD;
        const int64_t tF = int64_t(T) * F;

        if (taps_on && tap_point == 2 && tap_slot[l] >= 0) {
            tap_copy_kernel<<<T, 256, 0, stream>>>(x_buf, T, p0, nullptr, tap_ring,
                                                   tap_slot[l]);
        }
        pbegin(MgStage::AttnNorm);
        if (exact) {
            cu::centered_rmsnorm_kernel<true><<<T, 256, 0, stream>>>(x_buf, dl.attn_norm,
                                                                    h_f16, T, H, kEpsPre);
        } else if (s8p) {
            s8c::launch_attn_norm_s8(opts.s8_group, x_buf, dl.attn_norm, s8_x, s8_sx, T,
                                     stream);
        } else {
            cu::centered_rmsnorm_blk_kernel<<<T, 256, 0, stream>>>(x_buf, dl.attn_norm,
                                                                   h_f16, T, H, kEpsPre);
        }
        pend();
        if (taps_on && tap_point == 3 && tap_slot[l] >= 0 && !s8p) {
            tap_copy_f16_kernel<<<T, 256, 0, stream>>>(h_f16, T, p0, tap_ring, tap_slot[l]);
        }

        project_prefill(dl.q, h_f16, T, q_buf, MgStage::QkvgProj);
        project_prefill(dl.k, h_f16, T, k_buf, MgStage::QkvgProj);
        project_prefill(dl.v, h_f16, T, v_buf, MgStage::QkvgProj);
        project_prefill(dl.gate, h_f16, T, gate_buf, MgStage::QkvgProj);

        pbegin(MgStage::QkNormRope);
        {
            const int blocks_q = int((int64_t(T) * 32 + 7) / 8);
            const int blocks_k = int((int64_t(T) * 2 + 7) / 8);
            if (swa) {
                cu::qk_rmsnorm_rope_kernel<true><<<blocks_q, 256, 0, stream>>>(
                    q_buf, dl.q_norm, T, 32, p0, rope_cos, rope_sin, kEpsPre);
                cu::qk_rmsnorm_rope_kernel<true><<<blocks_k, 256, 0, stream>>>(
                    k_buf, dl.k_norm, T, 2, p0, rope_cos, rope_sin, kEpsPre);
            } else {
                cu::qk_rmsnorm_rope_kernel<false><<<blocks_q, 256, 0, stream>>>(
                    q_buf, dl.q_norm, T, 32, p0, nullptr, nullptr, kEpsPre);
                cu::qk_rmsnorm_rope_kernel<false><<<blocks_k, 256, 0, stream>>>(
                    k_buf, dl.k_norm, T, 2, p0, nullptr, nullptr, kEpsPre);
            }
            cu::pack_kv_kernel<<<T, 256, 0, stream>>>(k_buf, v_buf, cur_kv, T);
        }
        pend();

        if (swa) {
            pbegin(MgStage::AttnSwa);
            const int si = swa_idx[l];
            __half* base = swa_cache + size_t(si) * 2 * kSwaWindow * 256;
            if (tc_attn) {
                tca::launch_attn_tc(true, q_buf, reinterpret_cast<const uint16_t*>(base),
                                    kSwaWindow, reinterpret_cast<const uint16_t*>(cur_kv),
                                    T, p0, attn_out, stream, q_skip);
            } else {
                cu::attn_kernel<true, 1><<<T * 2, 256, 0, stream>>>(
                    q_buf, reinterpret_cast<const uint16_t*>(base), kSwaWindow,
                    reinterpret_cast<const uint16_t*>(cur_kv), T, p0, attn_out, nullptr, 1);
            }
            cu::kv_append_fp16_kernel<<<T, 256, 0, stream>>>(cur_kv, base, kSwaWindow, T,
                                                              p0, kSwaWindow);
            pend();
        } else {
            pbegin(MgStage::AttnGlobal);
            const int gi = glob_idx[l];
            if (opts.kv_mode == KvMode::Fp16) {
                __half* base = glob_cache_fp16 + size_t(gi) * 2 * max_ctx * 256;
                cu::kv_append_fp16_kernel<<<T, 256, 0, stream>>>(cur_kv, base, max_ctx, T,
                                                                  p0, 0);
                if (tc_attn) {
                    tca::launch_attn_tc(false, q_buf,
                                        reinterpret_cast<const uint16_t*>(base), max_ctx,
                                        nullptr, T, p0, attn_out, stream, q_skip);
                } else {
                    cu::attn_kernel<false, 1><<<T * 2, 256, 0, stream>>>(
                        q_buf, reinterpret_cast<const uint16_t*>(base), max_ctx, nullptr,
                        T, p0, attn_out, nullptr, 1);
                }
            } else {
                uint8_t* k8 = glob_cache_k8 + size_t(gi) * max_ctx * 416;
                cu::k8v4_quantize_kernel<<<T, 64, 0, stream>>>(cur_kv, k8, T, p0);
                cu::k8v4_expand_kernel<<<p0 + T, 64, 0, stream>>>(
                    k8, p0 + T, temp_cache, max_ctx);
                if (tc_attn) {
                    tca::launch_attn_tc(false, q_buf,
                                        reinterpret_cast<const uint16_t*>(temp_cache),
                                        max_ctx, nullptr, T, p0, attn_out, stream, q_skip);
                } else {
                    cu::attn_kernel<false, 1><<<T * 2, 256, 0, stream>>>(
                        q_buf, reinterpret_cast<const uint16_t*>(temp_cache), max_ctx,
                        nullptr, T, p0, attn_out, nullptr, 1);
                }
            }
            pend();
        }

        pbegin(MgStage::AttnGateOut);
        if (exact) {
            cu::attn_gate_sigmoid_kernel<true><<<int((tQ + 255) / 256), 256, 0, stream>>>(
                attn_out, gate_buf, act_f16, tQ);
        } else if (s8p) {
            s8c::launch_attn_gate_s8(opts.s8_group, attn_out, gate_buf, s8_x, s8_sx, T,
                                     QD, stream);
        } else {
            cu::attn_gate_sigmoid_blk_kernel<<<T, 256, 0, stream>>>(attn_out, gate_buf,
                                                                    act_f16, T, QD);
        }
        pend();
        project_prefill(dl.o, act_f16, T, o_buf, MgStage::AttnGateOut);

        pbegin(MgStage::PostAttnNorm);
        cu::post_norm_add_kernel<<<T, 256, 0, stream>>>(o_buf, dl.post_attn_norm, x_buf, T,
                                                        H, kEpsPost);
        pend();
        if (taps_on && tap_point == 1 && tap_slot[l] >= 0) {
            tap_copy_kernel<<<T, 256, 0, stream>>>(x_buf, T, p0, nullptr, tap_ring,
                                                   tap_slot[l]);
        }

        pbegin(MgStage::FfnNorm);
        if (exact) {
            cu::centered_rmsnorm_kernel<true><<<T, 256, 0, stream>>>(x_buf, dl.ffn_norm,
                                                                    h_f16, T, H, kEpsPre);
        } else if (s8p) {
            s8c::launch_attn_norm_s8(opts.s8_group, x_buf, dl.ffn_norm, s8_x, s8_sx, T,
                                     stream);
        } else {
            cu::centered_rmsnorm_blk_kernel<<<T, 256, 0, stream>>>(x_buf, dl.ffn_norm,
                                                                   h_f16, T, H, kEpsPre);
        }
        pend();
        if (taps_on && tap_point == 4 && tap_slot[l] >= 0 && !s8p) {
            tap_copy_f16_kernel<<<T, 256, 0, stream>>>(h_f16, T, p0, tap_ring, tap_slot[l]);
        }

        project_prefill(dl.ffn_gate, h_f16, T, fg_buf, MgStage::FfnGateUp);
        project_prefill(dl.ffn_up, h_f16, T, fu_buf, MgStage::FfnGateUp);
        pbegin(MgStage::FfnGateUp);
        if (exact) {
            cu::swiglu_kernel<true><<<int((tF + 255) / 256), 256, 0, stream>>>(fg_buf, fu_buf,
                                                                              act_f16, tF);
        } else if (s8p) {
            s8c::launch_swiglu_s8(opts.s8_group, fg_buf, fu_buf, s8_x, s8_sx, T, F, stream);
        } else {
            cu::swiglu_blk_kernel<<<T, 256, 0, stream>>>(fg_buf, fu_buf, act_f16, T, F);
        }
        pend();

        project_prefill(dl.ffn_down, act_f16, T, ffn_out, MgStage::FfnDown);

        pbegin(MgStage::PostFfnNorm);
        cu::post_norm_add_kernel<<<T, 256, 0, stream>>>(ffn_out, dl.post_ffn_norm, x_buf,
                                                        T, H, kEpsPost);
        pend();
        if (taps_on && tap_point == 0 && tap_slot[l] >= 0) {
            tap_copy_kernel<<<T, 256, 0, stream>>>(x_buf, T, p0, nullptr, tap_ring,
                                                   tap_slot[l]);
        }
        return cuda_ok("layer_prefill", err);
    }

    // Fast M=1 decode layer: q8_1 fused producers + dp4a GEMV, positions read
    // from pos_dev (graph safe).
    bool layer_decode_fast(int l, int next_l, std::string& err) {
        const DevLayer& dl = layers[l];
        const bool swa = kSlidingWindowPattern[l];
        const int F = kFfn;
        const int QD = kQDim;

        if (l == 0) {
            pbegin(MgStage::AttnNorm);
            fd::centered_rmsnorm_q8_kernel512<<<1, 512, 0, stream>>>(
                x_buf, dl.attn_norm, 1, fd_qx, fd_dx, fd_sx8);
            pend();
        }

        pbegin(MgStage::QkvgProj);
        fd_gemv(dl.q.type, dl.q.d, dl.q.rows, dl.q.cols, fd_qx, fd_dx, fd_sx8, q_buf,
                stream);
        fd_gemv(dl.k.type, dl.k.d, dl.k.rows, dl.k.cols, fd_qx, fd_dx, fd_sx8, k_buf,
                stream);
        fd_gemv(dl.v.type, dl.v.d, dl.v.rows, dl.v.cols, fd_qx, fd_dx, fd_sx8, v_buf,
                stream);
        fd_gemv(dl.gate.type, dl.gate.d, dl.gate.rows, dl.gate.cols, fd_qx, fd_dx, fd_sx8,
                gate_buf, stream);
        pend();

        pbegin(MgStage::QkNormRope);
        fd::launch_qk_norm_rope_pack(swa, q_buf, k_buf, v_buf, dl.q_norm, dl.k_norm, 1,
                                     pos_dev, rope_cos, rope_sin, cur_kv, stream);
        pend();

        if (swa) {
            pbegin(MgStage::AttnSwa);
            const int si = swa_idx[l];
            __half* base = swa_cache + size_t(si) * 2 * kSwaWindow * 256;
            fd::launch_kv_append_pos(cur_kv, base, kSwaWindow, 1, pos_dev, kSwaWindow,
                                     stream);
            const int S = 16;
            fkv::launch_attn_dec_nat(true, q_buf, reinterpret_cast<const uint16_t*>(base),
                                     kSwaWindow, pos_dev, S, partial, stream);
            cu::attn_combine_kernel<<<32, 128, 0, stream>>>(partial, S, attn_out);
            pend();
        } else {
            pbegin(MgStage::AttnGlobal);
            const int gi = glob_idx[l];
            if (opts.kv_mode == KvMode::Fp16) {
                __half* base = glob_cache_fp16 + size_t(gi) * 2 * max_ctx * 256;
                fd::launch_kv_append_pos(cur_kv, base, max_ctx, 1, pos_dev, 0, stream);
                int S = (max_ctx + 127) / 128;
                if (S < 8) S = 8;
                if (S > 64) S = 64;
                fkv::launch_attn_dec_nat(false, q_buf,
                                         reinterpret_cast<const uint16_t*>(base), max_ctx,
                                         pos_dev, S, partial, stream);
                cu::attn_combine_kernel<<<32, 128, 0, stream>>>(partial, S, attn_out);
            } else {
                uint8_t* k8 = glob_cache_k8 + size_t(gi) * max_ctx * 416;
                fd::launch_k8v4_quantize_pos(cur_kv, k8, 1, pos_dev, stream);
                fkv::launch_fwht_q_global(q_buf, q_rot_buf, 1, stream);
                int S = (max_ctx + 127) / 128;
                if (S < 48) S = 48;
                if (S > 96) S = 96;
                fkv::launch_attn_dec_k8v4(q_rot_buf, k8, pos_dev, S, partial_dec_k8,
                                          stream);
                fkv::launch_combine_fwht(partial_dec_k8, S, 1, attn_out, stream);
            }
            pend();
        }

        pbegin(MgStage::AttnGateOut);
        {
            const int nb = fd::q8_multi_blocks(QD);
            fd::attn_gate_sigmoid_q8_multi_kernel<<<dim3(nb, 1), 256, 0, stream>>>(
                attn_out, gate_buf, 1, QD, fd_qx, fd_dx, fd_sx8);
        }
        fd_gemv(dl.o.type, dl.o.d, dl.o.rows, dl.o.cols, fd_qx, fd_dx, fd_sx8, o_buf,
                stream);
        pend();

        pbegin(MgStage::PostAttnNorm);
        fd::postnorm_nextnorm_q8_kernel512<<<1, 512, 0, stream>>>(
            o_buf, dl.post_attn_norm, x_buf, dl.ffn_norm, 1, fd_qx, fd_dx, fd_sx8);
        pend();

        pbegin(MgStage::FfnGateUp);
        fd_gemv(dl.ffn_gate.type, dl.ffn_gate.d, dl.ffn_gate.rows, dl.ffn_gate.cols, fd_qx,
                fd_dx, fd_sx8, fg_buf, stream);
        fd_gemv(dl.ffn_up.type, dl.ffn_up.d, dl.ffn_up.rows, dl.ffn_up.cols, fd_qx, fd_dx,
                fd_sx8, fu_buf, stream);
        {
            const int nb = fd::q8_multi_blocks(F);
            fd::swiglu_q8_multi_kernel<<<dim3(nb, 1), 256, 0, stream>>>(
                fg_buf, fu_buf, 1, F, fd_qx, fd_dx, fd_sx8);
        }
        pend();

        pbegin(MgStage::FfnDown);
        fd_gemv(dl.ffn_down.type, dl.ffn_down.d, dl.ffn_down.rows, dl.ffn_down.cols, fd_qx,
                fd_dx, fd_sx8, ffn_out, stream);
        pend();

        pbegin(MgStage::PostFfnNorm);
        const float* next_w = (next_l >= 0) ? layers[next_l].attn_norm : output_norm;
        fd::postnorm_nextnorm_q8_kernel512<<<1, 512, 0, stream>>>(
            ffn_out, dl.post_ffn_norm, x_buf, next_w, 1, fd_qx, fd_dx, fd_sx8);
        pend();
        if (taps_on && tap_slot[l] >= 0) {
            tap_copy_kernel<<<1, 256, 0, stream>>>(x_buf, 1, 0, pos_dev, tap_ring,
                                                   tap_slot[l]);
        }
        return cuda_ok("layer_decode_fast", err);
    }

    bool layer_decode(int l, int pos_now, std::string& err) {
        const DevLayer& dl = layers[l];
        const bool swa = kSlidingWindowPattern[l];
        const int H = kHidden;
        const int F = kFfn;
        const int QD = kQDim;
        const int KD = kKVDim;
        (void)KD;

        pbegin(MgStage::AttnNorm);
        cu::centered_rmsnorm_kernel<false><<<1, 256, 0, stream>>>(x_buf, dl.attn_norm, h_f32,
                                                                  1, H, kEpsPre);
        pend();

        pbegin(MgStage::QkvgProj);
        launch_gemv(dl.q.type, dl.q.d, dl.q.rows, dl.q.cols, h_f32, q_buf, stream);
        launch_gemv(dl.k.type, dl.k.d, dl.k.rows, dl.k.cols, h_f32, k_buf, stream);
        launch_gemv(dl.v.type, dl.v.d, dl.v.rows, dl.v.cols, h_f32, v_buf, stream);
        launch_gemv(dl.gate.type, dl.gate.d, dl.gate.rows, dl.gate.cols, h_f32, gate_buf,
                    stream);
        pend();

        pbegin(MgStage::QkNormRope);
        cu::qk_rmsnorm_kernel<<<4, 256, 0, stream>>>(q_buf, dl.q_norm, 32, kEpsPre);
        cu::qk_rmsnorm_kernel<<<1, 256, 0, stream>>>(k_buf, dl.k_norm, 2, kEpsPre);
        if (swa) {
            cu::rope_kernel<<<4, 256, 0, stream>>>(q_buf, 1, 32, pos_now, rope_cos, rope_sin);
            cu::rope_kernel<<<1, 256, 0, stream>>>(k_buf, 1, 2, pos_now, rope_cos, rope_sin);
        }
        cu::pack_kv_kernel<<<1, 256, 0, stream>>>(k_buf, v_buf, cur_kv, 1);
        pend();

        if (swa) {
            pbegin(MgStage::AttnSwa);
            const int si = swa_idx[l];
            __half* base = swa_cache + size_t(si) * 2 * kSwaWindow * 256;
            const int nkeys = std::min(pos_now + 1, kSwaWindow);
            int S = (nkeys + 255) / 256;
            if (S < 8) S = 8;
            if (S > 16) S = 16;
            cu::attn_kernel<true, 2><<<2 * S, 256, 0, stream>>>(
                q_buf, reinterpret_cast<const uint16_t*>(base), kSwaWindow,
                reinterpret_cast<const uint16_t*>(cur_kv), 1, pos_now, attn_out, partial,
                S);
            cu::attn_combine_kernel<<<32, 128, 0, stream>>>(partial, S, attn_out);
            cu::kv_append_fp16_kernel<<<1, 256, 0, stream>>>(cur_kv, base, kSwaWindow, 1,
                                                              pos_now, kSwaWindow);
            pend();
        } else {
            pbegin(MgStage::AttnGlobal);
            const int gi = glob_idx[l];
            const int nkeys = pos_now + 1;
            int S = (nkeys + 255) / 256;
            if (S < 8) S = 8;
            if (S > 64) S = 64;
            if (opts.kv_mode == KvMode::Fp16) {
                __half* base = glob_cache_fp16 + size_t(gi) * 2 * max_ctx * 256;
                cu::kv_append_fp16_kernel<<<1, 256, 0, stream>>>(cur_kv, base, max_ctx, 1,
                                                                  pos_now, 0);
                cu::attn_kernel<false, 2><<<2 * S, 256, 0, stream>>>(
                    q_buf, reinterpret_cast<const uint16_t*>(base), max_ctx, nullptr, 1,
                    pos_now, attn_out, partial, S);
            } else {
                uint8_t* k8 = glob_cache_k8 + size_t(gi) * max_ctx * 416;
                cu::k8v4_quantize_kernel<<<1, 64, 0, stream>>>(cur_kv, k8, 1, pos_now);
                cu::k8v4_expand_kernel<<<nkeys, 64, 0, stream>>>(k8, nkeys, temp_cache,
                                                                  max_ctx);
                cu::attn_kernel<false, 2><<<2 * S, 256, 0, stream>>>(
                    q_buf, reinterpret_cast<const uint16_t*>(temp_cache), max_ctx, nullptr,
                    1, pos_now, attn_out, partial, S);
            }
            cu::attn_combine_kernel<<<32, 128, 0, stream>>>(partial, S, attn_out);
            pend();
        }

        pbegin(MgStage::AttnGateOut);
        cu::attn_gate_sigmoid_kernel<false><<<int((QD + 255) / 256), 256, 0, stream>>>(
            attn_out, gate_buf, attn_out, QD);
        launch_gemv(dl.o.type, dl.o.d, dl.o.rows, dl.o.cols, attn_out, o_buf, stream);
        pend();

        pbegin(MgStage::PostAttnNorm);
        cu::post_norm_add_kernel<<<1, 256, 0, stream>>>(o_buf, dl.post_attn_norm, x_buf, 1,
                                                        H, kEpsPost);
        pend();

        pbegin(MgStage::FfnNorm);
        cu::centered_rmsnorm_kernel<false><<<1, 256, 0, stream>>>(x_buf, dl.ffn_norm, h_f32,
                                                                  1, H, kEpsPre);
        pend();

        pbegin(MgStage::FfnGateUp);
        launch_gemv(dl.ffn_gate.type, dl.ffn_gate.d, dl.ffn_gate.rows, dl.ffn_gate.cols,
                    h_f32, fg_buf, stream);
        launch_gemv(dl.ffn_up.type, dl.ffn_up.d, dl.ffn_up.rows, dl.ffn_up.cols, h_f32,
                    fu_buf, stream);
        cu::swiglu_kernel<false><<<int((F + 255) / 256), 256, 0, stream>>>(fg_buf, fu_buf,
                                                                           fg_buf, F);
        pend();

        pbegin(MgStage::FfnDown);
        launch_gemv(dl.ffn_down.type, dl.ffn_down.d, dl.ffn_down.rows, dl.ffn_down.cols,
                    fg_buf, ffn_out, stream);
        pend();

        pbegin(MgStage::PostFfnNorm);
        cu::post_norm_add_kernel<<<1, 256, 0, stream>>>(ffn_out, dl.post_ffn_norm, x_buf,
                                                        1, H, kEpsPost);
        pend();
        if (taps_on && tap_slot[l] >= 0) {
            tap_copy_kernel<<<1, 256, 0, stream>>>(x_buf, 1, pos_now, nullptr, tap_ring,
                                                   tap_slot[l]);
        }
        return cuda_ok("layer_decode", err);
    }

    bool load_weights(const MgModel& model, std::string& err) {
        token_embd_host = model.token_embd()->data;
        if (!token_embd_host) {
            err = "token_embd host mmap pointer is null";
            return false;
        }
        // Layout all non-token_embd tensors.
        uint64_t total = 0;
        for (const auto& t : model.file().tensors()) {
            if (t.name == "token_embd.weight") continue;
            total = align_up_u64(total, 256);
            total += t.nbytes;
        }
        weights_bytes = size_t(align_up_u64(total, 256));
        if (!cuda_alloc(reinterpret_cast<void**>(&weights), weights_bytes, "weights", err))
            return false;
        std::unordered_map<std::string, const uint8_t*> dmap;
        dmap.reserve(760);
        uint64_t off = 0;
        for (const auto& t : model.file().tensors()) {
            if (t.name == "token_embd.weight") continue;
            off = align_up_u64(off, 256);
            uint8_t* dst = weights + off;
            cudaError_t e = cudaMemcpy(dst, t.data, size_t(t.nbytes), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) {
                err = "cudaMemcpy weight " + t.name + ": " + cudaGetErrorString(e);
                return false;
            }
            dmap.emplace(t.name, dst);
            off += t.nbytes;
        }
        if (!check_cuda("load_weights", err)) return false;

        auto mat = [&](const std::string& name) -> DevMat {
            const MgTensor* t = model.file().find(name);
            DevMat m;
            if (!t) throw std::runtime_error("missing model tensor " + name);
            m.d = dmap.at(name);
            m.type = t->type;
            m.rows = int64_t(t->rows());
            m.cols = int64_t(t->cols());
            return m;
        };
        auto f32p = [&](const std::string& name) -> const float* {
            auto it = dmap.find(name);
            if (it == dmap.end()) throw std::runtime_error("missing norm " + name);
            return reinterpret_cast<const float*>(it->second);
        };
        output_w = dmap.at("output.weight");
        output_type = model.output()->type;
        output_row_bytes = row_bytes(output_type, uint64_t(kHidden));
        output_norm = f32p("output_norm.weight");
        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            DevLayer& dl = layers[l];
            dl.attn_norm = f32p(p + "attn_norm.weight");
            dl.post_attn_norm = f32p(p + "post_attention_norm.weight");
            dl.ffn_norm = f32p(p + "ffn_norm.weight");
            dl.post_ffn_norm = f32p(p + "post_ffw_norm.weight");
            dl.q_norm = f32p(p + "attn_q_norm.weight");
            dl.k_norm = f32p(p + "attn_k_norm.weight");
            dl.q = mat(p + "attn_q.weight");
            dl.k = mat(p + "attn_k.weight");
            dl.v = mat(p + "attn_v.weight");
            dl.gate = mat(p + "attn_gate.weight");
            dl.o = mat(p + "attn_output.weight");
            dl.ffn_gate = mat(p + "ffn_gate.weight");
            dl.ffn_up = mat(p + "ffn_up.weight");
            dl.ffn_down = mat(p + "ffn_down.weight");
        }
        return true;
    }

    bool build_rope(std::string& err) {
        // +16 rows (8 KiB) so the DFlash-2 drafter can share this exact table
        // for its 15-ahead draft positions without any extra allocation.
        const int rows = max_ctx + 16;
        const int n = rows * 64;
        std::vector<float> hc(static_cast<size_t>(n)), hs(static_cast<size_t>(n));
        const double theta = double(kRopeTheta);
        for (int pos = 0; pos < rows; ++pos) {
            for (int j = 0; j < 64; ++j) {
                const double freq = std::pow(theta, -double(2 * j) / double(kHeadDim));
                const double ang = double(pos) * freq;
                hc[size_t(pos) * 64 + j] = float(std::cos(ang));
                hs[size_t(pos) * 64 + j] = float(std::sin(ang));
            }
        }
        if (!cuda_alloc(reinterpret_cast<void**>(&rope_cos), size_t(n) * 4, "rope_cos", err))
            return false;
        if (!cuda_alloc(reinterpret_cast<void**>(&rope_sin), size_t(n) * 4, "rope_sin", err))
            return false;
        if (cudaMemcpy(rope_cos, hc.data(), size_t(n) * 4, cudaMemcpyHostToDevice) !=
                cudaSuccess ||
            cudaMemcpy(rope_sin, hs.data(), size_t(n) * 4, cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            err = "rope table upload failed";
            return false;
        }
        rope_rows = rows;
        return true;
    }

    bool alloc_workspace(std::string& err) {
        const int T = max_chunk;
        const int Tpad = (T + 255) / 256 * 256;
        const int H = kHidden, F = kFfn, QD = kQDim, KD = kKVDim;
        const size_t max_mat_elems =
            std::max(size_t(F) * size_t(H), size_t(head_block_rows) * size_t(H));
        bool ok = true;
        ok &= cuda_alloc(reinterpret_cast<void**>(&x_buf), size_t(T) * H * 4, "x_buf", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&h_f16), size_t(Tpad) * H * 2, "h_f16",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&h_f32), size_t(T) * H * 4, "h_f32", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&q_buf), size_t(T) * QD * 4, "q_buf", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&k_buf), size_t(T) * KD * 4, "k_buf", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&v_buf), size_t(T) * KD * 4, "v_buf", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&gate_buf), size_t(T) * QD * 4, "gate_buf",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&attn_out), size_t(T) * QD * 4, "attn_out",
                         err);
        {
            size_t act_bytes = size_t(Tpad) * size_t(F) * 2;
            const size_t temp_bytes = size_t(2) * size_t(max_ctx) * 256 * 2;
            if (temp_bytes > act_bytes) act_bytes = temp_bytes;
            ok &= cuda_alloc(reinterpret_cast<void**>(&act_f16), act_bytes, "act_f16", err);
        }
        ok &= cuda_alloc(reinterpret_cast<void**>(&o_buf), size_t(T) * H * 4, "o_buf", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&fg_buf), size_t(T) * F * 4, "fg_buf", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&fu_buf), size_t(T) * F * 4, "fu_buf", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&ffn_out), size_t(T) * H * 4, "ffn_out",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&xfin_f32), size_t(T) * H * 4, "xfin_f32",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&xfin_f16), size_t(Tpad) * H * 2,
                         "xfin_f16", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&cur_kv), size_t(T) * 2 * 256 * 2, "cur_kv",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&scratch_f16), max_mat_elems * 2,
                         "scratch_f16", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&logits_blk),
                         size_t(T) * size_t(head_block_rows) * 4, "logits_blk", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&logits_dev), size_t(kVocab) * 4,
                         "logits_dev", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&partial), size_t(32) * 64 * 130 * 4,
                         "partial", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&stats_max), size_t(T) * 4, "stats_max",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&stats_sum), size_t(T) * 4, "stats_sum",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&stats_tgt), size_t(T) * 4, "stats_tgt",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&targets_dev), size_t(T) * 4, "targets_dev",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&argmax_idx_dev), 4, "argmax_idx", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&argmax_val_dev), 4, "argmax_val", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&fd_qx), size_t(16) * size_t(F), "fd_qx",
                         err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&fd_dx), size_t(16) * size_t(F / 32) * 4,
                         "fd_dx", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&fd_sx8), size_t(16) * size_t(F / 8) * 4,
                         "fd_sx8", err);
        if (!ok) return false;
        ok &= cuda_alloc(reinterpret_cast<void**>(&q_rot_buf), size_t(16) * 32 * 256 * 2,
                         "q_rot_buf", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&partial_dec_k8), size_t(32) * 96 * 260 * 4,
                         "partial_dec_k8", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&partial_ver_nat),
                         size_t(16) * 32 * 16 * 130 * 4, "partial_ver_nat", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&partial_ver_k8), size_t(16) * 32 * 48 * 260 * 4,
                         "partial_ver_k8", err);
        ok &= cuda_alloc(reinterpret_cast<void**>(&ver_split_scratch),
                         size_t(8) * 16 * 8192 * 4, "ver_split_scratch", err);
        if (!ok) return false;
        if (fd_qx) cudaMemset(fd_qx, 0, size_t(16) * size_t(F));
        if (fd_dx) cudaMemset(fd_dx, 0, size_t(16) * size_t(F / 32) * 4);
        if (fd_sx8) cudaMemset(fd_sx8, 0, size_t(16) * size_t(F / 8) * 4);
        cudaMemset(partial_dec_k8, 0, size_t(32) * 96 * 260 * 4);
        cudaMemset(partial_ver_nat, 0, size_t(16) * 32 * 16 * 130 * 4);
        cudaMemset(partial_ver_k8, 0, size_t(16) * 32 * 48 * 260 * 4);
        // Zero the fp16 buffers once so padded tile rows never hold uninit bits.
        if (h_f16) cudaMemset(h_f16, 0, size_t(Tpad) * H * 2);
        if (act_f16) {
            size_t act_bytes = size_t(Tpad) * size_t(F) * 2;
            const size_t temp_bytes = size_t(2) * size_t(max_ctx) * 256 * 2;
            if (temp_bytes > act_bytes) act_bytes = temp_bytes;
            cudaMemset(act_f16, 0, act_bytes);
        }
        if (xfin_f16) cudaMemset(xfin_f16, 0, size_t(Tpad) * H * 2);
        if (scratch_f16) cudaMemset(scratch_f16, 0, max_mat_elems * 2);
        // M5 W8A8 coarse-group prefill scratch; zero-init once so padded
        // rows / tiles are deterministic (sizes cover the largest projection).
        if (use_s8_prefill()) {
            const size_t ws8 = std::max(s8c::w_s8_bytes(F, H), s8c::w_s8_bytes(H, F));
            const size_t wsw = std::max(s8c::w_sw_floats(F, H, opts.s8_group),
                                        s8c::w_sw_floats(H, F, opts.s8_group)) *
                               sizeof(float);
            const size_t xs8 = std::max(s8c::x_s8_bytes(T, F), s8c::x_s8_bytes(T, H));
            const size_t xsx = std::max(s8c::x_sx_floats(T, F, opts.s8_group),
                                        s8c::x_sx_floats(T, H, opts.s8_group)) *
                               sizeof(float);
            ok &= cuda_alloc(reinterpret_cast<void**>(&s8_w), ws8, "s8_w", err);
            ok &= cuda_alloc(reinterpret_cast<void**>(&s8_sw), wsw, "s8_sw", err);
            ok &= cuda_alloc(reinterpret_cast<void**>(&s8_x), xs8, "s8_x", err);
            ok &= cuda_alloc(reinterpret_cast<void**>(&s8_sx), xsx, "s8_sx", err);
            if (!ok) return false;
            cudaMemset(s8_w, 0, ws8);
            cudaMemset(s8_sw, 0, wsw);
            cudaMemset(s8_x, 0, xs8);
            cudaMemset(s8_sx, 0, xsx);
        }
        temp_cache = act_f16;

        // KV caches.
        const size_t swa_bytes = size_t(n_swa) * 2 * kSwaWindow * 256 * 2;
        ok &= cuda_alloc(reinterpret_cast<void**>(&swa_cache), swa_bytes, "swa_cache", err);
        // M3: SWA verify-batch snapshot for speculative rollback (39*16*512 half).
        ok &= cuda_alloc(reinterpret_cast<void**>(&swa_snap),
                         size_t(n_swa) * 16 * 512 * sizeof(uint16_t), "swa_snap", err);
        // M3: optional DFlash-2 target hidden tap ring [2048][5][6656] F32.
        if (taps_on) {
            ok &= cuda_alloc(reinterpret_cast<void**>(&tap_ring),
                             size_t(kTapRingRows) * 5 * size_t(kHidden) * sizeof(float),
                             "tap_ring", err);
        }
        if (opts.kv_mode == KvMode::Fp16) {
            const size_t gb = size_t(n_glob) * 2 * size_t(max_ctx) * 256 * 2;
            ok &= cuda_alloc(reinterpret_cast<void**>(&glob_cache_fp16), gb,
                             "glob_cache_fp16", err);
        } else {
            const size_t gb = size_t(n_glob) * size_t(max_ctx) * 416;
            ok &= cuda_alloc(reinterpret_cast<void**>(&glob_cache_k8), gb,
                             "glob_cache_k8", err);
        }
        host_embed.resize(size_t(T) * H);
        return ok;
    }

    bool init(const MgModel& mdl, const MgGpuOptions& o, std::string& err) {
        model = &mdl;
        opts = o;
        max_chunk = o.max_chunk;
        max_ctx = o.max_ctx;
        head_block_rows = o.head_block_rows;
        if (max_chunk <= 0 || max_ctx <= 0 || max_chunk > 8192 || max_ctx > 1048576) {
            err = "invalid max_chunk/max_ctx";
            return false;
        }
        if (head_block_rows <= 0 || (head_block_rows % 128) != 0 ||
            head_block_rows > 32768) {
            err = "head_block_rows must be a positive multiple of 128 (<= 32768)";
            return false;
        }
        if (opts.prefill_s8_coarse) {
            if (opts.prefill_exact || opts.prefill_f16acc) {
                err = "prefill_s8_coarse cannot be combined with prefill_exact/prefill_f16acc";
                return false;
            }
            const int gn = s8c::s8_group_gn(opts.s8_group);
            if (gn == 0) {
                err = "s8_group must be 64, 256 or 512";
                return false;
            }
            const int G = 64 * gn;
            if ((kHidden % G) != 0 || (kFfn % G) != 0 || (kQDim % G) != 0) {
                err = "s8_group is not compatible with the model K dimensions";
                return false;
            }
            if (max_chunk <= 0) {
                err = "invalid max_chunk for s8 prefill";
                return false;
            }
        }

        for (int l = 0; l < kLayers; ++l) {
            swa_idx[l] = -1;
            glob_idx[l] = -1;
            tap_slot[l] = -1;
            if (kSlidingWindowPattern[l]) swa_idx[l] = n_swa++;
            else glob_idx[l] = n_glob++;
        }
        int tap_shift = 0;
        if (const char* e = std::getenv("MG_TAP_SHIFT")) tap_shift = std::atoi(e);
        for (int i = 0; i < dflash::kLayers; ++i) {
            const int l = dflash::kTargetLayers[i] + tap_shift;
            if (l >= 0 && l < kLayers) tap_slot[l] = i;
        }
        taps_on = o.dflash_taps;
        if (const char* e = std::getenv("MG_TAP_POINT")) tap_point = std::atoi(e);
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cudaStreamCreate failed";
            return false;
        }
        prof_on = o.profile;
        if (prof_on) {
            ev_start.resize(kProfPairs);
            ev_end.resize(kProfPairs);
            ev_stage.resize(kProfPairs);
            for (int i = 0; i < kProfPairs; ++i) {
                if (cudaEventCreate(&ev_start[size_t(i)]) != cudaSuccess ||
                    cudaEventCreate(&ev_end[size_t(i)]) != cudaSuccess) {
                    err = "cudaEventCreate failed";
                    return false;
                }
            }
        }
        if (!load_weights(mdl, err)) return false;
        if (!build_rope(err)) return false;
        if (!alloc_workspace(err)) return false;
        if (!ensure_pos_embed(err)) return false;
        if (!cuda_ok("init", err)) return false;
        pos = 0;
        return true;
    }

    void free_workspace() {
        auto cfree = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cfree(weights);
        cfree(x_buf);
        cfree(h_f16);
        cfree(h_f32);
        cfree(q_buf);
        cfree(k_buf);
        cfree(v_buf);
        cfree(gate_buf);
        cfree(attn_out);
        cfree(act_f16);
        cfree(o_buf);
        cfree(fg_buf);
        cfree(fu_buf);
        cfree(ffn_out);
        cfree(xfin_f32);
        cfree(xfin_f16);
        cfree(cur_kv);
        cfree(scratch_f16);
        cfree(s8_w);
        cfree(s8_sw);
        cfree(s8_x);
        cfree(s8_sx);
        cfree(fd_qx);
        cfree(fd_dx);
        cfree(fd_sx8);
        cfree(head_soa);
        head_soa_built = false;
        cfree(q_rot_buf);
        cfree(partial_dec_k8);
        cfree(partial_ver_nat);
        cfree(partial_ver_k8);
        cfree(ver_split_scratch);
        cfree(verify_logits);
        cfree(verify_argmax);
        verify_bufs_ready = false;
        cfree(logits_blk);
        cfree(logits_dev);
        cfree(partial);
        cfree(stats_max);
        cfree(stats_sum);
        cfree(stats_tgt);
        cfree(pos_dev);
        if (pos_host_pin) { cudaFreeHost(pos_host_pin); pos_host_pin = nullptr; }
        if (embed_host_pin) { cudaFreeHost(embed_host_pin); embed_host_pin = nullptr; }
        if (graph_decode) { cudaGraphExecDestroy(graph_decode); graph_decode = nullptr; }
        decode_graph_ready = false;
        for (int i = 0; i < 17; ++i) {
            if (graph_verify[i]) { cudaGraphExecDestroy(graph_verify[i]); graph_verify[i] = nullptr; }
            verify_graph_ready[i] = false;
        }
        free_gp(gprof_decode);
        for (int t = 0; t < 17; ++t) free_gp(gprof_verify[t]);
        cur_gp = nullptr;
        cfree(targets_dev);
        cfree(argmax_idx_dev);
        cfree(argmax_val_dev);
        cfree(rope_cos);
        cfree(rope_sin);
        rope_rows = 0;
        cfree(swa_cache);
        cfree(swa_snap);
        cfree(tap_ring);
        cfree(glob_cache_fp16);
        cfree(glob_cache_k8);
        temp_cache = nullptr;
        taps_on = false;
        last_verify_pos = -1;
        last_verify_T = 0;
        for (size_t i = 0; i < ev_start.size(); ++i) {
            if (ev_start[i]) cudaEventDestroy(ev_start[i]);
            if (ev_end[i]) cudaEventDestroy(ev_end[i]);
        }
        ev_start.clear();
        ev_end.clear();
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }

    // M8 Rank 1: host-RAM SWA ring snapshot/restore (zero extra VRAM).
    size_t swa_elems() const {
        return size_t(n_swa) * 2u * size_t(kSwaWindow) * 256u;
    }
    bool snapshot_swa(uint16_t* dst_pinned, size_t elems, std::string& err) {
        const size_t n = swa_elems();
        if (n == 0) return true;
        if (swa_cache == nullptr || dst_pinned == nullptr || elems < n) {
            err = "snapshot_swa_cache: invalid SWA cache / snapshot buffer";
            return false;
        }
        cudaError_t e = cudaMemcpyAsync(dst_pinned, swa_cache, n * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost, stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
            err = std::string("snapshot_swa_cache failed: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    bool restore_swa(const uint16_t* src_pinned, size_t elems, std::string& err) {
        const size_t n = swa_elems();
        if (n == 0) return true;
        if (swa_cache == nullptr || src_pinned == nullptr || elems < n) {
            err = "restore_swa_cache: invalid SWA cache / snapshot buffer";
            return false;
        }
        cudaError_t e = cudaMemcpyAsync(swa_cache, src_pinned, n * sizeof(uint16_t),
                                        cudaMemcpyHostToDevice, stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) {
            err = std::string("restore_swa_cache failed: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool ensure_verify_bufs(std::string& err) {
        if (verify_bufs_ready) return true;
        if (!verify_logits) {
            if (!cuda_alloc(reinterpret_cast<void**>(&verify_logits),
                            size_t(16) * size_t(kVocab) * 4, "verify_logits", err))
                return false;
        }
        if (!verify_argmax) {
            if (!cuda_alloc(reinterpret_cast<void**>(&verify_argmax), size_t(16) * 4,
                            "verify_argmax", err))
                return false;
        }
        verify_bufs_ready = true;
        return true;
    }

    bool layer_verify(int l, int T, std::string& err) {
        const DevLayer& dl = layers[l];
        const bool swa = kSlidingWindowPattern[l];
        const int F = kFfn;
        const int QD = kQDim;

        pbegin(MgStage::AttnNorm);
        fd::centered_rmsnorm_q8_kernel512<<<T, 512, 0, stream>>>(x_buf, dl.attn_norm, T,
                                                                 fd_qx, fd_dx, fd_sx8);
        pend();

        pbegin(MgStage::QkvgProj);
        ver_gemm(dl.q.type, dl.q.d, dl.q.rows, dl.q.cols, T, fd_qx, fd_dx, fd_sx8, q_buf,
                 ver_split_scratch, stream);
        ver_gemm(dl.k.type, dl.k.d, dl.k.rows, dl.k.cols, T, fd_qx, fd_dx, fd_sx8, k_buf,
                 ver_split_scratch, stream);
        ver_gemm(dl.v.type, dl.v.d, dl.v.rows, dl.v.cols, T, fd_qx, fd_dx, fd_sx8, v_buf,
                 ver_split_scratch, stream);
        ver_gemm(dl.gate.type, dl.gate.d, dl.gate.rows, dl.gate.cols, T, fd_qx, fd_dx,
                 fd_sx8, gate_buf, ver_split_scratch, stream);
        pend();

        pbegin(MgStage::QkNormRope);
        fd::launch_qk_norm_rope_pack(swa, q_buf, k_buf, v_buf, dl.q_norm, dl.k_norm, T,
                                     pos_dev, rope_cos, rope_sin, cur_kv, stream);
        pend();

        if (swa) {
            pbegin(MgStage::AttnSwa);
            const int si = swa_idx[l];
            __half* base = swa_cache + size_t(si) * 2 * kSwaWindow * 256;
            const int base_ctas = ((T + 7) / 8) * 2;
            int S = (48 + base_ctas - 1) / base_ctas;
            if (S < 4) S = 4;
            if (S > 16) S = 16;
            // Attend BEFORE appending: ring has keys [p0-2047, p0), cur_kv has
            // [p0, p0+T). Appending first would overwrite up to T-1 keys that the
            // earliest tokens of the batch still need in their SWA window.
            fkv::launch_attn_ver_nat(true, q_buf, reinterpret_cast<const uint16_t*>(base),
                                     kSwaWindow, T, pos_dev,
                                     reinterpret_cast<const uint16_t*>(cur_kv), S,
                                     partial_ver_nat, stream);
            fd::launch_kv_append_pos(cur_kv, base, kSwaWindow, T, pos_dev, kSwaWindow,
                                     stream);
            fkv::launch_combine_t(partial_ver_nat, S, T, attn_out, stream);
            pend();
        } else {
            pbegin(MgStage::AttnGlobal);
            const int gi = glob_idx[l];
            const int base_ctas = ((T + 7) / 8) * 2;
            if (opts.kv_mode == KvMode::Fp16) {
                __half* base = glob_cache_fp16 + size_t(gi) * 2 * max_ctx * 256;
                fd::launch_kv_append_pos(cur_kv, base, max_ctx, T, pos_dev, 0, stream);
                int S = (48 + base_ctas - 1) / base_ctas;
                if (S < 4) S = 4;
                if (S > 16) S = 16;
                fkv::launch_attn_ver_nat(false, q_buf,
                                         reinterpret_cast<const uint16_t*>(base), max_ctx, T,
                                         pos_dev, nullptr, S, partial_ver_nat, stream);
                fkv::launch_combine_t(partial_ver_nat, S, T, attn_out, stream);
            } else {
                uint8_t* k8 = glob_cache_k8 + size_t(gi) * max_ctx * 416;
                fd::launch_k8v4_quantize_pos(cur_kv, k8, T, pos_dev, stream);
                fkv::launch_fwht_q_global(q_buf, q_rot_buf, T, stream);
                if (attn_v2_env() != 0) {
                    // M6 Rank 1: 4 tokens/CTA token-shared KV tiles ->
                    // KV amplification ceil(T/4) (1x T<=4, 2x T<=8, 4x T<=16)
                    // and 48 CTAs (one full wave on 48 SM) for every T.
                    const int S = kvv2::default_S(T);
                    kvv2::launch_attn_ver_k8v4_v2(q_rot_buf, k8, T, pos_dev, S,
                                                  partial_ver_k8, stream);
                    fkv::launch_combine_fwht(partial_ver_k8, S, T, attn_out, stream);
                } else {
                    const int base_ctas = (T + 1) / 2;  // 2 tokens per CTA
                    int S = (96 + base_ctas - 1) / base_ctas;  // fill 2 CTAs/SM (96 slots)
                    if (S < 4) S = 4;
                    if (S > 48) S = 48;
                    fkv::launch_attn_ver_k8v4(q_rot_buf, k8, T, pos_dev, S,
                                              partial_ver_k8, stream);
                    fkv::launch_combine_fwht(partial_ver_k8, S, T, attn_out, stream);
                }
            }
            pend();
        }

        pbegin(MgStage::AttnGateOut);
        {
            const int nb = fd::q8_multi_blocks(QD);
            fd::attn_gate_sigmoid_q8_multi_kernel<<<dim3(nb, T), 256, 0, stream>>>(
                attn_out, gate_buf, T, QD, fd_qx, fd_dx, fd_sx8);
        }
        ver_gemm(dl.o.type, dl.o.d, dl.o.rows, dl.o.cols, T, fd_qx, fd_dx, fd_sx8, o_buf,
                 ver_split_scratch, stream);
        pend();

        pbegin(MgStage::PostAttnNorm);
        fd::postnorm_nextnorm_q8_kernel512<<<T, 512, 0, stream>>>(
            o_buf, dl.post_attn_norm, x_buf, dl.ffn_norm, T, fd_qx, fd_dx, fd_sx8);
        pend();

        pbegin(MgStage::FfnGateUp);
        ver_gemm(dl.ffn_gate.type, dl.ffn_gate.d, dl.ffn_gate.rows, dl.ffn_gate.cols, T,
                 fd_qx, fd_dx, fd_sx8, fg_buf, ver_split_scratch, stream);
        ver_gemm(dl.ffn_up.type, dl.ffn_up.d, dl.ffn_up.rows, dl.ffn_up.cols, T, fd_qx,
                 fd_dx, fd_sx8, fu_buf, ver_split_scratch, stream);
        {
            const int nb = fd::q8_multi_blocks(F);
            fd::swiglu_q8_multi_kernel<<<dim3(nb, T), 256, 0, stream>>>(
                fg_buf, fu_buf, T, F, fd_qx, fd_dx, fd_sx8);
        }
        pend();

        pbegin(MgStage::FfnDown);
        ver_gemm(dl.ffn_down.type, dl.ffn_down.d, dl.ffn_down.rows, dl.ffn_down.cols, T,
                 fd_qx, fd_dx, fd_sx8, ffn_out, ver_split_scratch, stream);
        pend();

        pbegin(MgStage::PostFfnNorm);
        const float* next_w = (l + 1 < kLayers) ? layers[l + 1].attn_norm : output_norm;
        fd::postnorm_nextnorm_q8_kernel512<<<T, 512, 0, stream>>>(
            ffn_out, dl.post_ffn_norm, x_buf, next_w, T, fd_qx, fd_dx, fd_sx8);
        pend();
        if (taps_on && tap_slot[l] >= 0) {
            tap_copy_kernel<<<T, 256, 0, stream>>>(x_buf, T, 0, pos_dev, tap_ring,
                                                   tap_slot[l]);
        }
        return cuda_ok("layer_verify", err);
    }

    void launch_decode_head_m1() {
        hd::launch_head_m1(head_soa, kVocab, kHidden, fd_qx, fd_dx, logits_dev, stream);
        hd::argmax_rows_kernel<<<1, 256, 0, stream>>>(logits_dev, 1, kVocab, argmax_idx_dev,
                                                      argmax_val_dev);
    }
    void launch_verify_head(int T) {
        hd::launch_head_verify(head_soa, kVocab, kHidden, T, fd_qx, fd_dx, verify_logits,
                               stream);
        hd::argmax_rows_kernel<<<T, 256, 0, stream>>>(verify_logits, T, kVocab, verify_argmax,
                                                      nullptr);
    }
    bool run_decode_body(std::string& err) {
        for (int l = 0; l < kLayers; ++l) {
            if (!layer_decode_fast(l, (l + 1 < kLayers) ? (l + 1) : -1, err)) return false;
        }
        pbegin(MgStage::LmHead);
        launch_decode_head_m1();
        pend();
        return true;
    }
    bool run_verify_body(int T, std::string& err) {
        for (int l = 0; l < kLayers; ++l) {
            if (!layer_verify(l, T, err)) return false;
        }
        pbegin(MgStage::LmHead);
        launch_verify_head(T);
        pend();
        return true;
    }
    bool capture_decode_graph(std::string& err) {
        if (decode_graph_ready) return true;
        if (!ensure_head_soa(err)) return false;
        if (!ensure_pos_embed(err)) return false;
        cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) { err = std::string("begin capture: ") + cudaGetErrorString(e); return false; }
        if (prof_on) {
            ensure_gp(gprof_decode);
            gprof_decode.n_cap = 0;
            cur_gp = &gprof_decode;
        }
        capturing_graph = true;
        bool ok = run_decode_body(err);
        capturing_graph = false;
        cur_gp = nullptr;
        cudaGraph_t g = nullptr;
        e = cudaStreamEndCapture(stream, &g);
        if (e != cudaSuccess || !ok) {
            if (e != cudaSuccess) err = std::string("end capture: ") + cudaGetErrorString(e);
            return false;
        }
        e = cudaGraphInstantiate(&graph_decode, g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("instantiate: ") + cudaGetErrorString(e); return false; }
        decode_graph_ready = true;
        return true;
    }
    bool capture_verify_graph(int T, std::string& err) {
        if (verify_graph_ready[T]) return true;
        if (!ensure_head_soa(err)) return false;
        if (!ensure_verify_bufs(err)) return false;
        if (!ensure_pos_embed(err)) return false;
        cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) { err = std::string("begin capture: ") + cudaGetErrorString(e); return false; }
        if (prof_on) {
            ensure_gp(gprof_verify[T]);
            gprof_verify[T].n_cap = 0;
            cur_gp = &gprof_verify[T];
        }
        capturing_graph = true;
        bool ok = run_verify_body(T, err);
        capturing_graph = false;
        cur_gp = nullptr;
        cudaGraph_t g = nullptr;
        e = cudaStreamEndCapture(stream, &g);
        if (e != cudaSuccess || !ok) {
            if (e != cudaSuccess) err = std::string("end capture: ") + cudaGetErrorString(e);
            return false;
        }
        e = cudaGraphInstantiate(&graph_verify[T], g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("instantiate: ") + cudaGetErrorString(e); return false; }
        verify_graph_ready[T] = true;
        return true;
    }
    bool ensure_pos_embed(std::string& err) {
        if (pos_dev) return true;
        if (!cuda_alloc(reinterpret_cast<void**>(&pos_dev), sizeof(int), "pos_dev", err))
            return false;
        if (cudaHostAlloc(reinterpret_cast<void**>(&pos_host_pin), sizeof(int),
                          cudaHostAllocDefault) != cudaSuccess) {
            err = "cudaHostAlloc pos failed";
            return false;
        }
        if (cudaHostAlloc(reinterpret_cast<void**>(&embed_host_pin),
                          size_t(16) * kHidden * sizeof(float),
                          cudaHostAllocDefault) != cudaSuccess) {
            err = "cudaHostAlloc embed failed";
            return false;
        }
        *pos_host_pin = 0;
        cudaMemcpyAsync(pos_dev, pos_host_pin, sizeof(int), cudaMemcpyHostToDevice, stream);
        return true;
    }

    bool verify_step(const uint32_t* tokens, int T, std::vector<float>* logits_all,
                     int* argmax_out, std::string& err) {
        if (T < 2 || T > 16) {
            err = "verify_step: T must be 2..16";
            return false;
        }
        if (pos + T > max_ctx) {
            err = "verify_step: context exceeds max_ctx";
            return false;
        }
        if (!ensure_head_soa(err)) {
            if (err.empty()) err = "verify_step: unsupported head type";
            return false;
        }
        if (!ensure_verify_bufs(err)) return false;
        if (!ensure_pos_embed(err)) return false;
        pbegin(MgStage::EmbdH2D);
        host_embed_norm_to(tokens, T, embed_host_pin);
        set_pos_dev(pos);
        if (cudaMemcpyAsync(x_buf, embed_host_pin, size_t(T) * kHidden * 4,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "verify embed copy failed";
            return false;
        }
        pend();
        if (swa_snap && n_swa > 0) {
            dim3 sgrid(T, n_swa);
            swa_snapshot_kernel<<<sgrid, 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(swa_cache), n_swa, pos, T, swa_snap);
        }
        if (!opts.no_graphs) {
            if (!verify_graph_ready[T]) {
                if (!capture_verify_graph(T, err)) return false;
            }
            if (prof_on) ++gprof_verify[T].launches;
            cudaError_t e = cudaGraphLaunch(graph_verify[T], stream);
            if (e != cudaSuccess) {
                err = std::string("verify graph launch: ") + cudaGetErrorString(e);
                return false;
            }
        } else {
            if (!run_verify_body(T, err)) return false;
        }
        if (!cuda_ok("verify_step", err)) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "verify_step sync failed";
            return false;
        }
        if (argmax_out) {
            if (cudaMemcpy(argmax_out, verify_argmax, size_t(T) * 4,
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "verify_step argmax copy";
                return false;
            }
        }
        if (logits_all) {
            logits_all->resize(size_t(T) * size_t(kVocab));
            if (cudaMemcpy(logits_all->data(), verify_logits,
                           size_t(T) * size_t(kVocab) * 4, cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
                err = "verify_step logits copy";
                return false;
            }
        }
        last_verify_pos = pos;
        last_verify_T = T;
        pos += T;
        if (prof_on) tokens_profiled += uint64_t(T);
        return true;
    }

    bool rollback_to(int new_pos, std::string& err) {
        if (new_pos < 0 || new_pos > pos) {
            err = "rollback_to: new_pos out of range";
            return false;
        }
        if (new_pos == pos) {
            last_verify_pos = -1;
            last_verify_T = 0;
            return true;
        }
        if (last_verify_pos < 0 || last_verify_pos + last_verify_T != pos ||
            new_pos <= last_verify_pos) {
            err = "rollback_to: only rollback within the last verify_step batch is supported";
            return false;
        }
        const int t_begin = new_pos - last_verify_pos;
        if (t_begin < last_verify_T && n_swa > 0 && swa_snap) {
            dim3 rgrid(last_verify_T - t_begin, n_swa);
            swa_restore_kernel<<<rgrid, 256, 0, stream>>>(
                reinterpret_cast<uint16_t*>(swa_cache), n_swa, last_verify_pos, t_begin,
                last_verify_T, swa_snap);
            if (!cuda_ok("rollback_to", err)) return false;
        }
        // Global fp16/k8v4 caches are linear; stale rows at >= new_pos are
        // overwritten before any query with position < new_pos can read them.
        pos = new_pos;
        last_verify_pos = -1;
        last_verify_T = 0;
        return true;
    }

    bool prefill_chunk_mm(const uint32_t* tokens, int T,
                          const MgVisionSpan* spans, int n_spans,
                          std::string& err) {
        if (T <= 0 || T > max_chunk) {
            err = "prefill_chunk: invalid T";
            return false;
        }
        if (pos + T > max_ctx) {
            err = "prefill_chunk: context exceeds max_ctx";
            return false;
        }
        pbegin(MgStage::EmbdH2D);
        host_embed_norm(tokens, T);
        // Inject normalized vision embeddings over spanned rows (text rows are
        // computed normally and overwritten, matching the single-norm contract).
        for (int si = 0; si < n_spans; ++si) {
            const MgVisionSpan& sp = spans[si];
            if (sp.count <= 0) continue;
            if (sp.start < 0 || sp.start > T - sp.count || sp.rows == nullptr) {
                err = "prefill_chunk_mm: invalid vision span";
                return false;
            }
            std::memcpy(host_embed.data() + size_t(sp.start) * kHidden, sp.rows,
                        size_t(sp.count) * kHidden * sizeof(float));
        }
        cudaError_t ce = cudaMemcpyAsync(x_buf, host_embed.data(),
                                         size_t(T) * kHidden * 4, cudaMemcpyHostToDevice,
                                         stream);
        if (ce != cudaSuccess) {
            err = std::string("embed memcpy: ") + cudaGetErrorString(ce);
            return false;
        }
        pend();
        const int p0 = pos;
        for (int l = 0; l < kLayers; ++l) {
            if (!layer_prefill(l, T, p0, err)) return false;
        }
        pos += T;
        if (prof_on) tokens_profiled += uint64_t(T);
        return cuda_ok("prefill_chunk", err);
    }

    bool prefill_chunk(const uint32_t* tokens, int T, std::string& err) {
        return prefill_chunk_mm(tokens, T, nullptr, 0, err);
    }

    bool compute_final_norm(int T, bool want_f32, bool want_f16, std::string& err) {
        if (T <= 0 || T > max_chunk) {
            err = "compute_final_norm: invalid T";
            return false;
        }
        pbegin(MgStage::LmHead);
        if (opts.prefill_exact) {
            cu::final_norm_kernel<<<T, 256, 0, stream>>>(
                x_buf, output_norm, T, kHidden, kEpsPre,
                want_f32 ? xfin_f32 : nullptr, want_f16 ? xfin_f16 : nullptr);
        } else {
            cu::final_norm_blk_kernel<<<T, 256, 0, stream>>>(
                x_buf, output_norm, T, kHidden, kEpsPre,
                want_f32 ? xfin_f32 : nullptr, want_f16 ? xfin_f16 : nullptr);
        }
        pend();
        return cuda_ok("compute_final_norm", err);
    }

    bool ensure_head_soa(std::string& err) {
        if (head_soa_built) return true;
        if (output_type != T_IQ4_XS) return false;
        if (!head_soa) {
            const size_t bytes = size_t(output_row_bytes) * size_t(kVocab);
            if (!cuda_alloc(reinterpret_cast<void**>(&head_soa), bytes, "head_soa", err))
                return false;
        }
        hd::launch_head_soa_repack(output_w, output_row_bytes, kVocab, kHidden, head_soa,
                                   stream);
        if (!cuda_ok("head_soa_repack", err)) return false;
        head_soa_built = true;
        return true;
    }

    bool head_fast_m1(std::vector<float>* logits_host, int& argmax, std::string& err) {
        if (!ensure_head_soa(err)) {
            if (err.empty()) err = "unsupported head type for fast head";
            return false;
        }
        pbegin(MgStage::LmHead);
        hd::launch_head_m1(head_soa, kVocab, kHidden, fd_qx, fd_dx, logits_dev, stream);
        hd::argmax_rows_kernel<<<1, 256, 0, stream>>>(logits_dev, 1, kVocab, argmax_idx_dev,
                                                      argmax_val_dev);
        pend();
        if (!cuda_ok("head_fast_m1", err)) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "head_fast_m1 sync failed";
            return false;
        }
        if (cudaMemcpy(&argmax, argmax_idx_dev, 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "head_fast_m1 argmax copy";
            return false;
        }
        if (logits_host) {
            logits_host->resize(kVocab);
            if (cudaMemcpy(logits_host->data(), logits_dev, size_t(kVocab) * 4,
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "head_fast_m1 logits copy";
                return false;
            }
        }
        return true;
    }

    bool head_gemv_row(int row, std::vector<float>* logits_host, int& argmax,
                       std::string& err) {
        pbegin(MgStage::LmHead);
        launch_gemv(output_type, output_w, kVocab, kHidden,
                    xfin_f32 + size_t(row) * kHidden, logits_dev, stream);
        const int blocks = int((int64_t(kVocab) + 255) / 256);
        cu::softcap_inplace_kernel<<<blocks, 256, 0, stream>>>(logits_dev, kVocab);
        cu::argmax_kernel<<<1, 1024, 0, stream>>>(logits_dev, kVocab, argmax_idx_dev,
                                                  argmax_val_dev);
        pend();
        if (!cuda_ok("head_gemv_row", err)) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "head_gemv_row sync failed";
            return false;
        }
        if (cudaMemcpy(&argmax, argmax_idx_dev, 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "head_gemv_row argmax copy failed";
            return false;
        }
        if (logits_host) {
            logits_host->resize(kVocab);
            if (cudaMemcpy(logits_host->data(), logits_dev, size_t(kVocab) * 4,
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "head_gemv_row logits copy failed";
                return false;
            }
        }
        return true;
    }

    bool head_ppl_rows(int row0, int M, const uint32_t* targets_host, double& nll_sum,
                       std::string& err) {
        if (M <= 0 || row0 < 0 || row0 + M > max_chunk) {
            err = "head_ppl_rows: bad row range";
            return false;
        }
        std::vector<int32_t> tgt(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) tgt[size_t(i)] = int32_t(targets_host[i]);
        if (cudaMemcpyAsync(targets_dev, tgt.data(), size_t(M) * 4,
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "head_ppl targets copy failed";
            return false;
        }
        std::vector<double> run_max(static_cast<size_t>(M), -1e30),
            run_sum(static_cast<size_t>(M), 0.0), tgt_logit(static_cast<size_t>(M), 0.0);
        std::vector<float> hmax(static_cast<size_t>(M)), hsum(static_cast<size_t>(M)),
            htgt(static_cast<size_t>(M));
        const __half* xblk = nullptr;
        if (opts.prefill_exact) {
            xblk = xfin_f16 + size_t(row0) * kHidden;
        } else {
            // Compact the target rows [row0, row0+M) into a blocked matrix
            // starting at row 0 (act_f16 is free during the lm_head stage).
            pbegin(MgStage::LmHead);
            cu::blocked_repack_kernel<<<dim3((kHidden + 2047) / 2048, M), 256, 0, stream>>>(
                xfin_f16, row0, act_f16, M, kHidden);
            pend();
            xblk = act_f16;
        }
        for (int b0 = 0; b0 < kVocab; b0 += head_block_rows) {
            const int rows = std::min(head_block_rows, kVocab - b0);
            const uint8_t* src = output_w + size_t(b0) * output_row_bytes;
            pbegin(MgStage::Dequant);
            if (opts.prefill_exact) {
                launch_dequant_f16(output_type, src, int64_t(rows) * kHidden, scratch_f16,
                                   stream);
            } else {
                launch_dequant_f16_blk(output_type, src, scratch_f16, rows, kHidden, stream);
            }
            pend();
            pbegin(MgStage::LmHead);
            if (opts.prefill_exact) {
                tcg::launch_f16_gemm(reinterpret_cast<const uint16_t*>(scratch_f16), rows,
                                     reinterpret_cast<const uint16_t*>(xblk), M, kHidden,
                                     logits_blk, stream);
            } else if (opts.prefill_f16acc) {
                f16acc::launch_gemm(reinterpret_cast<const uint16_t*>(scratch_f16),
                                    reinterpret_cast<const uint16_t*>(xblk), rows, M,
                                    kHidden, logits_blk, opts.k_flush, stream);
            } else {
                blk::launch_gemm(reinterpret_cast<const uint16_t*>(scratch_f16),
                                 reinterpret_cast<const uint16_t*>(xblk), rows, M, kHidden,
                                 logits_blk, stream);
            }
            const int64_t total = int64_t(M) * rows;
            cu::softcap_inplace_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
                logits_blk, total);
            cu::block_row_stats_kernel<<<M, 256, 0, stream>>>(
                logits_blk, rows, b0, targets_dev, M, stats_max, stats_sum, stats_tgt);
            pend();
            if (!cuda_ok("head_ppl_rows block", err)) return false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "head_ppl_rows sync";
                return false;
            }
            cudaMemcpy(hmax.data(), stats_max, size_t(M) * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hsum.data(), stats_sum, size_t(M) * 4, cudaMemcpyDeviceToHost);
            if (cudaMemcpy(htgt.data(), stats_tgt, size_t(M) * 4, cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
                err = "head_ppl stats copy";
                return false;
            }
            for (int i = 0; i < M; ++i) {
                const double bm = hmax[size_t(i)];
                const double bs = hsum[size_t(i)];
                const double om = run_max[size_t(i)];
                const double nm = std::max(om, bm);
                run_sum[size_t(i)] =
                    run_sum[size_t(i)] * std::exp(om - nm) + bs * std::exp(bm - nm);
                run_max[size_t(i)] = nm;
                const uint32_t t = targets_host[i];
                if (t >= uint32_t(b0) && t < uint32_t(b0 + rows)) {
                    tgt_logit[size_t(i)] = double(htgt[size_t(i)]);
                }
            }
        }
        nll_sum = 0.0;
        for (int i = 0; i < M; ++i) {
            const double logp = tgt_logit[size_t(i)] - (run_max[size_t(i)] +
                                                        std::log(run_sum[size_t(i)]));
            nll_sum += -logp;
        }
        return true;
    }

    bool head_dump_rows(int row0, int M, const std::string& path, std::string& err) {
        if (M <= 0 || row0 < 0 || row0 + M > max_chunk) {
            err = "head_dump_rows: bad row range";
            return false;
        }
        const int64_t total_floats = int64_t(M) * kVocab;
        if (total_floats * 4 > (int64_t(1) << 31)) {
            err = "head_dump_rows: M*V buffer too large";
            return false;
        }
        float* dump_dev = nullptr;
        if (!cuda_alloc(reinterpret_cast<void**>(&dump_dev), size_t(total_floats) * 4,
                        "dump_dev", err))
            return false;
        const __half* xblk = nullptr;
        if (opts.prefill_exact) {
            xblk = xfin_f16 + size_t(row0) * kHidden;
        } else if (row0 == 0) {
            xblk = xfin_f16;
        } else {
            pbegin(MgStage::LmHead);
            cu::blocked_repack_kernel<<<dim3((kHidden + 2047) / 2048, M), 256, 0, stream>>>(
                xfin_f16, row0, act_f16, M, kHidden);
            pend();
            xblk = act_f16;
        }
        for (int b0 = 0; b0 < kVocab; b0 += head_block_rows) {
            const int rows = std::min(head_block_rows, kVocab - b0);
            const uint8_t* src = output_w + size_t(b0) * output_row_bytes;
            pbegin(MgStage::Dequant);
            if (opts.prefill_exact) {
                launch_dequant_f16(output_type, src, int64_t(rows) * kHidden, scratch_f16,
                                   stream);
            } else {
                launch_dequant_f16_blk(output_type, src, scratch_f16, rows, kHidden, stream);
            }
            pend();
            pbegin(MgStage::LmHead);
            if (opts.prefill_exact) {
                tcg::launch_f16_gemm(reinterpret_cast<const uint16_t*>(scratch_f16), rows,
                                     reinterpret_cast<const uint16_t*>(xblk), M, kHidden,
                                     logits_blk, stream);
            } else if (opts.prefill_f16acc) {
                f16acc::launch_gemm(reinterpret_cast<const uint16_t*>(scratch_f16),
                                    reinterpret_cast<const uint16_t*>(xblk), rows, M,
                                    kHidden, logits_blk, opts.k_flush, stream);
            } else {
                blk::launch_gemm(reinterpret_cast<const uint16_t*>(scratch_f16),
                                 reinterpret_cast<const uint16_t*>(xblk), rows, M, kHidden,
                                 logits_blk, stream);
            }
            const int64_t total = int64_t(M) * rows;
            cu::softcap_write_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
                logits_blk, M, rows, dump_dev, kVocab, b0);
            pend();
            if (!cuda_ok("head_dump_rows block", err)) {
                cudaFree(dump_dev);
                return false;
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaFree(dump_dev);
            err = "head_dump_rows sync";
            return false;
        }
        std::vector<float> host(static_cast<size_t>(total_floats));
        if (cudaMemcpy(host.data(), dump_dev, size_t(total_floats) * 4,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaFree(dump_dev);
            err = "head_dump_rows copy";
            return false;
        }
        cudaFree(dump_dev);
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) {
            err = "head_dump_rows: cannot open " + path;
            return false;
        }
        const size_t wr = std::fwrite(host.data(), 4, size_t(total_floats), f);
        std::fclose(f);
        if (wr != size_t(total_floats)) {
            err = "head_dump_rows: short write";
            return false;
        }
        return true;
    }

    bool decode_step(uint32_t token_id, std::vector<float>* logits_host, int& argmax,
                     std::string& err) {
        if (pos >= max_ctx) {
            err = "decode_step: context exceeds max_ctx";
            return false;
        }
        if (!opts.decode_exact) {
            if (!ensure_pos_embed(err)) return false;
            if (!ensure_head_soa(err)) {
                if (err.empty()) err = "decode_step: unsupported head type";
                return false;
            }
            pbegin(MgStage::EmbdH2D);
            host_embed_norm_to(&token_id, 1, embed_host_pin);
            set_pos_dev(pos);
            if (cudaMemcpyAsync(x_buf, embed_host_pin, size_t(kHidden) * 4,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = "decode embed copy failed";
                return false;
            }
            pend();
            if (!opts.no_graphs) {
                if (!decode_graph_ready) {
                    if (!capture_decode_graph(err)) return false;
                }
                if (prof_on) ++gprof_decode.launches;
                cudaError_t e = cudaGraphLaunch(graph_decode, stream);
                if (e != cudaSuccess) {
                    err = std::string("decode graph launch: ") + cudaGetErrorString(e);
                    return false;
                }
            } else {
                if (!run_decode_body(err)) return false;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                err = "decode fast sync failed";
                return false;
            }
            if (cudaMemcpy(&argmax, argmax_idx_dev, 4, cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
                err = "decode fast argmax copy";
                return false;
            }
            if (logits_host) {
                logits_host->resize(kVocab);
                if (cudaMemcpy(logits_host->data(), logits_dev, size_t(kVocab) * 4,
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "decode fast logits copy";
                    return false;
                }
            }
        } else {
            pbegin(MgStage::EmbdH2D);
            host_embed_norm(&token_id, 1);
            if (cudaMemcpyAsync(x_buf, host_embed.data(), size_t(kHidden) * 4,
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                err = "decode embed copy failed";
                return false;
            }
            pend();
            const int pos_now = pos;
            for (int l = 0; l < kLayers; ++l) {
                if (!layer_decode(l, pos_now, err)) return false;
            }
            pbegin(MgStage::LmHead);
            cu::final_norm_kernel<<<1, 256, 0, stream>>>(x_buf, output_norm, 1, kHidden,
                                                         kEpsPre, xfin_f32, nullptr);
            pend();
            if (!head_gemv_row(0, logits_host, argmax, err)) return false;
        }
        pos += 1;
        if (prof_on) tokens_profiled += 1;
        return cuda_ok("decode_step", err);
    }
};

const char* mg_stage_name(MgStage s) {
    switch (s) {
        case MgStage::EmbdH2D: return "embd_h2d";
        case MgStage::Dequant: return "dequant";
        case MgStage::AttnNorm: return "attn_norm";
        case MgStage::QkvgProj: return "qkvg_proj";
        case MgStage::QkNormRope: return "qk_norm_rope";
        case MgStage::AttnSwa: return "attn_swa";
        case MgStage::AttnGlobal: return "attn_global";
        case MgStage::AttnGateOut: return "attn_gate_out";
        case MgStage::PostAttnNorm: return "post_attn_norm";
        case MgStage::FfnNorm: return "ffn_norm";
        case MgStage::FfnGateUp: return "ffn_gate_up";
        case MgStage::FfnDown: return "ffn_down";
        case MgStage::PostFfnNorm: return "post_ffn_norm";
        case MgStage::LmHead: return "lm_head";
        case MgStage::Misc: return "misc";
        case MgStage::Count: return "count";
    }
    return "misc";
}

// ---------------------------------------------------------------------------
// Table init + dequant self-test
// ---------------------------------------------------------------------------
namespace {

bool ensure_tables(std::string& err) {
    static bool done = false;
    if (done) return true;
    auto copy = [&](auto& dev, const auto& host, const char* name) -> bool {
        cudaError_t e = cudaMemcpyToSymbol(dev, &host, sizeof(host));
        if (e != cudaSuccess) {
            err = std::string("cudaMemcpyToSymbol ") + name + ": " +
                  cudaGetErrorString(e);
            return false;
        }
        return true;
    };
    if (!copy(cu::d_iq2xxs_grid, iq2xxs_grid, "iq2xxs")) return false;
    if (!copy(cu::d_iq2xs_grid, iq2xs_grid, "iq2xs")) return false;
    if (!copy(cu::d_iq2s_grid, iq2s_grid, "iq2s")) return false;
    if (!copy(cu::d_iq3xxs_grid, iq3xxs_grid, "iq3xxs")) return false;
    if (!copy(cu::d_iq3s_grid, iq3s_grid, "iq3s")) return false;
    if (!copy(cu::d_iq1s_grid, iq1s_grid, "iq1s")) return false;
    if (!copy(cu::d_ksigns_iq2xs, ksigns_iq2xs, "ksigns")) return false;
    if (!copy(cu::d_kvalues_iq4nl, kvalues_iq4nl, "kvalues")) return false;
    {
        uint32_t q20[256];
        for (int b = 0; b < 256; ++b) {
            uint32_t w = 0;
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = (uint32_t(b) >> (2 * j)) & 3u;
                w |= ((c - 1u) & 0xFFu) << (8 * j);
            }
            q20[b] = w;
        }
        cudaError_t e = cudaMemcpyToSymbol(s8::d_q2_0_pack, q20, sizeof(q20));
        if (e != cudaSuccess) {
            err = std::string("cudaMemcpyToSymbol q2_0_pack: ") +
                  cudaGetErrorString(e);
            return false;
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        err = "quant table init failed";
        return false;
    }
    done = true;
    return true;
}

}  // namespace

bool mg_gpu_dequant_check(const uint8_t* host_src, uint32_t type, int64_t elems,
                          MgDequantCheck& out, std::string& err) {
    out = MgDequantCheck{};
    if (!ensure_tables(err)) return false;
    const int be = int(type_block_elems(type));
    const int bb = int(type_block_bytes(type));
    if (be <= 0 || elems <= 0 || (elems % 8) != 0 || (elems % be) != 0) {
        err = "mg_gpu_dequant_check: bad args";
        return false;
    }
    std::vector<float> cpu(static_cast<size_t>(elems));
    dequant_row(type, host_src, elems, cpu.data());
    const size_t qbytes = size_t(elems / be) * size_t(bb);
    uint8_t* d_src = nullptr;
    float* d_dst = nullptr;
    if (cudaMalloc(&d_src, qbytes) != cudaSuccess ||
        cudaMalloc(&d_dst, size_t(elems) * 4) != cudaSuccess) {
        err = "mg_gpu_dequant_check: cudaMalloc failed";
        if (d_src) cudaFree(d_src);
        if (d_dst) cudaFree(d_dst);
        return false;
    }
    cudaMemcpy(d_src, host_src, qbytes, cudaMemcpyHostToDevice);
    launch_dequant_f32(type, d_src, elems, d_dst, 0);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "mg_gpu_dequant_check: kernel failed";
        cudaFree(d_src);
        cudaFree(d_dst);
        return false;
    }
    std::vector<float> gpu(static_cast<size_t>(elems));
    cudaMemcpy(gpu.data(), d_dst, size_t(elems) * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_src);
    cudaFree(d_dst);
    double mx = 0.0;
    int bad = 0;
    for (int64_t i = 0; i < elems; ++i) {
        const float a = cpu[size_t(i)];
        const float b = gpu[size_t(i)];
        if (!std::isfinite(a) || !std::isfinite(b)) ++bad;
        const double d = std::fabs(double(a) - double(b));
        if (d > mx) mx = d;
    }
    out.max_abs = mx;
    out.nan_inf = bad;
    out.elems = int(elems);
    return true;
}

// ---------------------------------------------------------------------------
// Stage 0 exact s8 decode check
// ---------------------------------------------------------------------------
namespace {

template <int QT>
__global__ void __launch_bounds__(256) s8_check_kernel(const uint8_t* __restrict__ row,
                                                       int n_pieces, bool iq2_single,
                                                       float* __restrict__ out,
                                                       uint32_t* __restrict__ ovf) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_pieces) return;
    const int64_t k32 = i >> 1;
    const int half = i & 1;
    s8::Piece16 p;
    s8::decode_piece16<QT>(row, k32, half, iq2_single, p);
    float v[16];
    s8::reconstruct16<QT>(p, v, iq2_single);
    float* d = out + size_t(i) * 16;
#pragma unroll
    for (int j = 0; j < 16; ++j) d[j] = v[j];
    if (p.ovf) atomicAdd(ovf, uint32_t(__popc(p.ovf)));
}

template <int QT>
bool launch_s8_check(const uint8_t* src, float* dst, int n_pieces, bool iq2_single,
                     uint32_t* ovf, std::string& err) {
    const int blocks = (n_pieces + 255) / 256;
    s8_check_kernel<QT><<<blocks, 256>>>(src, n_pieces, iq2_single, dst, ovf);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("s8_check kernel failed for type ") + type_name(QT);
        return false;
    }
    return true;
}

// Stage 0 exact s8 decode-contract GEMM check (test-only): each thread
// computes one output element Y[t][o] by decoding 32-element groups through
// s8::decode_piece16 / reconstruct16 and accumulating in double precision
// against the q8_1 activation. 0 spills.
template <int QT>
__global__ void __launch_bounds__(256) s8_contract_gemm_kernel(
    const uint8_t* __restrict__ W, int O, const int8_t* __restrict__ Xs8,
    const float* __restrict__ dX, int T, int K, float* __restrict__ Y,
    bool iq2_single) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (idx >= T * O) return;
    const int t = idx / O;
    const int o = idx - t * O;
    const int k32n = K >> 5;
    const uint8_t* row =
        W + size_t(o) * (size_t(K) / size_t(type_block_elems(QT))) *
                size_t(type_block_bytes(QT));
    const int8_t* xr = Xs8 + size_t(t) * size_t(K);
    const float* dxr = dX + size_t(t) * size_t(k32n);
    double acc = 0.0;
    for (int g = 0; g < k32n; ++g) {
        s8::Piece16 lo, hi;
        s8::decode_piece16<QT>(row, g, 0, iq2_single, lo);
        s8::decode_piece16<QT>(row, g, 1, iq2_single, hi);
        float w16[16];
        s8::reconstruct16<QT>(lo, w16, iq2_single);
        double dot = 0.0;
        const int8_t* xg = xr + g * 32;
#pragma unroll
        for (int j = 0; j < 16; ++j) dot += double(w16[j]) * double(int(xg[j]));
        s8::reconstruct16<QT>(hi, w16, iq2_single);
#pragma unroll
        for (int j = 0; j < 16; ++j) dot += double(w16[j]) * double(int(xg[16 + j]));
        acc += dot * double(dxr[g]);
    }
    Y[size_t(t) * size_t(O) + size_t(o)] = float(acc);
}

template <int QT>
void launch_s8_contract_t(const uint8_t* W, int O, const int8_t* Xs8, const float* dX,
                          int T, int K, float* Y, bool iq2_single,
                          cudaStream_t stream) {
    const int total = T * O;
    s8_contract_gemm_kernel<QT><<<(total + 255) / 256, 256, 0, stream>>>(
        W, O, Xs8, dX, T, K, Y, iq2_single);
}

void launch_s8_contract_gemm(uint32_t type, const uint8_t* W, int O, const int8_t* Xs8,
                             const float* dX, int T, int K, float* Y, bool iq2_single,
                             cudaStream_t stream) {
    switch (type) {
        case T_Q8_0: launch_s8_contract_t<T_Q8_0>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_Q2_0: launch_s8_contract_t<T_Q2_0>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_Q2_K: launch_s8_contract_t<T_Q2_K>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_Q3_K: launch_s8_contract_t<T_Q3_K>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_Q4_K: launch_s8_contract_t<T_Q4_K>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_IQ2_XXS: launch_s8_contract_t<T_IQ2_XXS>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_IQ2_XS: launch_s8_contract_t<T_IQ2_XS>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_IQ3_XXS: launch_s8_contract_t<T_IQ3_XXS>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_IQ1_S: launch_s8_contract_t<T_IQ1_S>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_IQ3_S: launch_s8_contract_t<T_IQ3_S>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_IQ2_S: launch_s8_contract_t<T_IQ2_S>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_IQ4_XS: launch_s8_contract_t<T_IQ4_XS>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        case T_IQ1_M: launch_s8_contract_t<T_IQ1_M>(W, O, Xs8, dX, T, K, Y, iq2_single, stream); break;
        default: break;
    }
}

}  // namespace

bool mg_gpu_s8_check(const uint8_t* host_src, uint32_t type, int64_t elems,
                     bool iq2_single, MgS8Check& out, std::string& err) {
    out = MgS8Check{};
    if (!ensure_tables(err)) return false;
    if (elems <= 0 || (elems % 16) != 0) {
        err = "mg_gpu_s8_check: elems must be positive multiple of 16";
        return false;
    }
    // Quantized types only.
    bool supported = false;
    switch (type) {
        case T_Q8_0: case T_Q2_0: case T_Q2_K: case T_Q3_K: case T_Q4_K:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ3_XXS: case T_IQ1_S: case T_IQ3_S:
        case T_IQ2_S: case T_IQ4_XS: case T_IQ1_M:
            supported = true;
            break;
        default: break;
    }
    if (!supported) {
        err = "mg_gpu_s8_check: unsupported type " + std::to_string(type);
        return false;
    }
    const uint64_t qbytes = row_bytes(type, uint64_t(elems));
    std::vector<float> cpu(static_cast<size_t>(elems));
    dequant_row(type, host_src, elems, cpu.data());
    uint8_t* d_src = nullptr;
    float* d_dst = nullptr;
    uint32_t* d_ovf = nullptr;
    if (cudaMalloc(&d_src, qbytes) != cudaSuccess ||
        cudaMalloc(&d_dst, size_t(elems) * 4) != cudaSuccess ||
        cudaMalloc(&d_ovf, 4) != cudaSuccess) {
        err = "mg_gpu_s8_check: cudaMalloc failed";
        if (d_src) cudaFree(d_src);
        if (d_dst) cudaFree(d_dst);
        if (d_ovf) cudaFree(d_ovf);
        return false;
    }
    cudaMemcpy(d_src, host_src, qbytes, cudaMemcpyHostToDevice);
    cudaMemset(d_ovf, 0, 4);
    const int n_pieces = int(elems / 16);
    bool ok = true;
#define MG_S8_CASE(T)                                                                    \
    case T:                                                                              \
        ok = launch_s8_check<T>(d_src, d_dst, n_pieces, iq2_single, d_ovf, err);          \
        break;
    switch (type) {
        MG_S8_CASE(T_Q8_0)
        MG_S8_CASE(T_Q2_0)
        MG_S8_CASE(T_Q2_K)
        MG_S8_CASE(T_Q3_K)
        MG_S8_CASE(T_Q4_K)
        MG_S8_CASE(T_IQ2_XXS)
        MG_S8_CASE(T_IQ2_XS)
        MG_S8_CASE(T_IQ3_XXS)
        MG_S8_CASE(T_IQ1_S)
        MG_S8_CASE(T_IQ3_S)
        MG_S8_CASE(T_IQ2_S)
        MG_S8_CASE(T_IQ4_XS)
        MG_S8_CASE(T_IQ1_M)
        default: ok = false; break;
    }
#undef MG_S8_CASE
    if (!ok) {
        cudaFree(d_src);
        cudaFree(d_dst);
        cudaFree(d_ovf);
        return false;
    }
    std::vector<float> gpu(static_cast<size_t>(elems));
    uint32_t ovf = 0;
    cudaMemcpy(gpu.data(), d_dst, size_t(elems) * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&ovf, d_ovf, 4, cudaMemcpyDeviceToHost);
    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_ovf);
    double mx = 0.0, sumsq = 0.0, refsq = 0.0;
    int bad = 0;
    for (int64_t i = 0; i < elems; ++i) {
        const float a = cpu[size_t(i)];
        const float b = gpu[size_t(i)];
        if (!std::isfinite(a) || !std::isfinite(b)) ++bad;
        const double d = double(b) - double(a);
        const double ad = std::fabs(d);
        if (ad > mx) mx = ad;
        sumsq += d * d;
        refsq += double(a) * double(a);
    }
    out.max_abs = mx;
    out.rms = std::sqrt(sumsq / double(elems));
    out.ref_rms = std::sqrt(refsq / double(elems));
    out.nan_inf = bad;
    out.elems = int(elems);
    out.ovf_elems = ovf;
    return true;
}

bool mg_gpu_s8_gemm_check(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                          bool iq2_single, double& max_abs, double& max_rel,
                          std::string& err) {
    if (!ensure_tables(err)) return false;
    // Deterministic activation grid: each 32-group spans exactly +-127 so
    // CPU q8_1 reproduces the codes exactly (dx*qx ~= x to fp rounding).
    std::vector<float> x(size_t(T) * K);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int j = k & 31;
            int qv;
            if (j == 0) qv = 127;
            else if (j == 1) qv = -127;
            else qv = ((j * 17 + t * 23 + (k >> 5) * 7) % 251) - 125;
            x[size_t(t) * K + k] = float(qv) * 0.01f;
        }
    // CPU q8_1 quantization.
    std::vector<int8_t> xq(size_t(T) * K);
    std::vector<float> dx(size_t(T) * (K / 32));
    std::vector<float> sx(size_t(T) * (K / 8));
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < K / 32; ++g) {
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) {
                const float v = x[size_t(t) * K + g * 32 + j];
                amax = std::fmax(amax, std::fabs(v));
            }
            const float d = (amax > 0.f) ? amax / 127.f : 1.f;
            const float inv = (amax > 0.f) ? 127.f / amax : 0.f;
            dx[size_t(t) * (K / 32) + g] = d;
            for (int e = 0; e < 4; ++e) {
                float s = 0.f;
                for (int j = 0; j < 8; ++j) {
                    const float v = x[size_t(t) * K + g * 32 + e * 8 + j];
                    float q = std::nearbyint(v * inv);
                    if (q > 127.f) q = 127.f;
                    if (q < -127.f) q = -127.f;
                    xq[size_t(t) * K + g * 32 + e * 8 + j] = int8_t(q);
                    s += v;
                }
                sx[size_t(t) * (K / 8) + g * 4 + e] = s;
            }
        }
    }
    // Reference: dequant W and dot with (d_x * q_x) (exact for B==0 types).
    std::vector<float> wf(size_t(O) * K);
    dequant_matrix(type, host_w, O, K, wf.data());
    std::vector<float> ref(size_t(T) * O, 0.f);
    for (int t = 0; t < T; ++t)
        for (int o = 0; o < O; ++o) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                const float xv =
                    float(xq[size_t(t) * K + k]) * dx[size_t(t) * (K / 32) + (k / 32)];
                acc += double(wf[size_t(o) * K + k]) * double(xv);
            }
            ref[size_t(t) * O + o] = float(acc);
        }
    const uint64_t wbytes = row_bytes(type, uint64_t(K)) * uint64_t(O);
    uint8_t* dW = nullptr;
    int8_t* dXq = nullptr;
    float *dDx = nullptr, *dSx = nullptr, *dY = nullptr;
    if (cudaMalloc(&dW, wbytes) != cudaSuccess ||
        cudaMalloc(&dXq, xq.size()) != cudaSuccess ||
        cudaMalloc(&dDx, dx.size() * 4) != cudaSuccess ||
        cudaMalloc(&dSx, sx.size() * 4) != cudaSuccess ||
        cudaMalloc(&dY, ref.size() * 4) != cudaSuccess) {
        err = "s8_gemm_check cudaMalloc";
        return false;
    }
    cudaMemcpy(dW, host_w, wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dXq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dDx, dx.data(), dx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dSx, sx.data(), sx.size() * 4, cudaMemcpyHostToDevice);
    launch_s8_contract_gemm(type, dW, O, dXq, dDx, T, K, dY, iq2_single, 0);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "s8_gemm_check kernel failed";
        return false;
    }
    std::vector<float> got(ref.size());
    cudaMemcpy(got.data(), dY, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dW); cudaFree(dXq); cudaFree(dDx); cudaFree(dSx); cudaFree(dY);
    max_abs = 0.0; max_rel = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(double(got[i]) - double(ref[i]));
        if (d > max_abs) max_abs = d;
        const double r = d / (std::fabs(double(ref[i])) + 1e-3);
        if (r > max_rel) max_rel = r;
    }
    return true;
}

namespace {

template <int QT>
__global__ void lane8_check_kernel(const uint8_t* __restrict__ row, int ngroups,
                                   float* __restrict__ out) {
    const int idx = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    const int total = ngroups * 4;
    if (idx >= total) return;
    const int g = idx >> 2;
    const int e = idx & 3;
    constexpr int kStepBytes =
        (256 / int(type_block_elems(QT))) * int(type_block_bytes(QT));
    const uint8_t* row_c = row + int64_t(g >> 3) * kStepBytes;
    uint32_t w0, w1, w0b, w1b, ovf;
    float A, B, A2;
    fd::decode_lane8<QT, false, false, false>(row_c, nullptr, g & 7, e, w0, w1, A, B, w0b,
                                              w1b, A2, ovf);
    s8::Piece16 p;
    s8::decode_piece16<QT>(row, g, e >> 1, false, p);
    const uint32_t t0 = p.qw[(e & 1) * 2], t1 = p.qw[(e & 1) * 2 + 1];
    const uint32_t t0b = p.qw2[(e & 1) * 2], t1b = p.qw2[(e & 1) * 2 + 1];
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t lw = (j < 4) ? w0 : w1;
        const uint32_t lwb = (j < 4) ? w0b : w1b;
        const uint32_t tw = (j < 4) ? t0 : t1;
        const uint32_t twb = (j < 4) ? t0b : t1b;
        const int lb = int((lw >> (8 * (j & 3))) & 0xFFu);
        const int tb = int((tw >> (8 * (j & 3))) & 0xFFu);
        float v1 = A * float(int8_t(uint8_t(lb))) - B;
        float v2 = p.A * float(int8_t(uint8_t(tb))) -
                   ((s8::Trait<QT>::kNB > 0) ? p.B[e & 1] : 0.f);
        if constexpr (s8::Trait<QT>::kIq2) {
            const int lbb = int((lwb >> (8 * (j & 3))) & 0xFFu);
            const int tbb = int((twb >> (8 * (j & 3))) & 0xFFu);
            v1 += A2 * float(int8_t(uint8_t(lbb)));
            v2 += p.A2 * float(int8_t(uint8_t(tbb)));
        }
        if constexpr (s8::Trait<QT>::kOvf) {
            if (ovf & (1u << j)) v1 += A;
            if (p.ovf & (1u << (8 * (e & 1) + j))) v2 += p.A;
        }
        mx = fmaxf(mx, fabsf(v1 - v2));
    }
    out[idx] = mx;
}

}  // namespace

bool mg_gpu_lane8_check(const uint8_t* host_src, uint32_t type, int64_t elems,
                        double& max_abs, std::string& err) {
    max_abs = 0.0;
    if (!ensure_tables(err)) return false;
    if (elems <= 0 || (elems % 256) != 0) {
        err = "lane8_check: elems must be a positive multiple of 256";
        return false;
    }
    const int ngroups = int(elems / 32);
    const uint64_t qbytes = row_bytes(type, uint64_t(elems));
    uint8_t* d_src = nullptr;
    float* d_out = nullptr;
    if (cudaMalloc(&d_src, qbytes) != cudaSuccess ||
        cudaMalloc(&d_out, size_t(ngroups) * 4 * 4) != cudaSuccess) {
        err = "lane8_check cudaMalloc failed";
        if (d_src) cudaFree(d_src);
        if (d_out) cudaFree(d_out);
        return false;
    }
    cudaMemcpy(d_src, host_src, qbytes, cudaMemcpyHostToDevice);
    const int total = ngroups * 4;
    const int blocks = (total + 255) / 256;
    switch (type) {
        case T_Q8_0: lane8_check_kernel<T_Q8_0><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_Q2_0: lane8_check_kernel<T_Q2_0><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_Q2_K: lane8_check_kernel<T_Q2_K><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_Q3_K: lane8_check_kernel<T_Q3_K><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_Q4_K: lane8_check_kernel<T_Q4_K><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_IQ2_XXS: lane8_check_kernel<T_IQ2_XXS><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_IQ2_XS: lane8_check_kernel<T_IQ2_XS><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_IQ3_XXS: lane8_check_kernel<T_IQ3_XXS><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_IQ1_S: lane8_check_kernel<T_IQ1_S><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_IQ3_S: lane8_check_kernel<T_IQ3_S><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_IQ2_S: lane8_check_kernel<T_IQ2_S><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_IQ4_XS: lane8_check_kernel<T_IQ4_XS><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        case T_IQ1_M: lane8_check_kernel<T_IQ1_M><<<blocks, 256>>>(d_src, ngroups, d_out); break;
        default:
            err = "lane8_check: unsupported type";
            cudaFree(d_src);
            cudaFree(d_out);
            return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "lane8_check kernel failed";
        cudaFree(d_src);
        cudaFree(d_out);
        return false;
    }
    std::vector<float> host(static_cast<size_t>(total), 0.f);
    cudaMemcpy(host.data(), d_out, size_t(total) * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_src);
    cudaFree(d_out);
    for (float v : host) max_abs = std::max(max_abs, double(v));
    return true;
}

bool mg_gpu_verify_gemm_check(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                              double& max_rel, std::string& err) {
    max_rel = 0.0;
    if (!ensure_tables(err)) return false;
    if (O <= 0 || O > 8192 || (K % 256) != 0 || T < 2 || T > 16) {
        err = "verify_gemm_check: bad args";
        return false;
    }
    // Deterministic activation (moderate magnitudes), exact q8_1 quantization.
    std::vector<float> x(size_t(T) * K);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int j = k & 31;
            float v;
            if (j == 0) v = 0.9f + 0.1f * t;
            else if (j == 1) v = -0.7f + 0.05f * t;
            else v = 0.01f * float(((k * 37 + t * 53) % 101) - 50);
            x[size_t(t) * K + k] = v;
        }
    std::vector<int8_t> qx(size_t(T) * K);
    std::vector<float> dx(size_t(T) * (K / 32));
    std::vector<float> sx8(size_t(T) * (K / 8));
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < K / 32; ++g) {
            float amax = 0.f;
            for (int j = 0; j < 32; ++j)
                amax = std::max(amax, std::fabs(x[size_t(t) * K + g * 32 + j]));
            const float d = (amax > 0.f) ? amax / 127.f : 0.f;
            const float inv = (amax > 0.f) ? 127.f / amax : 0.f;
            dx[size_t(t) * (K / 32) + g] = d;
            for (int e = 0; e < 4; ++e) {
                float s = 0.f;
                for (int j = 0; j < 8; ++j) {
                    const float v = x[size_t(t) * K + g * 32 + e * 8 + j];
                    float q = std::nearbyint(v * inv);
                    if (q > 127.f) q = 127.f;
                    if (q < -127.f) q = -127.f;
                    qx[size_t(t) * K + g * 32 + e * 8 + j] = int8_t(q);
                    s += v;
                }
                sx8[size_t(t) * (K / 8) + g * 4 + e] = s;
            }
        }
    }
    const uint64_t wbytes = row_bytes(type, uint64_t(K)) * uint64_t(O);
    uint8_t* dW = nullptr;
    int8_t* dQx = nullptr;
    float *dDx = nullptr, *dSx = nullptr, *dYv = nullptr, *dYd = nullptr;
    float* dScratch = nullptr;
    if (cudaMalloc(&dW, wbytes) != cudaSuccess ||
        cudaMalloc(&dQx, qx.size()) != cudaSuccess ||
        cudaMalloc(&dDx, dx.size() * 4) != cudaSuccess ||
        cudaMalloc(&dSx, sx8.size() * 4) != cudaSuccess ||
        cudaMalloc(&dYv, size_t(T) * O * 4) != cudaSuccess ||
        cudaMalloc(&dYd, size_t(O) * 4) != cudaSuccess ||
        cudaMalloc(&dScratch, size_t(8) * 16 * 8192 * 4) != cudaSuccess) {
        err = "verify_gemm_check cudaMalloc failed";
        return false;
    }
    cudaMemcpy(dW, host_w, wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dQx, qx.data(), qx.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dDx, dx.data(), dx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dSx, sx8.data(), sx8.size() * 4, cudaMemcpyHostToDevice);
    ver_gemm(type, dW, O, K, T, dQx, dDx, dSx, dYv, dScratch, 0);
    if (!check_cuda("verify_gemm_check ver", err)) return false;  // note: uses cudaGetLastError
    std::vector<float> yv(static_cast<size_t>(T) * size_t(O), 0.f);
    std::vector<float> yd(static_cast<size_t>(O), 0.f);
    cudaMemcpy(yv.data(), dYv, yv.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0.0, scale = 0.0;
    for (int t = 0; t < T; ++t) {
        fd_gemv(type, dW, O, K, dQx + size_t(t) * K, dDx + size_t(t) * (K / 32),
                dSx + size_t(t) * (K / 8), dYd, 0);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "verify_gemm_check dp4a failed";
            return false;
        }
        cudaMemcpy(yd.data(), dYd, yd.size() * 4, cudaMemcpyDeviceToHost);
        for (int o = 0; o < O; ++o) {
            const double d = std::fabs(double(yv[size_t(t) * O + o]) - double(yd[size_t(o)]));
            if (d > worst) worst = d;
            scale = std::max(scale, std::fabs(double(yd[size_t(o)])));
        }
    }
    cudaFree(dW); cudaFree(dQx); cudaFree(dDx); cudaFree(dSx); cudaFree(dYv); cudaFree(dYd);
    cudaFree(dScratch);
    max_rel = (scale > 0.0) ? (worst / scale) : worst;
    return true;
}

bool mg_gpu_s8_gemm_bench(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                          bool iq2_single, int iters, double& ms, double& tops,
                          std::string& err) {
    (void)iq2_single;
    if (!ensure_tables(err)) return false;
    if (O <= 0 || K <= 0 || (K % 256) != 0 || T < 2 || T > 16 || iters < 1) {
        err = "s8_gemm_bench: bad args";
        return false;
    }
    const uint64_t wbytes = row_bytes(type, uint64_t(K)) * uint64_t(O);
    uint8_t* dW = nullptr;
    int8_t* dQx = nullptr;
    float *dDx = nullptr, *dSx = nullptr, *dY = nullptr;
    float* dScratch = nullptr;
    if (cudaMalloc(&dW, wbytes) != cudaSuccess ||
        cudaMalloc(&dQx, size_t(T) * K) != cudaSuccess ||
        cudaMalloc(&dDx, size_t(T) * (K / 32) * 4) != cudaSuccess ||
        cudaMalloc(&dSx, size_t(T) * (K / 8) * 4) != cudaSuccess ||
        cudaMalloc(&dY, size_t(T) * O * 4) != cudaSuccess ||
        cudaMalloc(&dScratch, size_t(8) * 16 * 8192 * 4) != cudaSuccess) {
        err = "s8_gemm_bench cudaMalloc";
        return false;
    }
    cudaMemcpy(dW, host_w, wbytes, cudaMemcpyHostToDevice);
    std::vector<int8_t> qx(size_t(T) * K);
    std::vector<float> dx(size_t(T) * (K / 32)), sx(size_t(T) * (K / 8));
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k)
            qx[size_t(t) * K + k] = int8_t(((k * 37 + t * 53) % 253) - 126);
        for (int g = 0; g < K / 32; ++g) dx[size_t(t) * (K / 32) + g] = 0.01f + 0.001f * t;
        for (int e = 0; e < K / 8; ++e) sx[size_t(t) * (K / 8) + e] = 0.05f * float((e + t) % 7);
    }
    cudaMemcpy(dQx, qx.data(), qx.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dDx, dx.data(), dx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dSx, sx.data(), sx.size() * 4, cudaMemcpyHostToDevice);
    ver_gemm(type, dW, O, K, T, dQx, dDx, dSx, dY, dScratch, 0);
    {
        cudaError_t we = cudaDeviceSynchronize();
        if (we != cudaSuccess) {
            err = std::string("s8_gemm_bench warmup failed: ") + cudaGetErrorString(we);
            return false;
        }
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int i = 0; i < iters; ++i)
        ver_gemm(type, dW, O, K, T, dQx, dDx, dSx, dY, dScratch, 0);
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ems = 0.f;
    cudaEventElapsedTime(&ems, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    ms = double(ems) / double(iters);
    tops = 2.0 * double(T) * double(O) * double(K) / (ms * 1e9);
    cudaFree(dW); cudaFree(dQx); cudaFree(dDx); cudaFree(dSx); cudaFree(dY);
    cudaFree(dScratch);
    return true;
}

bool mg_gpu_fd_gemv_bench(uint32_t type, int O, int K, int iters, double& ms,
                          double& gbs, std::string& err) {
    if (!ensure_tables(err)) return false;
    const uint64_t wbytes = row_bytes(type, uint64_t(K)) * uint64_t(O);
    uint8_t* dW = nullptr;
    int8_t* dQx = nullptr;
    float *dDx = nullptr, *dSx = nullptr, *dY = nullptr;
    if (cudaMalloc(&dW, wbytes) != cudaSuccess ||
        cudaMalloc(&dQx, size_t(K)) != cudaSuccess ||
        cudaMalloc(&dDx, size_t(K / 32) * 4) != cudaSuccess ||
        cudaMalloc(&dSx, size_t(K / 8) * 4) != cudaSuccess ||
        cudaMalloc(&dY, size_t(O) * 4) != cudaSuccess) {
        err = "fd_gemv_bench cudaMalloc";
        return false;
    }
    cudaMemset(dW, 0x55, wbytes);
    std::vector<int8_t> qx(static_cast<size_t>(K));
    std::vector<float> dx(static_cast<size_t>(K / 32));
    std::vector<float> sx(static_cast<size_t>(K / 8));
    for (int k = 0; k < K; ++k) qx[size_t(k)] = int8_t(((k * 37) % 253) - 126);
    for (int g = 0; g < K / 32; ++g) dx[size_t(g)] = 0.011f + 0.001f * (g & 7);
    for (int e = 0; e < K / 8; ++e) sx[size_t(e)] = 0.05f * float((e & 3));
    cudaMemcpy(dQx, qx.data(), qx.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dDx, dx.data(), dx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dSx, sx.data(), sx.size() * 4, cudaMemcpyHostToDevice);
    fd_gemv(type, dW, O, K, dQx, dDx, dSx, dY, 0);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "fd_gemv_bench warmup failed";
        return false;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, 0);
    for (int i = 0; i < iters; ++i) fd_gemv(type, dW, O, K, dQx, dDx, dSx, dY, 0);
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ems = 0.f;
    cudaEventElapsedTime(&ems, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    ms = double(ems) / double(iters);
    gbs = double(wbytes) / (ms * 1e6);
    cudaFree(dW); cudaFree(dQx); cudaFree(dDx); cudaFree(dSx); cudaFree(dY);
    return true;
}

bool mg_gpu_s8_coarse_check(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                            int group, bool magic, double& max_rel, std::string& err) {
    max_rel = 0.0;
    if (!ensure_tables(err)) return false;
    const int gn = s8c::s8_group_gn(group);
    if (gn == 0 || O <= 0 || O > 65535 || K <= 0 || (K % (64 * gn)) != 0 || T < 1 ||
        T > 256) {
        err = "s8_coarse_check: bad args";
        return false;
    }
    // Deterministic activation rows [T][K] (moderate magnitudes).
    std::vector<float> x(size_t(T) * size_t(K));
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int j = k & 31;
            float v;
            if (j == 0) v = 0.9f + 0.1f * t;
            else if (j == 1) v = -0.7f + 0.05f * t;
            else v = 0.01f * float(((k * 37 + t * 53) % 101) - 50);
            x[size_t(t) * K + k] = v;
        }
    // CPU per-group symmetric int8 quantization (matching quant8_pack).
    std::vector<float> wf(size_t(O) * size_t(K));
    dequant_matrix(type, host_w, O, K, wf.data());
    const int nkg = (K / group);  // scale groups per row
    std::vector<int8_t> wq(wf.size());
    std::vector<float> sw(size_t(O) * size_t(nkg));
    for (int o = 0; o < O; ++o) {
        for (int g = 0; g < nkg; ++g) {
            const float* src = wf.data() + size_t(o) * K + size_t(g) * group;
            float amax = 0.f;
            for (int j = 0; j < group; ++j)
                amax = std::fmax(amax, std::fabs(src[j]));
            sw[size_t(o) * nkg + g] = amax / 127.f;
            const float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int8_t* dst = wq.data() + size_t(o) * K + size_t(g) * group;
            for (int j = 0; j < group; ++j) {
                float q = std::nearbyint(src[j] * inv);
                if (q > 127.f) q = 127.f;
                if (q < -127.f) q = -127.f;
                dst[j] = int8_t(q);
            }
        }
    }
    std::vector<int8_t> xq(x.size());
    std::vector<float> sx(size_t(T) * size_t(nkg));
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < nkg; ++g) {
            const float* src = x.data() + size_t(t) * K + size_t(g) * group;
            float amax = 0.f;
            for (int j = 0; j < group; ++j)
                amax = std::fmax(amax, std::fabs(src[j]));
            sx[size_t(t) * nkg + g] = amax / 127.f;
            const float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int8_t* dst = xq.data() + size_t(t) * K + size_t(g) * group;
            for (int j = 0; j < group; ++j) {
                float q = std::nearbyint(src[j] * inv);
                if (q > 127.f) q = 127.f;
                if (q < -127.f) q = -127.f;
                dst[j] = int8_t(q);
            }
        }
    }
    // CPU double reference of the quantized group contract.
    std::vector<float> ref(size_t(T) * size_t(O), 0.f);
    for (int t = 0; t < T; ++t) {
        for (int o = 0; o < O; ++o) {
            double acc = 0.0;
            for (int g = 0; g < nkg; ++g) {
                const int8_t* wr = wq.data() + size_t(o) * K + size_t(g) * group;
                const int8_t* xr = xq.data() + size_t(t) * K + size_t(g) * group;
                double inner = 0.0;
                for (int j = 0; j < group; ++j)
                    inner += double(wr[j]) * double(xr[j]);
                acc += double(sw[size_t(o) * nkg + g]) *
                       double(sx[size_t(t) * nkg + g]) * inner;
            }
            ref[size_t(t) * O + o] = float(acc);
        }
    }
    // Blocked layouts (BN = 256) matching the GPU layouts.
    const int nbk = K >> 6;
    const int n_ot = s8c::ceil_div(O, s8c::kBM);
    const int n_mt = s8c::ceil_div(T, s8c::kBN);
    std::vector<int8_t> wb(size_t(n_ot) * s8c::kBM * size_t(K), 0);
    std::vector<float> swb(size_t(n_ot) * size_t(nkg) * s8c::kBM, 0.f);
    for (int o = 0; o < O; ++o) {
        const int ot = o >> 7;
        const int r = o & 127;
        for (int k = 0; k < K; ++k) {
            const int kb = k >> 6;
            const size_t off =
                ((size_t(ot) * nbk + kb) * 128 + size_t(r)) * 64 + size_t(k & 63);
            wb[off] = wq[size_t(o) * K + k];
            if ((k & (group - 1)) == 0)
                swb[(size_t(ot) * nkg + size_t(kb / gn)) * 128 + size_t(r)] =
                    sw[size_t(o) * nkg + size_t(k / group)];
        }
    }
    std::vector<int8_t> xb(size_t(n_mt) * s8c::kBN * size_t(K), 0);
    std::vector<float> sxb(size_t(n_mt) * size_t(nkg) * s8c::kBN, 0.f);
    for (int t = 0; t < T; ++t) {
        const int mt = t >> 8;
        const int r = t & 255;
        for (int k = 0; k < K; ++k) {
            const int kb = k >> 6;
            const size_t off =
                ((size_t(mt) * nbk + kb) * 256 + size_t(r)) * 64 + size_t(k & 63);
            xb[off] = xq[size_t(t) * K + k];
            if ((k & (group - 1)) == 0)
                sxb[(size_t(mt) * nkg + size_t(kb / gn)) * 256 + size_t(r)] =
                    sx[size_t(t) * nkg + size_t(k / group)];
        }
    }
    const uint64_t wbytes = row_bytes(type, uint64_t(K)) * uint64_t(O);
    uint8_t* dW = nullptr;
    int8_t *dWs8 = nullptr, *dX8 = nullptr;
    float *dSw = nullptr, *dSx = nullptr, *dY = nullptr;
    if (cudaMalloc(&dW, wbytes) != cudaSuccess ||
        cudaMalloc(&dWs8, wb.size()) != cudaSuccess ||
        cudaMalloc(&dSw, swb.size() * 4) != cudaSuccess ||
        cudaMalloc(&dX8, xb.size()) != cudaSuccess ||
        cudaMalloc(&dSx, sxb.size() * 4) != cudaSuccess ||
        cudaMalloc(&dY, size_t(T) * size_t(O) * 4) != cudaSuccess) {
        err = "s8_coarse_check cudaMalloc";
        return false;
    }
    cudaMemcpy(dW, host_w, wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dX8, xb.data(), xb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dSx, sxb.data(), sxb.size() * 4, cudaMemcpyHostToDevice);
    s8c::launch_dequant_s8_blk(type, dW, dWs8, dSw, O, K, group, 0);
    const cudaError_t de = cudaDeviceSynchronize();
    if (de != cudaSuccess) {
        err = std::string("s8_coarse_check dequant: ") + cudaGetErrorString(de);
        return false;
    }
    if (magic)
        s8c::launch_gemm_magic(dWs8, dSw, dX8, dSx, O, T, K, dY, group, 0);
    else
        s8c::launch_gemm(dWs8, dSw, dX8, dSx, O, T, K, dY, group, 0);
    const cudaError_t ge = cudaDeviceSynchronize();
    if (ge != cudaSuccess) {
        err = std::string("s8_coarse_check gemm: ") + cudaGetErrorString(ge);
        return false;
    }
    std::vector<float> got(size_t(T) * size_t(O));
    cudaMemcpy(got.data(), dY, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dW);
    cudaFree(dWs8);
    cudaFree(dSw);
    cudaFree(dX8);
    cudaFree(dSx);
    cudaFree(dY);
    double worst = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(double(got[i]) - double(ref[i]));
        const double r = d / (std::fabs(double(ref[i])) + 1.0);
        if (r > worst) worst = r;
    }
    max_rel = worst;
    return true;
}

// ---------------------------------------------------------------------------
// MgGpu public API
// ---------------------------------------------------------------------------
MgGpu::MgGpu() = default;
MgGpu::~MgGpu() { shutdown(); }

bool MgGpu::init(const MgModel& model, const MgGpuOptions& opts, std::string& err) {
    shutdown();
    std::string terr;
    if (!ensure_tables(terr)) {
        err = terr;
        return false;
    }
    impl_ = new Impl();
    if (!impl_->init(model, opts, err)) {
        delete impl_;
        impl_ = nullptr;
        return false;
    }
    opts_ = opts;
    metrics_ = MgGpuMetrics{};
    prof_active_ = false;
    prof_pending_ = false;
    pos_ = 0;
    return true;
}

void MgGpu::shutdown() {
    if (impl_) {
        impl_->free_workspace();
        delete impl_;
        impl_ = nullptr;
    }
    pos_ = 0;
}

void MgGpu::reset_kv() {
    if (impl_) {
        impl_->pos = 0;
        impl_->prof_n = 0;
        impl_->last_verify_pos = -1;
        impl_->last_verify_T = 0;
    }
    pos_ = 0;
}

void MgGpu::set_kv_position(int pos) {
    if (!impl_) return;
    if (pos < 0 || pos > impl_->max_ctx) return;
    impl_->pos = pos;
    impl_->last_verify_pos = -1;
    impl_->last_verify_T = 0;
    pos_ = pos;
}

size_t MgGpu::swa_cache_elems() const {
    return impl_ ? impl_->swa_elems() : 0;
}

bool MgGpu::snapshot_swa_cache(uint16_t* dst_pinned, size_t elems, std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    return impl_->snapshot_swa(dst_pinned, elems, err);
}

bool MgGpu::restore_swa_cache(const uint16_t* src_pinned, size_t elems,
                              std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    return impl_->restore_swa(src_pinned, elems, err);
}

bool MgGpu::prefix_reuse_supported() const {
    return impl_ != nullptr && !impl_->opts.prefill_exact && !impl_->opts.attn_fp32_accum;
}

void MgGpu::reset_profile() {
    metrics_ = MgGpuMetrics{};
    if (impl_) {
        impl_->prof_n = 0;
        impl_->tokens_profiled = 0;
        impl_->gprof_decode.launches = 0;
        for (int t = 0; t < 17; ++t) impl_->gprof_verify[t].launches = 0;
    }
}

bool MgGpu::prefill_chunk(const uint32_t* tokens, int T, std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    const bool ok = impl_->prefill_chunk(tokens, T, err);
    pos_ = impl_->pos;
    return ok;
}

bool MgGpu::prefill_chunk_mm(const uint32_t* tokens, int T,
                             const MgVisionSpan* spans, int n_spans,
                             std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    const bool ok = impl_->prefill_chunk_mm(tokens, T, spans, n_spans, err);
    pos_ = impl_->pos;
    return ok;
}

// Chunked prompt prefill shared by the server and speculative runner. Spans
// are given in absolute prompt token coordinates and are split across
// max_chunk boundaries.
bool mg_gpu_prefill_prompt(MgGpu& gpu, const uint32_t* prompt, int P,
                           const MgVisionSpan* spans, int n_spans,
                           int& last_chunk_T, std::string& err,
                           const MgPrefillProgressFn& on_progress) {
    last_chunk_T = 0;
    const auto prog_t0 = std::chrono::steady_clock::now();
    if (P <= 0) {
        err = "empty prompt";
        return false;
    }
    if (n_spans > 0 && spans != nullptr) {
        for (int si = 0; si < n_spans; ++si) {
            const MgVisionSpan& sp = spans[si];
            if (sp.count < 0 || sp.start < 0 || sp.start + sp.count > P ||
                (sp.count > 0 && sp.rows == nullptr)) {
                err = "invalid vision span";
                return false;
            }
        }
    }
    int chunk_max = gpu.options().max_chunk;
    if (chunk_max <= 0) chunk_max = P;
    std::vector<MgVisionSpan> local;
    for (int off = 0; off < P; off += chunk_max) {
        const int T = std::min(chunk_max, P - off);
        local.clear();
        if (spans != nullptr && n_spans > 0) {
            local.reserve(size_t(n_spans));
            for (int si = 0; si < n_spans; ++si) {
                const MgVisionSpan& sp = spans[si];
                const int a = std::max(sp.start, off);
                const int b = std::min(sp.start + sp.count, off + T);
                if (b <= a) continue;
                MgVisionSpan ls;
                ls.start = a - off;
                ls.count = b - a;
                ls.rows = sp.rows + size_t(a - sp.start) * kHidden;
                local.push_back(ls);
            }
        }
        if (!gpu.prefill_chunk_mm(prompt + off, T,
                                  local.empty() ? nullptr : local.data(),
                                  int(local.size()), err))
            return false;
        last_chunk_T = T;
        if (on_progress) {
            MgPrefillProgress pp;
            pp.done = std::min(P, off + T);
            pp.total = P;
            pp.elapsed_s = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - prog_t0)
                               .count();
            on_progress(pp);
        }
    }
    return true;
}

bool MgGpu::compute_final_norm(int T, bool want_f32, bool want_f16, std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    return impl_->compute_final_norm(T, want_f32, want_f16, err);
}

bool MgGpu::head_gemv_row(int row, std::vector<float>* logits_host, int& argmax,
                          std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    return impl_->head_gemv_row(row, logits_host, argmax, err);
}

bool MgGpu::head_ppl_rows(int row0, int M, const uint32_t* targets_host, double& nll_sum,
                          std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    return impl_->head_ppl_rows(row0, M, targets_host, nll_sum, err);
}

bool MgGpu::head_dump_rows(int row0, int M, const std::string& path, std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    return impl_->head_dump_rows(row0, M, path, err);
}

bool MgGpu::prepare_verify(std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    if (!impl_->ensure_head_soa(err)) {
        if (err.empty()) err = "prepare_verify: head type unsupported";
        return false;
    }
    if (!impl_->ensure_verify_bufs(err)) return false;
    if (!impl_->ensure_pos_embed(err)) return false;
    if (cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        err = "prepare_verify sync failed";
        return false;
    }
    return true;
}

bool MgGpu::verify_step(const uint32_t* tokens, int T, std::vector<float>* logits_all,
                        int* argmax_out, std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    const bool ok = impl_->verify_step(tokens, T, logits_all, argmax_out, err);
    pos_ = impl_->pos;
    return ok;
}

bool MgGpu::prepare_decode(std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    if (impl_->opts.decode_exact) return true;
    if (!impl_->ensure_head_soa(err)) {
        if (err.empty()) err = "prepare_decode: head type unsupported";
        return false;
    }
    if (!impl_->ensure_pos_embed(err)) return false;
    if (!impl_->opts.no_graphs) {
        if (!impl_->capture_decode_graph(err)) return false;
    }
    if (cudaStreamSynchronize(impl_->stream) != cudaSuccess) {
        err = "prepare_decode sync failed";
        return false;
    }
    return true;
}

bool MgGpu::decode_step(uint32_t token_id, std::vector<float>* logits_host, int& argmax,
                        std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    const bool ok = impl_->decode_step(token_id, logits_host, argmax, err);
    pos_ = impl_->pos;
    return ok;
}

const float* MgGpu::last_logits_device() const {
    return impl_ ? impl_->logits_dev : nullptr;
}

const uint8_t* MgGpu::head_soa_ptr() const {
    return impl_ ? impl_->head_soa : nullptr;
}

const float* MgGpu::taps_ring_ptr() const {
    return impl_ ? impl_->tap_ring : nullptr;
}

const float* MgGpu::taps_row_ptr(int absolute_pos) const {
    if (!impl_ || !impl_->tap_ring || absolute_pos < 0) return nullptr;
    const int slot = absolute_pos & (kTapRingRows - 1);
    return impl_->tap_ring +
           size_t(slot) * 5ull * size_t(kHidden);
}

int MgGpu::rope_table_rows() const {
    return impl_ ? impl_->rope_rows : 0;
}

const float* MgGpu::rope_cos_ptr() const {
    return impl_ ? impl_->rope_cos : nullptr;
}

const float* MgGpu::rope_sin_ptr() const {
    return impl_ ? impl_->rope_sin : nullptr;
}

bool MgGpu::rollback_to(int new_pos, std::string& err) {
    if (!impl_) {
        err = "engine not initialized";
        return false;
    }
    const bool ok = impl_->rollback_to(new_pos, err);
    pos_ = impl_->pos;
    return ok;
}

void MgGpu::prof_begin(MgStage s) {
    if (impl_ && impl_->prof_on) impl_->pbegin(s);
}
void MgGpu::prof_end(MgStage s) {
    if (impl_ && impl_->prof_on) impl_->pend();
}
void MgGpu::prof_flush() {
    if (impl_ && impl_->prof_on) {
        impl_->prof_flush(metrics_);
        metrics_.tokens = impl_->tokens_profiled;
    }
}

}  // namespace mg
