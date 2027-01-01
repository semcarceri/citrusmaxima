#pragma once
// Wave M5-2 prefill kernels: VRAM-staged packed-expert up/down kernels.
// Used by the async DMA-pipelined expert engine: host suffix experts are
// prefetched into VRAM staging slots via a dedicated copy stream, then
// processed directly from VRAM packed weights without host zero-copy reads.
//
// Up kernel: grid N/64 CTAs (one 64-row packed rowtile each), 256 threads.
// Down kernel: grid N/16 CTAs (16 output rows each), 256 threads, to keep
// enough CTAs for a 768-row output at moderate token counts.
// Both decode IQ blocks from the packed [rowt64][kb][64 rows][BB] layout into
// smem f16 tiles and use mma.m16n8k16 with exact f32 accumulation; no token
// padding beyond groups of 8; up epilogue applies clamp_relu2; down epilogue
// scales by the route weight and scatters into edown[rid][row].
//
// Included inside m5_prefill.cu's anonymous namespace after PfBlockInfo,
// pf_decode_lane, MoeRoute and the mma helpers.

namespace m5pf_w1 {

// Wave 5B C5: double-buffered stage (2 x max BB=110) so cp.async can prefetch
// the next kb while the current kb's decode + MMA run. 47,872 B/CTA still
// allows 2 CTAs/SM on sm_86 (2 x 47,872 = 95,744 <= 102,400 B shared/SM).
constexpr int kMoeUpWsm = 64 * 132 * 4;
constexpr int kMoeUpStageMax = 64 * 110;
constexpr int kMoeUpSmem = kMoeUpWsm + 2 * kMoeUpStageMax;  // wsm + 2 stages
constexpr int kMoeDnSmem = 16 * 132 * 4 + 16 * 110;

template <int TUP>
__global__ void __launch_bounds__(256, 2) moe_up_tile_kernel(
    const uint8_t* __restrict__ packed, const uint16_t* __restrict__ xact, int n_e,
    uint16_t* __restrict__ H) {
    constexpr int BB = PfBlockInfo<TUP>::kBytes;
    extern __shared__ __align__(16) uint8_t sm[];
    uint32_t* wsm = reinterpret_cast<uint32_t*>(sm);  // [64][132] u32 = [64][264] f16
    uint8_t* stage0 = sm + kMoeUpWsm;
    uint8_t* stage1 = stage0 + kMoeUpStageMax;
    const int rowt = int(blockIdx.x);  // 64-row group
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int ngt = (n_e + 7) >> 3;  // number of 8-token n8 tiles
    // Warp assignment: mg = warp&3 (16-row m16 tile), token tiles nt = (warp>>2)+2k
    const int mg = warp & 3;
    const int half = warp >> 2;
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][q] = 0.f;
    const int n16 = (64 * BB) / 16;
    auto issue_stage = [&](int kb, uint8_t* dst) {
        const uint8_t* src = packed + size_t(rowt * 3 + kb) * 64 * BB;
        for (int i = tid; i < n16; i += 256)
            pf_cp_async_16(dst + i * 16, src + i * 16);
    };
    issue_stage(0, stage0);
    pf_cp_async_commit();
    for (int kb = 0; kb < 3; ++kb) {
        if (kb + 1 < 3) {
            uint8_t* dstn = ((kb + 1) & 1) ? stage1 : stage0;
            issue_stage(kb + 1, dstn);
            pf_cp_async_commit();
            pf_cp_async_wait<1>();
        } else {
            pf_cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* stage = (kb & 1) ? stage1 : stage0;
#pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            const int rr = warp + j * 8;
            float v[8];
            pf_decode_lane<TUP>(stage + size_t(rr) * BB, lane, v);
            uint4 out;
            const __half2 h0 = __floats2half2_rn(v[0], v[1]);
            const __half2 h1 = __floats2half2_rn(v[2], v[3]);
            const __half2 h2 = __floats2half2_rn(v[4], v[5]);
            const __half2 h3 = __floats2half2_rn(v[6], v[7]);
            out.x = *reinterpret_cast<const uint32_t*>(&h0);
            out.y = *reinterpret_cast<const uint32_t*>(&h1);
            out.z = *reinterpret_cast<const uint32_t*>(&h2);
            out.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(wsm + rr * 132 + lane * 4) = out;
        }
        __syncthreads();
        const int r0 = mg * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int step = 0; step < 16; ++step) {
            uint32_t a[4];
            ldm_a_x4(a, wsm, mg * 16, step * 16, 264);
#pragma unroll
            for (int li = 0; li < 16; ++li) {
                const int nt = half + li * 2;
                if (nt < ngt) {
                    const int tok_b = nt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok_b < n_e) {
                        const uint16_t* xp = xact + size_t(tok_b) * kLatent + kb * 256 +
                                             step * 16 + 2 * t4;
                        b0 = *reinterpret_cast<const uint32_t*>(xp);
                        b1 = *reinterpret_cast<const uint32_t*>(xp + 8);
                    }
                    pf_mma_m16n8k16(acc[li], a, b0, b1);
                }
            }
        }
    }
    // Epilogue: clamp_relu2 -> H f16, transposed per warp via wsm overlay.
    __syncthreads();
    float* ob = reinterpret_cast<float*>(sm) + size_t(warp) * 128;
#pragma unroll
    for (int li = 0; li < 16; ++li) {
        const int nt = half + li * 2;
        if (nt >= ngt) continue;
        ob[(2 * t4) * 16 + g] = pf_clamp_relu2(acc[li][0]);
        ob[(2 * t4 + 1) * 16 + g] = pf_clamp_relu2(acc[li][1]);
        ob[(2 * t4) * 16 + g + 8] = pf_clamp_relu2(acc[li][2]);
        ob[(2 * t4 + 1) * 16 + g + 8] = pf_clamp_relu2(acc[li][3]);
        __syncwarp();
        const int tl = lane >> 2;
        const int roff = (lane & 3) * 4;
        const int tok = nt * 8 + tl;
        if (tok < n_e) {
            const float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
            const __half2 h0 = __floats2half2_rn(v.x, v.y);
            const __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 o;
            o.x = *reinterpret_cast<const uint32_t*>(&h0);
            o.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(H + size_t(tok) * kExpertHidden + rowt * 64 +
                                      mg * 16 + roff) = o;
        }
        __syncwarp();
    }
}

template <int TDN>
__global__ void __launch_bounds__(256, 4) moe_down_tile_kernel(
    const uint8_t* __restrict__ packed, const uint16_t* __restrict__ H, int n_e,
    const MoeRoute* __restrict__ routes, int off, float* __restrict__ edown, int nb) {
    constexpr int BB = PfBlockInfo<TDN>::kBytes;
    extern __shared__ __align__(16) uint8_t sm[];
    uint32_t* wsm = reinterpret_cast<uint32_t*>(sm);  // [16][132] u32
    uint8_t* stage = sm + 16 * 132 * 4;
    __shared__ int32_t rid_s[kMoeCap];
    __shared__ float w_s[kMoeCap];
    const int g16 = int(blockIdx.x);  // 16-row output block
    const int rowt64 = g16 >> 2;
    const int sub = g16 & 3;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    for (int i = tid; i < n_e; i += 256) {
        const MoeRoute r = routes[off + i];
        rid_s[i] = r.rid;
        w_s[i] = r.w;
    }
    const int ngt = (n_e + 7) >> 3;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][q] = 0.f;
    __syncthreads();  // rid/w ready
    for (int kb = 0; kb < nb; ++kb) {
        const uint8_t* src = packed +
            (size_t(rowt64) * size_t(nb) + size_t(kb)) * 64 * BB +
            size_t(sub) * 16 * BB;
        const int n16 = (16 * BB) / 16;
        for (int i = tid; i < n16; i += 256)
            *reinterpret_cast<uint4*>(stage + i * 16) =
                *reinterpret_cast<const uint4*>(src + i * 16);
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int rr = warp + j * 8;
            float v[8];
            pf_decode_lane<TDN>(stage + size_t(rr) * BB, lane, v);
            uint4 out;
            const __half2 h0 = __floats2half2_rn(v[0], v[1]);
            const __half2 h1 = __floats2half2_rn(v[2], v[3]);
            const __half2 h2 = __floats2half2_rn(v[4], v[5]);
            const __half2 h3 = __floats2half2_rn(v[6], v[7]);
            out.x = *reinterpret_cast<const uint32_t*>(&h0);
            out.y = *reinterpret_cast<const uint32_t*>(&h1);
            out.z = *reinterpret_cast<const uint32_t*>(&h2);
            out.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(wsm + rr * 132 + lane * 4) = out;
        }
        __syncthreads();
        const int r0 = g;
        const int r1 = g + 8;
#pragma unroll
        for (int step = 0; step < 16; ++step) {
            uint32_t a[4];
            ldm_a_x4(a, wsm, 0, step * 16, 264);
#pragma unroll
            for (int li = 0; li < 4; ++li) {
                const int nt = warp + li * 8;
                if (nt < ngt) {
                    const int tok_b = nt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok_b < n_e) {
                        const uint16_t* hp = H + size_t(tok_b) * kExpertHidden + kb * 256 +
                                             step * 16 + 2 * t4;
                        b0 = *reinterpret_cast<const uint32_t*>(hp);
                        b1 = *reinterpret_cast<const uint32_t*>(hp + 8);
                    }
                    pf_mma_m16n8k16(acc[li], a, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    // Epilogue: route-weight scale and scatter into edown[rid][row].
    const int rowbase = g16 * 16;
#pragma unroll
    for (int li = 0; li < 4; ++li) {
        const int nt = warp + li * 8;
        if (nt >= ngt) continue;
        const int tok0 = nt * 8 + 2 * t4;
        const int tok1 = tok0 + 1;
        if (tok0 < n_e) {
            const int rid = rid_s[tok0];
            const float w = w_s[tok0];
            edown[size_t(rid) * kLatent + rowbase + g] = acc[li][0] * w;
            edown[size_t(rid) * kLatent + rowbase + g + 8] = acc[li][2] * w;
        }
        if (tok1 < n_e) {
            const int rid = rid_s[tok1];
            const float w = w_s[tok1];
            edown[size_t(rid) * kLatent + rowbase + g] = acc[li][1] * w;
            edown[size_t(rid) * kLatent + rowbase + g + 8] = acc[li][3] * w;
        }
    }
}

// Zero edown rows for routes served by the CPU offload worker so the GPU
// reduce only sums stale-free GPU route rows plus the CPU per-token buffer.
__global__ void __launch_bounds__(256) moe_zero_routes_kernel(
    const MoeRoute* __restrict__ routes, int off, int n, float* __restrict__ edown) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx >= n * kLatent) return;
    const int i = idx / kLatent;
    const int d = idx - i * kLatent;
    const int rid = routes[off + i].rid;
    edown[size_t(rid) * kLatent + d] = 0.f;
}

template <int TUP>
inline void moe_up_tile_attr() {
    static bool done = false;
    if (done) return;
    cudaFuncSetAttribute(moe_up_tile_kernel<TUP>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeUpSmem);
    cudaFuncSetAttribute(moe_up_tile_kernel<TUP>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
}

inline void moe_up_tile_launch(uint32_t type, const uint8_t* packed,
                               const uint16_t* xact, int n_e, int N,
                               uint16_t* H, cudaStream_t stream) {
    if (n_e <= 0) return;
    const int blocks = N / 64;
    switch (type) {
        case T_IQ2_XXS:
            moe_up_tile_attr<T_IQ2_XXS>();
            moe_up_tile_kernel<T_IQ2_XXS><<<blocks, 256, kMoeUpSmem, stream>>>(
                packed, xact, n_e, H);
            break;
        case T_IQ2_XS:
            moe_up_tile_attr<T_IQ2_XS>();
            moe_up_tile_kernel<T_IQ2_XS><<<blocks, 256, kMoeUpSmem, stream>>>(
                packed, xact, n_e, H);
            break;
        case T_IQ2_S:
            moe_up_tile_attr<T_IQ2_S>();
            moe_up_tile_kernel<T_IQ2_S><<<blocks, 256, kMoeUpSmem, stream>>>(
                packed, xact, n_e, H);
            break;
        case T_IQ3_XXS:
            moe_up_tile_attr<T_IQ3_XXS>();
            moe_up_tile_kernel<T_IQ3_XXS><<<blocks, 256, kMoeUpSmem, stream>>>(
                packed, xact, n_e, H);
            break;
        case T_IQ3_S:
            moe_up_tile_attr<T_IQ3_S>();
            moe_up_tile_kernel<T_IQ3_S><<<blocks, 256, kMoeUpSmem, stream>>>(
                packed, xact, n_e, H);
            break;
        default:
            throw std::runtime_error("moe_up_tile: unsupported type");
    }
}

template <int TDN>
inline void moe_down_tile_attr() {
    static bool done = false;
    if (done) return;
    // 4 CTAs/SM: kernel uses 52-63 registers (<=64 for 1024 threads) and
    // ~12.3 KiB dynamic+static shared memory; set the carveout so 4 CTAs
    // co-reside (4 x 12.3 KiB = 49.2 KiB <= 100 KiB sm_86 shared/SM).
    cudaFuncSetAttribute(moe_down_tile_kernel<TDN>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, kMoeDnSmem);
    cudaFuncSetAttribute(moe_down_tile_kernel<TDN>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    done = true;
}

inline void moe_down_tile_launch(uint32_t type, const uint8_t* packed,
                                 const uint16_t* H, int n_e, int N, int nb,
                                 const MoeRoute* routes, int off, float* edown,
                                 cudaStream_t stream) {
    if (n_e <= 0) return;
    const int blocks = N / 16;
    switch (type) {
        case T_IQ2_XXS:
            moe_down_tile_attr<T_IQ2_XXS>();
            moe_down_tile_kernel<T_IQ2_XXS><<<blocks, 256, kMoeDnSmem, stream>>>(
                packed, H, n_e, routes, off, edown, nb);
            break;
        case T_IQ2_XS:
            moe_down_tile_attr<T_IQ2_XS>();
            moe_down_tile_kernel<T_IQ2_XS><<<blocks, 256, kMoeDnSmem, stream>>>(
                packed, H, n_e, routes, off, edown, nb);
            break;
        case T_IQ2_S:
            moe_down_tile_attr<T_IQ2_S>();
            moe_down_tile_kernel<T_IQ2_S><<<blocks, 256, kMoeDnSmem, stream>>>(
                packed, H, n_e, routes, off, edown, nb);
            break;
        case T_IQ3_XXS:
            moe_down_tile_attr<T_IQ3_XXS>();
            moe_down_tile_kernel<T_IQ3_XXS><<<blocks, 256, kMoeDnSmem, stream>>>(
                packed, H, n_e, routes, off, edown, nb);
            break;
        case T_IQ3_S:
            moe_down_tile_attr<T_IQ3_S>();
            moe_down_tile_kernel<T_IQ3_S><<<blocks, 256, kMoeDnSmem, stream>>>(
                packed, H, n_e, routes, off, edown, nb);
            break;
        default:
            throw std::runtime_error("moe_down_tile: unsupported type");
    }
}

}  // namespace m5pf_w1
