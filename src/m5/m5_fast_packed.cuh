// Exact packed-codebook IQ kernels for M5 (opt-in storage layout).
// IQ3_XXS/IQ3_S/IQ2_S/IQ2_XXS grid bytes use tiny alphabets:
//   IQ3_XXS {4,12,20,28,36,44,52,62} (8), IQ3_S {1,3,...,15} (8) ->
//   nibble code = level | (neg?8:0) (16 signed values, PRMT codebook).
//   IQ2_S/IQ2_XXS {8,25,43} (3) -> 3-bit code (sign<<2|level), 3 planes.
// Layouts (per 256-weight chunk):
//   IQ3_XXS/S : 8B header (d half + 4B scale nibbles) + 128B code = 136B
//   IQ2_S     : 16B header (d + 8 scale bytes) + 3x32B planes = 112B
//   IQ2_XXS   : 8B header (d + 4B scale nibbles) + 3x32B planes = 104B
// Decoded weights and scales are bit-identical to the original layout.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <stdexcept>

namespace m5 { namespace fast { namespace packed {

inline int64_t packed_row_bytes(uint32_t type, int64_t K) {
    if (K % 256) return 0;
    const int64_t nb = K >> 8;
    switch (type) {
        case T_IQ3_XXS: case T_IQ3_S: return nb * 136;
        case T_IQ2_S: return nb * 112;
        case T_IQ2_XXS: return nb * 104;
        default: return 0;
    }
}
inline bool packable(uint32_t type) { return type==T_IQ3_XXS||type==T_IQ3_S||type==T_IQ2_S||type==T_IQ2_XXS; }

// ---------------- device decode ----------------
__device__ __forceinline__ uint32_t lut3(uint32_t sel) {
    return __byte_perm(0x002B1908u, 0x00D5E7F8u, sel);
}
__device__ __forceinline__ uint32_t lut16_xxs(uint32_t sel16) {
    const uint32_t T0=0x1C140C04u, T1=0x3E342C24u, T2=0xE4ECF4FCu, T3=0xC2CCD4DCu;
    const uint32_t s7=sel16&0x7777u;
    const uint32_t lo=__byte_perm(T0,T1,s7), hi=__byte_perm(T2,T3,s7);
    const uint32_t m=__byte_perm(0u,0xFFFFFFFFu,((sel16>>3)&0x1111u)<<2);
    return (lo&~m)|(hi&m);
}
__device__ __forceinline__ uint32_t lut16_iq3s(uint32_t sel16) {
    const uint32_t T0=0x07050301u, T1=0x0F0D0B09u, T2=0xF9FBFDFFu, T3=0xF1F3F5F7u;
    const uint32_t s7=sel16&0x7777u;
    const uint32_t lo=__byte_perm(T0,T1,s7), hi=__byte_perm(T2,T3,s7);
    const uint32_t m=__byte_perm(0u,0xFFFFFFFFu,((sel16>>3)&0x1111u)<<2);
    return (lo&~m)|(hi&m);
}
__device__ __forceinline__ uint32_t unpack3(uint32_t u) {
    uint32_t sel=0;
#pragma unroll
    for (int j=0;j<8;++j) sel |= ((u>>(3*j))&7u) << (4*j);
    return sel;
}
template <int TYPE, bool CS = false>
__device__ __forceinline__ void pdecode(const uint8_t* __restrict__ p, int lane,
                                        float v[8], float& s0, float& s1) {
    s1 = 0.f;
    if constexpr (TYPE == T_IQ3_XXS || TYPE == T_IQ3_S) {
        const uint16_t d16 = CS ? __ldcs(reinterpret_cast<const uint16_t*>(p))
                                : *reinterpret_cast<const uint16_t*>(p);
        const float d = __half2float(__ushort_as_half(d16));
        const int ib = lane >> 2;
        const uint32_t scb = CS ? __ldcs(p + 2 + (ib >> 1)) : p[2 + (ib >> 1)];
        if constexpr (TYPE == T_IQ3_S) {
            const uint32_t sel = ((ib & 1) ? (scb >> 4) : (scb & 0xF));
            s0 = d * float(1 + 2 * sel);
        } else {
            const uint32_t sel = ((ib & 1) ? (scb >> 4) : (scb & 0xF));
            s0 = d * (0.5f + float(sel)) * 0.5f;
        }
        const uint32_t code = CS ? __ldcs(reinterpret_cast<const uint32_t*>(p + 8 + lane * 4))
                                 : *reinterpret_cast<const uint32_t*>(p + 8 + lane * 4);
        const uint32_t w0 = (TYPE == T_IQ3_S) ? lut16_iq3s(code & 0xFFFFu) : lut16_xxs(code & 0xFFFFu);
        const uint32_t w1 = (TYPE == T_IQ3_S) ? lut16_iq3s(code >> 16) : lut16_xxs(code >> 16);
        s8x4_to_f4(w0, v); s8x4_to_f4(w1, v + 4);
    } else if constexpr (TYPE == T_IQ2_S) {
        const uint16_t d16 = *reinterpret_cast<const uint16_t*>(p);
        const float d = __half2float(__ushort_as_half(d16));
        const int ib = lane >> 2, l = lane & 3;
        const uint8_t scb = p[2 + ib];
        s0 = d * (0.5f + float((l < 2) ? (scb & 0xF) : (scb >> 4))) * 0.25f;
        const uint32_t u = uint32_t(p[16 + lane]) | (uint32_t(p[48 + lane]) << 8) |
                           (uint32_t(p[80 + lane]) << 16);
        const uint32_t sel = unpack3(u);
        const uint32_t w0 = lut3(sel & 0xFFFFu), w1 = lut3(sel >> 16);
        s8x4_to_f4(w0, v); s8x4_to_f4(w1, v + 4);
    } else {  // IQ2_XXS
        const uint16_t d16 = *reinterpret_cast<const uint16_t*>(p);
        const float d = __half2float(__ushort_as_half(d16));
        const int ib = lane >> 2;
        const uint8_t scb = p[2 + (ib >> 1)];
        const uint32_t sel = ((ib & 1) ? (scb >> 4) : (scb & 0xF));
        s0 = d * (0.5f + float(sel)) * 0.25f;
        const uint32_t u = uint32_t(p[8 + lane]) | (uint32_t(p[40 + lane]) << 8) |
                           (uint32_t(p[72 + lane]) << 16);
        const uint32_t s32 = unpack3(u);
        const uint32_t w0 = lut3(s32 & 0xFFFFu), w1 = lut3(s32 >> 16);
        s8x4_to_f4(w0, v); s8x4_to_f4(w1, v + 4);
    }
}

// ---------------- packing kernel ----------------
__device__ __forceinline__ uint8_t pack_nib(int8_t b, int TYPE) {
    int neg = b < 0;
    int mag = neg ? -int(b) : int(b);
    int lv;
    if (TYPE == T_IQ3_S) lv = (mag - 1) >> 1;
    else if (TYPE == T_IQ3_XXS) lv = (mag >= 62) ? 7 : ((mag - 4) >> 3);
    else lv = (mag == 8) ? 0 : (mag == 25 ? 1 : 2);
    return uint8_t(lv | (neg ? (TYPE == T_IQ2_S || TYPE == T_IQ2_XXS ? 4 : 8) : 0));
}
template <int TYPE>
__global__ void __launch_bounds__(256) pack_kernel(const uint8_t* __restrict__ src,
        uint8_t* __restrict__ dst, int64_t N, uint64_t rb_src, uint64_t rb_dst) {
    constexpr int SRC_B = FastChunk<TYPE>::kBytes;
    constexpr int DST_B = (TYPE == T_IQ2_S) ? 112 : (TYPE == T_IQ2_XXS ? 104 : 136);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t chunk_id = (int64_t(blockIdx.x) * 8 + warp);
    const int64_t nb = (rb_src >> 0) ? 0 : 0;  // set below
    (void)nb;
    const int64_t nch = int64_t(rb_src) / SRC_B;
    const int64_t row = chunk_id / nch, c = chunk_id % nch;
    if (row >= N) return;
    const uint8_t* p = src + size_t(row) * rb_src + size_t(c) * SRC_B;
    uint8_t* q = dst + size_t(row) * rb_dst + size_t(c) * DST_B;
    uint32_t w0, w1; float s0, s1;
    decode_signed_chunk<TYPE>(p, lane, w0, w1, s0, s1);
    if constexpr (TYPE == T_IQ3_XXS || TYPE == T_IQ3_S) {
        if (lane == 0) { q[0]=p[0]; q[1]=p[1]; q[6]=0; q[7]=0; }
        if (lane < 4) {
            uint8_t b=0;
            if constexpr (TYPE == T_IQ3_S) {
                b = p[106 + lane];
            } else {
                uint32_t a0, a1;
                memcpy(&a0, p + 66 + 4 * (2 * lane), 4);
                memcpy(&a1, p + 66 + 4 * (2 * lane + 1), 4);
                b = uint8_t(((a0 >> 28) & 0xF) | (((a1 >> 28) & 0xF) << 4));
            }
            q[2 + lane] = b;
        }
        uint32_t code = 0;
        for (int j = 0; j < 4; ++j) {
            code |= uint32_t(pack_nib(int8_t((w0 >> (8*j)) & 0xFF), TYPE)) << (4*j);
            code |= uint32_t(pack_nib(int8_t((w1 >> (8*j)) & 0xFF), TYPE)) << (4*(j+4));
        }
        *reinterpret_cast<uint32_t*>(q + 8 + lane * 4) = code;
    } else {
        if (lane == 0) { q[0]=p[0]; q[1]=p[1]; }
        if constexpr (TYPE == T_IQ2_S) {
            if (lane < 8) q[2 + lane] = p[74 + lane];
            if (lane < 6) q[10 + lane] = 0;
            constexpr int OFF = 16;
            uint32_t u = 0;
            for (int j = 0; j < 4; ++j) {
                u |= uint32_t(pack_nib(int8_t((w0 >> (8*j)) & 0xFF), TYPE)) << (3*j);
                u |= uint32_t(pack_nib(int8_t((w1 >> (8*j)) & 0xFF), TYPE)) << (3*(j+4));
            }
            q[OFF + lane] = u & 0xFF; q[OFF + 32 + lane] = (u >> 8) & 0xFF;
            q[OFF + 64 + lane] = (u >> 16) & 0xFF;
        } else {  // IQ2_XXS
            if (lane < 4) {
                uint8_t b = 0;
                for (int k = 0; k < 2; ++k) {
                    int ib = 2 * lane + k;
                    const uint8_t* a8 = p + 2 + 8 * ib;
                    uint16_t x0, x1;
                    memcpy(&x0, a8 + 4, 2); memcpy(&x1, a8 + 6, 2);
                    uint32_t aux1 = uint32_t(x0) | (uint32_t(x1) << 16);
                    b |= uint8_t(((aux1 >> 28) & 0xF) << (4 * k));
                }
                q[2 + lane] = b;
            }
            if (lane == 0) { q[6]=0; q[7]=0; }
            constexpr int OFF = 8;
            uint32_t u = 0;
            for (int j = 0; j < 4; ++j) {
                u |= uint32_t(pack_nib(int8_t((w0 >> (8*j)) & 0xFF), TYPE)) << (3*j);
                u |= uint32_t(pack_nib(int8_t((w1 >> (8*j)) & 0xFF), TYPE)) << (3*(j+4));
            }
            q[OFF + lane] = u & 0xFF; q[OFF + 32 + lane] = (u >> 8) & 0xFF;
            q[OFF + 64 + lane] = (u >> 16) & 0xFF;
        }
    }
}
inline void pack_tensor_async(uint32_t type, const uint8_t* src, int64_t K, int64_t N,
                              uint64_t rb_src, uint8_t* dst, cudaStream_t stream = 0) {
    if (!packable(type)) throw std::runtime_error("m5::fast::packed: unsupported type");
    if (K % 256) throw std::runtime_error("m5::fast::packed: K%256 != 0");
    const int64_t nb = K >> 8;
    const int64_t total = N * nb;
    if (total <= 0) return;
    const uint64_t rb_dst = uint64_t(packed_row_bytes(type, K));
    const unsigned blocks = unsigned((total + 7) / 8);
    switch (type) {
        case T_IQ3_XXS: pack_kernel<T_IQ3_XXS><<<blocks,256,0,stream>>>(src,dst,N,rb_src,rb_dst); break;
        case T_IQ3_S:   pack_kernel<T_IQ3_S><<<blocks,256,0,stream>>>(src,dst,N,rb_src,rb_dst); break;
        case T_IQ2_S:   pack_kernel<T_IQ2_S><<<blocks,256,0,stream>>>(src,dst,N,rb_src,rb_dst); break;
        case T_IQ2_XXS: pack_kernel<T_IQ2_XXS><<<blocks,256,0,stream>>>(src,dst,N,rb_src,rb_dst); break;
    }
}

// ---------------- packed row loops / kernels ----------------
template <int TYPE> struct PChunk {
    static constexpr int kB = (TYPE==T_IQ2_S)?112:(TYPE==T_IQ2_XXS?104:136);
};
template <int TYPE, int TT, int R, bool PARITY>
__device__ __forceinline__ void prows_loop(const uint8_t** rp, const bool* valid,
        const float4** xp, int64_t nb, int lane, float (*a0)[R], float (*a1)[R]) {
    (void)lane;
    constexpr int kCB = PChunk<TYPE>::kB;
    constexpr bool KEEPW = (TT > R) && (R >= 2);
    if constexpr (!KEEPW) {
        auto chunk = [&](float (*dst)[R]) {
            float4 xa[TT], xb[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                xa[t] = xp[t][0];
                xb[t] = xp[t][1];
                xp[t] += 64;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                float v[8]; float s0, s1;
                pdecode<TYPE>(rp[r], lane, v, s0, s1);
                rp[r] += kCB;
#pragma unroll
                for (int t = 0; t < TT; ++t)
                    dst[t][r] += __fmul_rn(s0, ffma_dot8<TYPE>(v, xa[t], xb[t]));
            }
        };
        if constexpr (PARITY) {
            int64_t c = 0;
            for (; c + 1 < nb; c += 2) { chunk(a0); chunk(a1); }
            if (c < nb) chunk(a0);
        } else {
            for (int64_t c = 0; c < nb; ++c) chunk(a0);
        }
    } else {
        const float4* xbase = xp[0];
        const int xstride = int(nb) * 64;
        auto chunk = [&](int c, float (*dst)[R]) {
            float v[R][8]; float s0[R], s1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!valid[r]) continue;
                pdecode<TYPE>(rp[r], lane, v[r], s0[r], s1[r]);
                rp[r] += kCB;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4* xt = xbase + t * xstride + c * 64;
                const float4 xa = xt[0], xb = xt[1];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (!valid[r]) continue;
                    dst[t][r] += __fmul_rn(s0[r], ffma_dot8<TYPE>(v[r], xa, xb));
                }
            }
        };
        const int nc = int(nb);
        if constexpr (PARITY) {
            int c = 0;
            for (; c + 1 < nc; c += 2) { chunk(c, a0); chunk(c + 1, a1); }
            if (c < nc) chunk(c, a0);
        } else {
            for (int c = 0; c < nc; ++c) chunk(c, a0);
        }
    }
}
template <int TYPE, int TT, int R>
__device__ __forceinline__ void pgemv_body(const uint8_t* __restrict__ W,
        int64_t K, int64_t N, uint64_t rb, const float* __restrict__ x, float* __restrict__ y,
        bool act, float alpha, float beta, const float* add_vec, float* streams,
        const float* mix9, const float* write3, int stream_H) {
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    const int64_t row0=(int64_t(blockIdx.x)*8+warp)*R;
    if(row0>=N) return;
    const uint8_t* rp[R]; bool valid[R];
#pragma unroll
    for(int r=0;r<R;++r){valid[r]=(row0+r)<N;rp[r]=W+uint64_t(valid[r]?(row0+r):row0)*rb;}
    const float4* xp[TT];
#pragma unroll
    for(int t=0;t<TT;++t) xp[t]=reinterpret_cast<const float4*>(x+int64_t(t)*K+int64_t(lane)*8);
    float a0[TT][R], a1[TT][R];
#pragma unroll
    for(int t=0;t<TT;++t)
#pragma unroll
        for(int r=0;r<R;++r){a0[t][r]=0.f;a1[t][r]=0.f;}
    prows_loop<TYPE,TT,R,true>(rp,valid,xp,K>>8,lane,a0,a1);
#pragma unroll
    for(int t=0;t<TT;++t)
#pragma unroll
        for(int r=0;r<R;++r){
            if(!valid[r])continue;
            float a=a0[t][r]+a1[t][r];
#pragma unroll
            for(int o=16;o>0;o>>=1)a+=__shfl_xor_sync(0xffffffffu,a,o);
            if(lane==0) fast_epilogue<TT,R>(t,row0+r,N,a,act,alpha,beta,y,add_vec,streams,mix9,write3,stream_H);
        }
}
template <int TYPE, int TT, int R>
__global__ void __launch_bounds__(256) pgemv_kernel(const uint8_t* __restrict__ W,
        int64_t K, int64_t N, uint64_t rb, const float* __restrict__ x, float* __restrict__ y,
        bool act, float alpha, float beta, const float* add_vec, float* streams,
        const float* mix9, const float* write3, int stream_H) {
    pgemv_body<TYPE,TT,R>(W,K,N,rb,x,y,act,alpha,beta,add_vec,streams,mix9,write3,stream_H);
}
template <int TYPE, int TT>
inline void pdispatch_one(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
        const float* x, float* y, bool act, float alpha, float beta, const float* add_vec,
        float* streams, const float* mix9, const float* write3, int stream_H, int R,
        cudaStream_t stream = 0) {
    (void)type;
    // The IQ2 TT=3,R=1 packed-dense instantiation is register-pressured; use
    // the (spill-free, same-arithmetic) R=2 template instead for N<2048.
    constexpr bool kIQ2TT3 = ((TYPE == T_IQ2_S || TYPE == T_IQ2_XXS) && TT == 3);
    if constexpr (kIQ2TT3) {
        const int64_t blocks = (N + 15) / 16;
        if (blocks <= 0) return;
        dim3 grid;
        grid.x = unsigned(blocks);
        pgemv_kernel<TYPE,TT,2><<<grid,256,0,stream>>>(W,K,N,rb,x,y,act,alpha,beta,add_vec,streams,mix9,write3,stream_H);
    } else {
        // TT>4 templates always run R=1; ignore caller R for grid sizing.
        const int RE = (TT <= 4) ? R : 1;
        const int64_t blocks=(N+int64_t(8*RE)-1)/int64_t(8*RE);
        if(blocks<=0) return;
        dim3 grid;
        grid.x = unsigned(blocks);
        if constexpr (TT <= 4) {
            if(R==2) {
                pgemv_kernel<TYPE,TT,2><<<grid,256,0,stream>>>(W,K,N,rb,x,y,act,alpha,beta,add_vec,streams,mix9,write3,stream_H);
            } else {
                pgemv_kernel<TYPE,TT,1><<<grid,256,0,stream>>>(W,K,N,rb,x,y,act,alpha,beta,add_vec,streams,mix9,write3,stream_H);
            }
        } else {
            pgemv_kernel<TYPE,TT,1><<<grid,256,0,stream>>>(W,K,N,rb,x,y,act,alpha,beta,add_vec,streams,mix9,write3,stream_H);
        }
    }
}
template <int TT>
inline void pdispatch_type(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
        const float* x, float* y, bool act, float alpha, float beta, const float* add_vec,
        float* streams, const float* mix9, const float* write3, int stream_H, int R,
        cudaStream_t stream = 0) {
    switch(type){
        case T_IQ3_XXS: pdispatch_one<T_IQ3_XXS,TT>(type,W,K,N,rb,x,y,act,alpha,beta,add_vec,streams,mix9,write3,stream_H,R,stream); break;
        case T_IQ3_S:   pdispatch_one<T_IQ3_S,TT>(type,W,K,N,rb,x,y,act,alpha,beta,add_vec,streams,mix9,write3,stream_H,R,stream); break;
        case T_IQ2_S:   pdispatch_one<T_IQ2_S,TT>(type,W,K,N,rb,x,y,act,alpha,beta,add_vec,streams,mix9,write3,stream_H,R,stream); break;
        case T_IQ2_XXS: pdispatch_one<T_IQ2_XXS,TT>(type,W,K,N,rb,x,y,act,alpha,beta,add_vec,streams,mix9,write3,stream_H,R,stream); break;
        default: throw std::runtime_error("m5::fast::packed: unsupported type");
    }
}
inline int ppickR(uint32_t type, int64_t N, int TT) {
    (void)type;
    if (TT<=1) return 1;
    // TT>4 dispatches always instantiate the R=1 kernel (see pdispatch_one);
    // returning 2 here for M=5..7 would under-size the grid and corrupt rows.
    if (TT>4) return 1;
    return (N>=2048)?2:1;
}
inline void packed_gemv_raw(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
        const float* x, float* y, float alpha=1.f, float beta=0.f, bool act=false,
        cudaStream_t stream = 0) {
    pdispatch_type<1>(type,W,K,N,rb,x,y,act,alpha,beta,nullptr,nullptr,nullptr,nullptr,0,1,stream);
}
inline void packed_gemv_batch(uint32_t type, const uint8_t* W, int64_t K, int64_t N, uint64_t rb,
        const float* x, float* y, int M, bool act=false, const float* add_vec=nullptr,
        float* streams_b=nullptr, const float* mix9=nullptr, const float* write3=nullptr,
        int stream_H=0, cudaStream_t stream = 0) {
    if(M<=0) return;
    if(M>8) throw std::runtime_error("packed_gemv_batch: M>8");
    const int R=ppickR(type,N,M);
    if(M==1) pdispatch_type<1>(type,W,K,N,rb,x,y,act,1.f,0.f,add_vec,streams_b,mix9,write3,stream_H,R,stream);
    else if(M==2) pdispatch_type<2>(type,W,K,N,rb,x,y,act,1.f,0.f,add_vec,streams_b,mix9,write3,stream_H,R,stream);
    else if(M==3) pdispatch_type<3>(type,W,K,N,rb,x,y,act,1.f,0.f,add_vec,streams_b,mix9,write3,stream_H,R,stream);
    else if(M==4) pdispatch_type<4>(type,W,K,N,rb,x,y,act,1.f,0.f,add_vec,streams_b,mix9,write3,stream_H,R,stream);
    else pdispatch_type<8>(type,W,K,N,rb,x,y,act,1.f,0.f,add_vec,streams_b,mix9,write3,stream_H,R,stream);
}
// group (packed pieces only; non-packable pieces should use fast::gemv_group)
struct PGroupArg { struct Piece { const uint8_t* W; int64_t K,N; uint64_t rb; float* y; uint32_t type;
    const float* x; const float* add_vec; float* streams; const float* mix9; const float* write3; } m[kMaxGroupPieces];
    int32_t blocks[kMaxGroupPieces]; int32_t n; int32_t stream_H; bool act; };
template <int TT, int R>
__global__ void __launch_bounds__(256) pgroup_kernel(PGroupArg g) {
    int b=blockIdx.x, mi=0;
    while(mi<g.n && b>=g.blocks[mi]){b-=g.blocks[mi];++mi;}
    if(mi>=g.n) return;
    const auto& d=g.m[mi];
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    const int64_t row0=(int64_t(b)*8+warp)*R;
    if(row0>=d.N) return;
    const uint8_t* rp[R]; bool valid[R];
#pragma unroll
    for(int r=0;r<R;++r){valid[r]=(row0+r)<d.N;rp[r]=d.W+uint64_t(valid[r]?(row0+r):row0)*d.rb;}
    const float4* xp[TT];
#pragma unroll
    for(int t=0;t<TT;++t) xp[t]=reinterpret_cast<const float4*>(d.x+int64_t(t)*d.K+int64_t(lane)*8);
    float a0[TT][R],a1[TT][R];
#pragma unroll
    for(int t=0;t<TT;++t)
#pragma unroll
        for(int r=0;r<R;++r){a0[t][r]=0.f;a1[t][r]=0.f;}
    switch(d.type){
        case T_IQ3_XXS: prows_loop<T_IQ3_XXS,TT,R,false>(rp,valid,xp,d.K>>8,lane,a0,a1); break;
        case T_IQ3_S:   prows_loop<T_IQ3_S,TT,R,false>(rp,valid,xp,d.K>>8,lane,a0,a1); break;
        case T_IQ2_S:   prows_loop<T_IQ2_S,TT,R,false>(rp,valid,xp,d.K>>8,lane,a0,a1); break;
        case T_IQ2_XXS: prows_loop<T_IQ2_XXS,TT,R,false>(rp,valid,xp,d.K>>8,lane,a0,a1); break;
        default: return;
    }
#pragma unroll
    for(int t=0;t<TT;++t)
#pragma unroll
        for(int r=0;r<R;++r){
            if(!valid[r])continue;
            float a=a0[t][r]+a1[t][r];
#pragma unroll
            for(int o=16;o>0;o>>=1)a+=__shfl_xor_sync(0xffffffffu,a,o);
            if(lane==0) fast_epilogue<TT,R>(t,row0+r,d.N,a,g.act,1.f,0.f,d.y,d.add_vec,d.streams,d.mix9,d.write3,g.stream_H);
        }
}
template <int TT, int R>
inline void pdispatch_group(const GemvPiece* p, int n, int stream_H, bool act, cudaStream_t stream = 0) {
    PGroupArg g{}; g.n=n; g.stream_H=stream_H; g.act=act; int total=0;
    for(int i=0;i<n;++i){
        auto& a=g.m[i]; a.W=p[i].W;a.K=p[i].K;a.N=p[i].N;a.rb=p[i].rb;a.y=p[i].y;a.type=p[i].type;a.x=p[i].x;
        a.add_vec=p[i].add_vec;a.streams=p[i].streams;a.mix9=p[i].mix9;a.write3=p[i].write3;
        g.blocks[i]=int32_t((a.N+int64_t(8*R)-1)/int64_t(8*R)); total+=g.blocks[i];
    }
    if(total>0) pgroup_kernel<TT,R><<<total,256,0,stream>>>(g);
}
// split packed/unpacked pieces (types with packed_row_bytes>0 treated as packed)
inline void packed_gemv_group(const GemvPiece* pieces, int n, cudaStream_t stream = 0) {
    if(n<=0) return;
    GemvPiece pk[kMaxGroupPieces], unp[kMaxGroupPieces]; int np=0, nu=0;
    for(int i=0;i<n;++i){ if(packable(pieces[i].type)) pk[np++]=pieces[i]; else unp[nu++]=pieces[i]; }
    if(np>0) pdispatch_group<1,1>(pk,np,kFastHidden,false,stream);
    if(nu>0) dispatch_group<1,1>(unp,nu,kFastHidden,false,stream);
}
inline void packed_gemv_batch_group(const GemvBatchPiece* pieces, int n, int M, cudaStream_t stream = 0) {
    if(n<=0||M<=0) return;
    GemvBatchPiece pk[kMaxGroupPieces], unp[kMaxGroupPieces]; int np=0,nu=0;
    for(int i=0;i<n;++i){ if(packable(pieces[i].type)) pk[np++]=pieces[i]; else unp[nu++]=pieces[i]; }
    GemvPiece gp[kMaxGroupPieces];
    for(int i=0;i<np;++i){gp[i]={pk[i].W,pk[i].K,pk[i].N,pk[i].rb,pk[i].y,pk[i].type,pk[i].x,nullptr,nullptr,nullptr,nullptr};}
    if(np>0){
        if(M==1) pdispatch_group<1,1>(gp,np,0,false,stream);
        else if(M==2) pdispatch_group<2,2>(gp,np,0,false,stream);
        else if(M==3) pdispatch_group<3,2>(gp,np,0,false,stream);
        else if(M==4) pdispatch_group<4,2>(gp,np,0,false,stream);
        else pdispatch_group<8,1>(gp,np,0,false,stream);
    }
    if(nu>0){
        if(M==1) dispatch_batch_group<1,1>(unp,nu,stream);
        else if(M==2) dispatch_batch_group<2,2>(unp,nu,stream);
        else if(M==3) dispatch_batch_group<3,2>(unp,nu,stream);
        else if(M==4) dispatch_batch_group<4,2>(unp,nu,stream);
        else dispatch_batch_group<8,1>(unp,nu,stream);
    }
}

// ---------------- packed MoE hit path ----------------
template <int TYPE, bool UP, int R, int MAXMEM>
__global__ void __launch_bounds__(256) pmoe_kernel(MoeArg m, const float* __restrict__ x, float* __restrict__ y) {
    const int g=blockIdx.y; if(g>=m.ngroups) return;
    constexpr int kCB=PChunk<TYPE>::kB;
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    const int64_t row0=(int64_t(blockIdx.x)*8+warp)*R;
    if(row0>=m.N) return;
    const int off=m.off[g], cnt=m.cnt[g];
    const uint8_t* W=m.ptr[g];
    const uint8_t* rp[R]; bool valid[R];
#pragma unroll
    for(int r=0;r<R;++r){valid[r]=(row0+r)<m.N;rp[r]=W+uint64_t(valid[r]?(row0+r):row0)*m.rb;}
    const float4* xp[MAXMEM]; int16_t adst[MAXMEM]; float aw[MAXMEM]; int64_t xrow[MAXMEM];
#pragma unroll
    for(int i=0;i<MAXMEM;++i){
        if(i<cnt){const int mem=off+i; xrow[i]=UP?int64_t(m.tok[mem]):int64_t(m.dst[mem]); adst[i]=m.dst[mem]; aw[i]=m.wmem[mem];}
        else {xrow[i]=xrow[0];adst[i]=0;aw[i]=0.f;}
        xp[i]=reinterpret_cast<const float4*>(x+xrow[i]*m.K+int64_t(lane)*8);
    }
    float acc[MAXMEM][R];
#pragma unroll
    for(int i=0;i<MAXMEM;++i)
#pragma unroll
        for(int r=0;r<R;++r)acc[i][r]=0.f;
    const int64_t nb=m.K>>8;
    for(int64_t c=0;c<nb;++c){
        float4 xa[MAXMEM],xb[MAXMEM];
#pragma unroll
        for(int i=0;i<MAXMEM;++i) if(i<cnt){xa[i]=xp[i][0];xb[i]=xp[i][1];xp[i]+=64;}
#pragma unroll
        for(int r=0;r<R;++r){
            if(!valid[r])continue;
            float v[8]; float s0,s1;
            pdecode<TYPE,true>(rp[r],lane,v,s0,s1); rp[r]+=kCB;
#pragma unroll
            for(int i=0;i<MAXMEM;++i) if(i<cnt) acc[i][r]+=__fmul_rn(s0,ffma_dot8<TYPE>(v,xa[i],xb[i]));
        }
    }
#pragma unroll
    for(int i=0;i<MAXMEM;++i) if(i<cnt)
#pragma unroll
        for(int r=0;r<R;++r){
            if(!valid[r])continue;
            float a=acc[i][r];
#pragma unroll
            for(int o=16;o>0;o>>=1)a+=__shfl_xor_sync(0xffffffffu,a,o);
            if(lane==0){
                if constexpr(UP) y[int64_t(adst[i])*m.N+row0+r]=cu::clamp_relu2_scalar(a);
                else y[int64_t(adst[i])*m.N+row0+r]=aw[i]*a;
            }
        }
}
template <bool UP, int R, int MAXMEM>
inline void pmoe_dispatch(uint32_t type, const MoeArg& m, const float* x, float* y, cudaStream_t stream = 0) {
    switch(type){
        case T_IQ3_XXS: pmoe_kernel<T_IQ3_XXS,UP,R,MAXMEM><<<dim3(int((m.N+8*R-1)/(8*R)),m.ngroups),256,0,stream>>>(m,x,y); break;
        case T_IQ3_S:   pmoe_kernel<T_IQ3_S,UP,R,MAXMEM><<<dim3(int((m.N+8*R-1)/(8*R)),m.ngroups),256,0,stream>>>(m,x,y); break;
        case T_IQ2_S:   pmoe_kernel<T_IQ2_S,UP,R,MAXMEM><<<dim3(int((m.N+8*R-1)/(8*R)),m.ngroups),256,0,stream>>>(m,x,y); break;
        case T_IQ2_XXS: pmoe_kernel<T_IQ2_XXS,UP,R,MAXMEM><<<dim3(int((m.N+8*R-1)/(8*R)),m.ngroups),256,0,stream>>>(m,x,y); break;
        default: throw std::runtime_error("packed moe unsupported type");
    }
}
inline void packed_moe_hits(uint32_t up_type, uint32_t down_type, uint64_t up_rb,
        uint64_t down_rb, int64_t K_up, int64_t K_down,
        const uint8_t* const* up_ptrs, const uint8_t* const* down_ptrs,
        const int16_t* tok, const float* w, int A, int M, const float* x,
        float* eup, float* edown, int R_up = 2, int R_down = 2, cudaStream_t stream = 0) {
    if(A<=0) return;
    if(!packable(up_type) || !packable(down_type)) {
        moe_hits(up_type,down_type,up_rb,down_rb,K_up,K_down,up_ptrs,down_ptrs,tok,w,A,M,x,eup,edown,R_up,R_down,stream);
        return;
    }
    const int ru = (R_up==1)?1:(R_up>=4?4:2), rd=(R_down==1)?1:(R_down>=4?4:2);
    MoeArg mu{}; mu.K=K_up; mu.N=4096; mu.rb=up_rb;
    int gid[kFastMaxAssign], cnt[kFastMaxGroups];
    for(int a=0;a<A;++a){
        int g=-1; for(int q=0;q<mu.ngroups;++q) if(mu.ptr[q]==up_ptrs[a] && cnt[q]<4){g=q;break;}
        if(g<0){g=mu.ngroups++;mu.ptr[g]=up_ptrs[a];cnt[g]=0;}
        gid[a]=g; ++cnt[g];
    }
    int cur[kFastMaxGroups], members=0;
    for(int g=0;g<mu.ngroups;++g){mu.off[g]=members;cur[g]=members;mu.cnt[g]=cnt[g];members+=cnt[g];}
    for(int a=0;a<A;++a){int m=cur[gid[a]]++;mu.tok[m]=tok[a];mu.dst[m]=int16_t(a);mu.wmem[m]=w[a];}
    auto split=[&](const MoeArg& src,int lo,int hi,MoeArg& dst){
        dst=MoeArg{}; dst.K=src.K; dst.N=src.N; dst.rb=src.rb; dst.ngroups=0; int mem=0;
        for(int g=0;g<src.ngroups;++g){int c=src.cnt[g]; if(c<lo||c>hi)continue; int d=dst.ngroups++;
            dst.ptr[d]=src.ptr[g]; dst.off[d]=mem; dst.cnt[d]=c;
            for(int i=0;i<c;++i){dst.tok[mem]=src.tok[src.off[g]+i];dst.dst[mem]=src.dst[src.off[g]+i];dst.wmem[mem]=src.wmem[src.off[g]+i];++mem;}}
    };
    MoeArg u1,u2,u4, uall; split(mu,1,1,u1); split(mu,2,2,u2); split(mu,3,4,u4);
    (void)uall;
    auto run_up=[&](MoeArg& a){ if(a.ngroups<=0)return; switch(ru){case 1:pmoe_dispatch<true,1,1>(up_type,a,x,eup,stream);break;case 2:pmoe_dispatch<true,2,1>(up_type,a,x,eup,stream);break;default:pmoe_dispatch<true,4,1>(up_type,a,x,eup,stream);} };
    auto run_up_c=[&](MoeArg& a,int c,int rr){ if(a.ngroups<=0)return; if(c==1){if(rr==1)pmoe_dispatch<true,1,1>(up_type,a,x,eup,stream);else if(rr==2)pmoe_dispatch<true,2,1>(up_type,a,x,eup,stream);else pmoe_dispatch<true,4,1>(up_type,a,x,eup,stream);} else if(c==2){if(rr==1)pmoe_dispatch<true,1,2>(up_type,a,x,eup,stream);else pmoe_dispatch<true,2,2>(up_type,a,x,eup,stream);} else {if(rr==1)pmoe_dispatch<true,1,4>(up_type,a,x,eup,stream);else pmoe_dispatch<true,2,4>(up_type,a,x,eup,stream);} };
    (void)run_up;
    run_up_c(u1,1,ru); run_up_c(u2,2,ru); run_up_c(u4,4,ru);
    MoeArg md{}; md.ngroups=mu.ngroups; md.rb=down_rb; md.K=K_down; md.N=768;
    for(int g=0;g<mu.ngroups;++g){md.ptr[g]=down_ptrs[mu.dst[mu.off[g]]];md.off[g]=mu.off[g];md.cnt[g]=mu.cnt[g];}
    for(int i=0;i<A;++i){md.tok[i]=mu.tok[i];md.dst[i]=mu.dst[i];md.wmem[i]=mu.wmem[i];}
    MoeArg d1,d2,d4; split(md,1,1,d1); split(md,2,2,d2); split(md,3,4,d4);
    auto run_dn_c=[&](MoeArg& a,int c,int rr){ if(a.ngroups<=0)return; if(c==1){if(rr==1)pmoe_dispatch<false,1,1>(down_type,a,eup,edown,stream);else if(rr==2)pmoe_dispatch<false,2,1>(down_type,a,eup,edown,stream);else pmoe_dispatch<false,4,1>(down_type,a,eup,edown,stream);} else if(c==2){if(rr==1)pmoe_dispatch<false,1,2>(down_type,a,eup,edown,stream);else pmoe_dispatch<false,2,2>(down_type,a,eup,edown,stream);} else {if(rr==1)pmoe_dispatch<false,1,4>(down_type,a,eup,edown,stream);else pmoe_dispatch<false,2,4>(down_type,a,eup,edown,stream);} };
    run_dn_c(d1,1,rd); run_dn_c(d2,2,rd); run_dn_c(d4,4,rd);
}

} } }  // namespace m5::fast::packed
