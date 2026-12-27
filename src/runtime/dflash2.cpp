#include "runtime/dflash2.h"

#include "common/cpu_dispatch.h"
#include "common/half.h"
#include "format/safetensors.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace q4 {
namespace {

using Clock = std::chrono::steady_clock;

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void parallel_for(int n, int nthreads, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    nthreads = std::max(1, std::min(nthreads, n));
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    th.reserve(size_t(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        th.emplace_back([&] {
            for (;;) {
                int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) return;
                fn(i);
            }
        });
    }
    for (auto& x : th) x.join();
}

// Quantizes BF16 [O][I] rows to Q8_0 in the packed sm_86 mma.sync.m16n8k32.s8
// layout (identical int8 values + f16 block scales as the previous row-major
// path; 0 extra bytes):
//   w: [O/16][nb][32 lanes] uint4, lane l = 4*g + t:
//     a0 = W[g][32b+4t..+3], a1 = W[g+8][32b+4t..+3],
//     a2 = W[g][32b+16+4t..+3], a3 = W[g+8][32b+16+4t..+3]
//   scale: [O/16][nb][8] uint32 (half2) = {scale(g), scale(g+8)}
void quantize_bf16_rows_packed(const uint16_t* src, int O, int I, int8_t* dst_w,
                               uint16_t* dst_scale) {
    const int nb = I >> 5;
    const int nthreads = auto_worker_threads(8);
    parallel_for(O, nthreads, [&](int o) {
        const uint16_t* srow = src + size_t(o) * size_t(I);
        const int tile = o >> 4;
        const int rin = o & 15;
        const int g = rin & 7;
        const int half = rin >> 3;
        uint32_t* wp32 = reinterpret_cast<uint32_t*>(dst_w);
        for (int b = 0; b < nb; ++b) {
            float vals[32];
            float bmax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k] = bf16_to_f32(srow[b * 32 + k]);
                bmax = std::max(bmax, std::fabs(vals[k]));
            }
            const uint16_t scb = float_to_half_bits(bmax / 127.0f);
            const float sc = half_to_float(scb);
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            uint32_t words[8];
            for (int w = 0; w < 8; ++w) {
                uint32_t v = 0;
                for (int j = 0; j < 4; ++j) {
                    long qi = std::lrintf(vals[w * 4 + j] * inv);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    v |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
                }
                words[w] = v;
            }
            const size_t key = size_t(tile) * size_t(nb) + size_t(b);
            for (int t = 0; t < 4; ++t) {
                const int lane = g * 4 + t;
                uint32_t* u4 = wp32 + (key * 32 + size_t(lane)) * 4;
                u4[half] = words[t];
                u4[2 + half] = words[t + 4];
            }
            dst_scale[(key * 8 + size_t(g)) * 2 + size_t(half)] = scb;
        }
    });
}

// P5B-3A: quantizes BF16 [O][I] rows to packed Q4_0 (symmetric 4-bit, scale =
// block max / 7 stored as f16, same [O/16][nb][8] scale layout as Q8_0).
// Weight tile layout: [O/16][nb][32 lanes] uint2 where lane l=4g+t holds
// p0 = pack(a0 low nibbles, a1 high nibbles), p1 = pack(a2 low, a3 high) with
// a0 = W[g][32b+4t..+3], a1 = W[g+8][32b+4t..+3], a2 = W[g][32b+16+4t..+3],
// a3 = W[g+8][32b+16+4t..+3] (same fragment mapping as the Q8_0 packed path).
// Each job quantizes one 16-row x 32-k block (all 16 rows together) so the two
// rows sharing each packed lane word are written race-free.
void quantize_bf16_rows_packed_q4(const uint16_t* src, int O, int I, uint8_t* dst_w,
                                  uint16_t* dst_scale) {
    const int nb = I >> 5;
    const int total = (O >> 4) * nb;
    const int nthreads = auto_worker_threads(8);
    parallel_for(total, nthreads, [&](int job) {
        const int tile = job / nb;
        const int b = job % nb;
        const size_t key = size_t(tile) * size_t(nb) + size_t(b);
        uint32_t* wp32 = reinterpret_cast<uint32_t*>(dst_w);
        uint8_t nib[16][32];
        for (int r = 0; r < 16; ++r) {
            const int o = tile * 16 + r;
            const uint16_t* s = src + size_t(o) * size_t(I) + size_t(b) * 32;
            float vals[32];
            float bmax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                vals[k] = bf16_to_f32(s[k]);
                bmax = std::max(bmax, std::fabs(vals[k]));
            }
            const uint16_t scb = float_to_half_bits(bmax / 7.0f);
            const float sc = half_to_float(scb);
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            for (int k = 0; k < 32; ++k) {
                long qi = std::lrintf(vals[k] * inv);
                if (qi > 7) qi = 7;
                if (qi < -7) qi = -7;
                nib[r][k] = uint8_t(uint32_t(qi) & 0xFu);
            }
            const int g = r & 7;
            const int half = r >> 3;
            dst_scale[(key * 8 + size_t(g)) * 2 + size_t(half)] = scb;
        }
        for (int g = 0; g < 8; ++g) {
            for (int t = 0; t < 4; ++t) {
                const int lane = g * 4 + t;
                uint32_t* u2 = wp32 + (key * 32 + size_t(lane)) * 2;
                const int k0 = t * 4;
                const int k1 = 16 + t * 4;
                uint32_t p0 = 0, p1 = 0;
                for (int j = 0; j < 4; ++j) {
                    p0 |= (uint32_t(nib[g][k0 + j]) |
                           (uint32_t(nib[g + 8][k0 + j]) << 4)) << (8 * j);
                    p1 |= (uint32_t(nib[g][k1 + j]) |
                           (uint32_t(nib[g + 8][k1 + j]) << 4)) << (8 * j);
                }
                u2[0] = p0;
                u2[1] = p1;
            }
        }
    });
}

const TensorView* get_tensor(const SafetensorsCollection& ck, const std::string& name,
                             const char* dtype, std::initializer_list<int64_t> shape,
                             std::string& err) {
    const TensorView* tv = ck.find(name);
    if (!tv) {
        err = "missing DFlash2 tensor: " + name;
        return nullptr;
    }
    if (tv->dtype != dtype) {
        err = name + ": expected dtype " + dtype + ", got " + tv->dtype;
        return nullptr;
    }
    if (tv->shape.size() != shape.size()) {
        err = name + ": shape rank mismatch";
        return nullptr;
    }
    int i = 0;
    for (int64_t d : shape) {
        if (tv->shape[size_t(i)] != d) {
            err = name + ": shape mismatch at dim " + std::to_string(i);
            return nullptr;
        }
        ++i;
    }
    return tv;
}

inline uint64_t q8_bytes(int O, int I) {
    return uint64_t(O) * uint64_t(I) + uint64_t(O) * uint64_t(I / 32) * 2ull;
}

inline uint64_t q4_bytes(int O, int I) {
    return uint64_t(O) * uint64_t(I) / 2ull + uint64_t(O) * uint64_t(I / 32) * 2ull;
}

struct Arena {
    uint8_t* base = nullptr;
    size_t cap = 0, pos = 0;
    uint8_t* alloc(size_t bytes, size_t align = 256) {
        size_t p = (pos + align - 1) & ~(align - 1);
        if (p + bytes > cap) return nullptr;
        pos = p + bytes;
        return base + p;
    }
};

bool alloc_f32_param(float** dst, const SafetensorsCollection& ck, const std::string& name,
                     int count, std::string& err, bool shape3d = false) {
    const TensorView* tv = shape3d
                               ? get_tensor(ck, name, "BF16", {2, 2, int64_t(count / 4)}, err)
                               : get_tensor(ck, name, "BF16", {int64_t(count)}, err);
    if (!tv) return false;
    std::vector<float> h(static_cast<size_t>(count));
    const uint16_t* src = reinterpret_cast<const uint16_t*>(tv->data);
    for (int i = 0; i < count; ++i) h[size_t(i)] = bf16_to_f32(src[i]);
    if (cudaMalloc(reinterpret_cast<void**>(dst), size_t(count) * sizeof(float)) != cudaSuccess) {
        err = "dflash2 cudaMalloc failed for " + name;
        return false;
    }
    if (cudaMemcpy(*dst, h.data(), size_t(count) * sizeof(float), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        err = "dflash2 cudaMemcpy failed for " + name;
        return false;
    }
    return true;
}

// P5B-3B selective Q8_0 policy bits for the DFlash2 draft matrices (fc is
// always Q8_0). Per-matrix bit lets a small VRAM budget target the most
// acceptance-sensitive matrices instead of quantizing the whole draft to Q4_0.
enum : uint32_t {
    kDfQ8Hidden = 1u << 0,
    kDfQ8Q = 1u << 1,
    kDfQ8K = 1u << 2,
    kDfQ8V = 1u << 3,
    kDfQ8O = 1u << 4,
    kDfQ8AConv = 1u << 5,
    kDfQ8MConv = 1u << 6,
    kDfQ8Gate = 1u << 7,
    kDfQ8Up = 1u << 8,
    kDfQ8Down = 1u << 9,
    kDfQ8All = (1u << 10) - 1u,
};
// Production default (P5B-3B, re-confirmed P5B-5 A/B on the zero-snapshot
// rollback engine): Q8_0 for the acceptance-critical hidden_proj + per-layer
// q/k/v + attn/mlp conv projections (+17.75 MiB over all-Q4_0), Q4_0 for
// o/gate/up/down. All-Q8_0 (legacy Q4_DFLASH2_Q8=1) and +o_proj variants
// were slower across essay/code/edit and all-Q8_0 dropped auto hot_cap 222 ->
// 220, so the selective mask is locked.
constexpr uint32_t kDfQ8DefaultMask =
    kDfQ8Hidden | kDfQ8Q | kDfQ8K | kDfQ8V | kDfQ8AConv | kDfQ8MConv;

}  // namespace

bool dflash2_env_use_q8() {
    if (const char* e = std::getenv("Q4_DFLASH2_Q8")) return e[0] == '1';
    return false;
}

uint32_t dflash2_q8_mask() {
    // Legacy all-Q8_0 A/B override; production default is the selective mask.
    if (dflash2_env_use_q8()) return kDfQ8All;
    return kDfQ8DefaultMask;
}

uint64_t dflash2_weight_bytes_estimate(bool all_q8) {
    struct M {
        int O, I;
        bool fc;
        uint32_t bit;
    };
    const uint32_t mask = all_q8 ? kDfQ8All : dflash2_q8_mask();
    std::vector<M> list;
    list.push_back({dflash2::kHidden, dflash2::kFcIn, true, 0});
    list.push_back({dflash2::kRank, dflash2::kHidden, false, kDfQ8Hidden});
    for (int l = 0; l < dflash2::kLayers; ++l) {
        list.push_back({dflash2::kHidden, dflash2::kHidden, false, kDfQ8Q});
        list.push_back({dflash2::kKvHeads * dflash2::kHeadDim, dflash2::kHidden, false, kDfQ8K});
        list.push_back({dflash2::kKvHeads * dflash2::kHeadDim, dflash2::kHidden, false, kDfQ8V});
        list.push_back({dflash2::kHidden, dflash2::kHidden, false, kDfQ8O});
        list.push_back({dflash2::kInter, dflash2::kHidden, false, kDfQ8Gate});
        list.push_back({dflash2::kInter, dflash2::kHidden, false, kDfQ8Up});
        list.push_back({dflash2::kHidden, dflash2::kInter, false, kDfQ8Down});
        list.push_back({dflash2::kConvProjDim, dflash2::kHidden, false, kDfQ8AConv});
        list.push_back({dflash2::kConvProjDim, dflash2::kHidden, false, kDfQ8MConv});
    }
    uint64_t total = 0;
    for (const auto& w : list) {
        total = (total + 31ull) & ~31ull;
        const bool q8 = w.fc || (mask & w.bit) != 0;
        total += q8 ? q8_bytes(w.O, w.I) : q4_bytes(w.O, w.I);
    }
    return (total + 255ull) & ~255ull;
}

bool dflash2_load(const std::string& dir, DFlash2Gpu& d, cudaStream_t stream, std::string& err) {
    const auto t0 = Clock::now();
    dflash2_free(d);
    try {
        SafetensorsCollection ck;
        if (!ck.open_dir(dir, err)) return false;

        // -------- weight descriptor layout (Q8_0 / Q4_0) --------
        struct WDesc {
            Q8MatrixGpu* m;
            std::string name;
            int O, I;
            bool fc = false;
            uint32_t bit = 0;
        };
        std::vector<WDesc> desc;
        auto add = [&](Q8MatrixGpu* m, const std::string& name, int O, int I,
                       uint32_t bit = 0, bool fc = false) {
            desc.push_back({m, name, O, I, fc, bit});
        };
        add(&d.fc, "fc.weight", dflash2::kHidden, dflash2::kFcIn, 0, true);
        add(&d.hidden_proj, "candidate_selector.hidden_projection.weight", dflash2::kRank,
            dflash2::kHidden, kDfQ8Hidden);
        for (int l = 0; l < dflash2::kLayers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            DFlash2LayerGpu& L = d.layers[l];
            add(&L.q_proj, p + "self_attn.q_proj.weight", dflash2::kHidden, dflash2::kHidden,
                kDfQ8Q);
            add(&L.k_proj, p + "self_attn.k_proj.weight",
                dflash2::kKvHeads * dflash2::kHeadDim, dflash2::kHidden, kDfQ8K);
            add(&L.v_proj, p + "self_attn.v_proj.weight",
                dflash2::kKvHeads * dflash2::kHeadDim, dflash2::kHidden, kDfQ8V);
            add(&L.o_proj, p + "self_attn.o_proj.weight", dflash2::kHidden, dflash2::kHidden,
                kDfQ8O);
            add(&L.gate_proj, p + "mlp.gate_proj.weight", dflash2::kInter, dflash2::kHidden,
                kDfQ8Gate);
            add(&L.up_proj, p + "mlp.up_proj.weight", dflash2::kInter, dflash2::kHidden,
                kDfQ8Up);
            add(&L.down_proj, p + "mlp.down_proj.weight", dflash2::kHidden, dflash2::kInter,
                kDfQ8Down);
            add(&L.attn_conv_proj, p + "attention_conv.kernel_projection.weight",
                dflash2::kConvProjDim, dflash2::kHidden, kDfQ8AConv);
            add(&L.mlp_conv_proj, p + "mlp_conv.kernel_projection.weight",
                dflash2::kConvProjDim, dflash2::kHidden, kDfQ8MConv);
        }
        // P5B-3B: fc is always Q8_0; the remaining matrices follow the locked
        // dflash2_q8_mask() selective Q8_0 set (hidden,q,k,v,aconv,mconv)
        // within the auto hot_cap=213 VRAM headroom; Q4_DFLASH2_Q8=1 keeps
        // the legacy full-Q8_0 path for A/B only.
        const uint32_t q8_mask = dflash2_q8_mask();
        uint64_t total_w = 0;
        for (const auto& w : desc) {
            total_w = (total_w + 31ull) & ~31ull;
            const bool q8 = w.fc || (q8_mask & w.bit) != 0;
            total_w += q8 ? q8_bytes(w.O, w.I) : q4_bytes(w.O, w.I);
        }
        total_w = (total_w + 255ull) & ~255ull;
        std::unique_ptr<uint8_t[]> h_w(new uint8_t[size_t(total_w)]);
        size_t pos = 0;
        std::vector<const TensorView*> tvs;
        tvs.reserve(desc.size());
        std::vector<bool> q8_flags(desc.size());
        for (size_t i = 0; i < desc.size(); ++i) {
            auto& w = desc[i];
            const TensorView* tv = get_tensor(ck, w.name, "BF16", {int64_t(w.O), int64_t(w.I)}, err);
            if (!tv) return false;
            tvs.push_back(tv);
            pos = (pos + 31) & ~size_t(31);
            w.m->O = w.O;
            w.m->I = w.I;
            w.m->w = reinterpret_cast<int8_t*>(h_w.get() + pos);
            const bool q8 = w.fc || (q8_mask & w.bit) != 0;
            q8_flags[i] = q8;
            pos += q8 ? (size_t(w.O) * size_t(w.I)) : (size_t(w.O) * size_t(w.I) / 2);
            w.m->scale = reinterpret_cast<uint16_t*>(h_w.get() + pos);
            pos += size_t(w.O) * size_t(w.I / 32) * 2;
            w.m->wres = nullptr;
            w.m->rscale = nullptr;
            w.m->packed = true;
            w.m->quant = q8 ? Q8 : Q4;
            w.m->hi = nullptr;
        }
        // Quantize all matrices (parallelized per row/tile block across 8 threads).
        for (size_t i = 0; i < desc.size(); ++i) {
            const auto& w = desc[i];
            if (q8_flags[i])
                quantize_bf16_rows_packed(reinterpret_cast<const uint16_t*>(tvs[i]->data), w.O,
                                          w.I, w.m->w, w.m->scale);
            else
                quantize_bf16_rows_packed_q4(reinterpret_cast<const uint16_t*>(tvs[i]->data),
                                             w.O, w.I,
                                             reinterpret_cast<uint8_t*>(w.m->w), w.m->scale);
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d.weight_arena), size_t(total_w)) != cudaSuccess) {
            err = "dflash2: cudaMalloc weight arena failed";
            return false;
        }
        d.weight_bytes = total_w;
        if (cudaMemcpy(d.weight_arena, h_w.get(), size_t(total_w), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            err = "dflash2: weight arena upload failed";
            return false;
        }
        // Relocate GPU pointers using offset from the host arena.
        for (auto& w : desc) {
            const uint8_t* hw = reinterpret_cast<const uint8_t*>(w.m->w);
            const uint8_t* hs = reinterpret_cast<const uint8_t*>(w.m->scale);
            w.m->w = reinterpret_cast<int8_t*>(d.weight_arena + size_t(hw - h_w.get()));
            w.m->scale = reinterpret_cast<uint16_t*>(d.weight_arena + size_t(hs - h_w.get()));
        }

        // -------- small f32 parameters --------
        if (!alloc_f32_param(&d.hidden_norm, ck, "hidden_norm.weight", dflash2::kHidden, err))
            return false;
        if (!alloc_f32_param(&d.final_norm, ck, "norm.weight", dflash2::kHidden, err)) return false;
        for (int l = 0; l < dflash2::kLayers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            DFlash2LayerGpu& L = d.layers[l];
            if (!alloc_f32_param(&L.input_layernorm, ck, p + "input_layernorm.weight",
                                 dflash2::kHidden, err)) return false;
            if (!alloc_f32_param(&L.post_attention_layernorm, ck,
                                 p + "post_attention_layernorm.weight", dflash2::kHidden, err))
                return false;
            if (!alloc_f32_param(&L.q_norm, ck, p + "self_attn.q_norm.weight", dflash2::kHeadDim,
                                 err)) return false;
            if (!alloc_f32_param(&L.k_norm, ck, p + "self_attn.k_norm.weight", dflash2::kHeadDim,
                                 err)) return false;
            if (!alloc_f32_param(&L.attn_base, ck, p + "attention_conv.base_kernel",
                                 2 * 2 * dflash2::kHidden, err, true)) return false;
            if (!alloc_f32_param(&L.mlp_base, ck, p + "mlp_conv.base_kernel",
                                 2 * 2 * dflash2::kHidden, err, true)) return false;
        }

        // -------- BF16 selector codebooks in pinned host RAM --------
        const uint64_t cb_elems = uint64_t(dflash2::kVocab) * dflash2::kRank;
        const uint64_t cb_bytes = cb_elems * 2ull;
        const TensorView* pred = get_tensor(ck, "candidate_selector.predecessor_codebook", "BF16",
                                            {dflash2::kVocab, dflash2::kRank}, err);
        if (!pred) return false;
        const TensorView* succ = get_tensor(ck, "candidate_selector.successor_codebook", "BF16",
                                            {dflash2::kVocab, dflash2::kRank}, err);
        if (!succ) return false;
        if (cudaHostAlloc(reinterpret_cast<void**>(&d.pred_cb), size_t(cb_bytes),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&d.succ_cb), size_t(cb_bytes),
                          cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash2: cudaHostAlloc codebooks failed";
            return false;
        }
        std::memcpy(d.pred_cb, pred->data, size_t(cb_bytes));
        std::memcpy(d.succ_cb, succ->data, size_t(cb_bytes));
        d.codebook_host_bytes = 2ull * cb_bytes;

        // -------- draft KV ring caches --------
        d.kv_bytes = uint64_t(dflash2::kLayers) * dflash2::kWindow *
                     uint64_t(dflash2::kKvHeads * dflash2::kHeadDim) * 2ull;
        if (cudaMalloc(reinterpret_cast<void**>(&d.k_cache), size_t(d.kv_bytes)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&d.v_cache), size_t(d.kv_bytes)) != cudaSuccess) {
            err = "dflash2: KV cache alloc failed";
            return false;
        }

        // -------- scratch arena --------
        struct Buf {
            float** fp;
            size_t floats;
        };
        std::vector<Buf> bufs = {
            {&d.hidden, 8ull * 2048ull},
            {&d.hn, 8ull * 2048ull},
            {&d.conv_out, 8ull * 2048ull},
            {&d.qraw, 8ull * 2048ull},
            {&d.kraw, 8ull * 256ull},
            {&d.vraw, 8ull * 256ull},
            {&d.qn, 8ull * 16ull * 128ull},
            {&d.attn_out, 8ull * 2048ull},
            {&d.attn_proj, 8ull * 2048ull},
            {&d.hn2, 8ull * 2048ull},
            {&d.mlp_in, 8ull * 2048ull},
            {&d.gate, 8ull * 6144ull},
            {&d.up, 8ull * 6144ull},
            {&d.mid, 8ull * 6144ull},
            {&d.dyn, 8ull * 512ull},
            {&d.dyn2, 8ull * 512ull},
            {&d.noise_embed_dev, 8ull * 2048ull},
            {&d.ctx_chunk, 16ull * 2048ull},
            {&d.ctx_k, 16ull * 256ull},
            {&d.ctx_v, 16ull * 256ull},
            {&d.fc_out, 16ull * 2048ull},
            {&d.draft_hidden, 7ull * 2048ull},
            {&d.h_proj, 7ull * 256ull},
            {&d.target_hidden_ring, 2048ull * 2048ull},
            {&d.target_hidden_new, 8ull * 2048ull},
            {&d.tap_buf, 16ull * 10240ull},
            {&d.attn_part, uint64_t(dflash2::kAttnSplits) * dflash2::kBlock *
                               dflash2::kHeads * (dflash2::kHeadDim + 2)},
        };
        size_t total_s = 0;
        for (const auto& b : bufs) total_s += (b.floats * 4ull + 255ull) & ~255ull;
        total_s += (8ull * 256ull * 2ull + 255ull) & ~255ull;  // noise_k
        total_s += (8ull * 256ull * 2ull + 255ull) & ~255ull;  // noise_v
        if (cudaMalloc(reinterpret_cast<void**>(&d.scratch_arena), total_s) != cudaSuccess) {
            err = "dflash2: scratch arena alloc failed";
            return false;
        }
        d.scratch_bytes = total_s;
        Arena a{d.scratch_arena, total_s, 0};
        for (const auto& b : bufs) {
            *b.fp = reinterpret_cast<float*>(a.alloc(size_t(b.floats * 4ull), 256));
        }
        d.noise_k = reinterpret_cast<uint16_t*>(a.alloc(8ull * 256ull * 2ull, 256));
        d.noise_v = reinterpret_cast<uint16_t*>(a.alloc(8ull * 256ull * 2ull, 256));
        if (a.pos != total_s) {
            err = "dflash2: scratch layout size mismatch";
            return false;
        }
        if (!dense_scratch_init(d.dense, 16, dflash2::kFcIn, stream, err)) return false;
        d.dense.need_rowmajor = false;  // all DFlash2 Q8 matrices are packed mma layout

        d.loaded = true;
        d.load_s = std::chrono::duration<double>(Clock::now() - t0).count();
        return true;
    } catch (const std::exception& ex) {
        err = std::string("dflash2_load: ") + ex.what();
        dflash2_free(d);
        return false;
    }
}

void dflash2_free(DFlash2Gpu& d) {
    if (d.weight_arena) cudaFree(d.weight_arena);
    if (d.k_cache) cudaFree(d.k_cache);
    if (d.v_cache) cudaFree(d.v_cache);
    if (d.scratch_arena) cudaFree(d.scratch_arena);
    dense_scratch_free(d.dense);
    auto cf = [](float*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    cf(d.hidden_norm);
    cf(d.final_norm);
    for (int l = 0; l < dflash2::kLayers; ++l) {
        DFlash2LayerGpu& L = d.layers[l];
        cf(L.input_layernorm);
        cf(L.post_attention_layernorm);
        cf(L.q_norm);
        cf(L.k_norm);
        cf(L.attn_base);
        cf(L.mlp_base);
    }
    if (d.pred_cb) {
        cudaFreeHost(d.pred_cb);
        d.pred_cb = nullptr;
    }
    if (d.succ_cb) {
        cudaFreeHost(d.succ_cb);
        d.succ_cb = nullptr;
    }
    d = DFlash2Gpu{};
}

// ---- P8A O6: bit-exact selector scoring helpers (host, runtime ISA dispatch) ----
// The AVX-512 (P8A O6) path is compiled under a GCC target pragma and selected
// at runtime via cpu_isa() (Q4_CPU_ISA=auto|avx512|avx2|scalar); the AVX2 and
// scalar fallbacks evaluate the exact same per-lane operations (bit-identical
// across all three ISA backends).
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")
static inline void selector_transpose16x16(const __m512 r[16], __m512 o[16]) {
    __m512 t[16], u[16];
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        u[i] = _mm512_shuffle_ps(t[i], t[i + 2], 0x44);
        u[i + 1] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0x44);
        u[i + 2] = _mm512_shuffle_ps(t[i], t[i + 2], 0xEE);
        u[i + 3] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0xEE);
    }
    static constexpr int kcol[4] = {0, 2, 1, 3};
    static const int32_t sel1[4][16] = {
        {0, 1, 2, 3, 16, 17, 18, 19, 0, 1, 2, 3, 16, 17, 18, 19},
        {4, 5, 6, 7, 20, 21, 22, 23, 4, 5, 6, 7, 20, 21, 22, 23},
        {8, 9, 10, 11, 24, 25, 26, 27, 8, 9, 10, 11, 24, 25, 26, 27},
        {12, 13, 14, 15, 28, 29, 30, 31, 12, 13, 14, 15, 28, 29, 30, 31},
    };
    static const int32_t sel2[16] = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
    const __m512i sel2v = _mm512_loadu_si512(sel2);
#pragma unroll
    for (int L = 0; L < 4; ++L) {
        const __m512i s1 = _mm512_loadu_si512(sel1[L]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            __m512 p = _mm512_permutex2var_ps(u[j], s1, u[4 + j]);
            __m512 q = _mm512_permutex2var_ps(u[8 + j], s1, u[12 + j]);
            o[4 * L + kcol[j]] = _mm512_permutex2var_ps(p, sel2v, q);
        }
    }
}
static inline __m512 selector_bf16x16_to_f32(const uint16_t* p) {
    __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
    return _mm512_castsi512_ps(u);
}
void dflash2_selector_pvec_avx512(const uint16_t* pred_row, const float* hp, float* pvec) {
    for (int r = 0; r < dflash2::kRank; r += 16) {
        __m512 f = selector_bf16x16_to_f32(pred_row + r);
        __m512 p = _mm512_loadu_ps(hp + r);
        _mm512_storeu_ps(pvec + r, _mm512_mul_ps(f, p));
    }
}
void dflash2_selector_gather_t_avx512(const uint16_t* succ_cb, const int32_t* cand16,
                                      uint32_t vmask, float* succ_t) {
    alignas(64) float t[16][16];
    for (int rb = 0; rb < dflash2::kRank / 16; ++rb) {
        for (int k = 0; k < 16; ++k) {
            if ((vmask >> k) & 1u) {
                const uint16_t* row =
                    succ_cb + size_t(cand16[k]) * dflash2::kRank + rb * 16;
                _mm512_store_ps(t[k], selector_bf16x16_to_f32(row));
            } else {
                _mm512_store_ps(t[k], _mm512_setzero_ps());
            }
        }
        __m512 o[16];
        selector_transpose16x16(reinterpret_cast<const __m512*>(t), o);
        for (int j = 0; j < 16; ++j)
            _mm512_storeu_ps(succ_t + size_t(rb * 16 + j) * 16, o[j]);
    }
}
void dflash2_selector_dot16_avx512(const float* pvec, const float* succ_t, float* acc16) {
    __m512 acc = _mm512_setzero_ps();
    for (int r = 0; r < dflash2::kRank; ++r) {
        __m512 p = _mm512_set1_ps(pvec[r]);
        __m512 s = _mm512_loadu_ps(succ_t + size_t(r) * 16);
        acc = _mm512_fmadd_ps(p, s, acc);
    }
    _mm512_storeu_ps(acc16, acc);
}
#pragma GCC pop_options

void dflash2_selector_pvec(const uint16_t* pred_row, const float* hp, float* pvec) {
    const CpuIsa isa = cpu_isa();
    if (isa >= CpuIsa::kAvx512) {
        dflash2_selector_pvec_avx512(pred_row, hp, pvec);
        return;
    }
    if (isa >= CpuIsa::kAvx2) {
        int r = 0;
        for (; r + 8 <= dflash2::kRank; r += 8) {
            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pred_row + r));
            const __m256i f32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
            const __m256 v = _mm256_mul_ps(_mm256_castsi256_ps(f32), _mm256_loadu_ps(hp + r));
            _mm256_storeu_ps(pvec + r, v);
        }
        for (; r < dflash2::kRank; ++r) pvec[r] = bf16_to_f32(pred_row[r]) * hp[r];
        return;
    }
    for (int r = 0; r < dflash2::kRank; ++r) pvec[r] = bf16_to_f32(pred_row[r]) * hp[r];
}

uint32_t dflash2_selector_gather_t(const uint16_t* succ_cb, const int32_t* cand16, int vocab,
                                   float* succ_t) {
    uint32_t vmask = 0;
    for (int k = 0; k < 16; ++k) {
        const int32_t cand = cand16[k];
        if (cand >= 0 && cand < vocab) vmask |= 1u << k;
    }
    if (cpu_isa() >= CpuIsa::kAvx512) {
        dflash2_selector_gather_t_avx512(succ_cb, cand16, vmask, succ_t);
        return vmask;
    }
    for (int r = 0; r < dflash2::kRank; ++r) {
        for (int k = 0; k < 16; ++k) {
            if ((vmask >> k) & 1u)
                succ_t[size_t(r) * 16 + k] =
                    bf16_to_f32(succ_cb[size_t(cand16[k]) * dflash2::kRank + r]);
            else
                succ_t[size_t(r) * 16 + k] = 0.0f;
        }
    }
    return vmask;
}

void dflash2_selector_dot16(const float* pvec, const float* succ_t, float* acc16) {
    const CpuIsa isa = cpu_isa();
    if (isa >= CpuIsa::kAvx512) {
        dflash2_selector_dot16_avx512(pvec, succ_t, acc16);
        return;
    }
    if (isa >= CpuIsa::kAvx2) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int r = 0; r < dflash2::kRank; ++r) {
            const __m256 p = _mm256_set1_ps(pvec[r]);
            const __m256 s0 = _mm256_loadu_ps(succ_t + size_t(r) * 16);
            const __m256 s1 = _mm256_loadu_ps(succ_t + size_t(r) * 16 + 8);
            acc0 = _mm256_fmadd_ps(p, s0, acc0);
            acc1 = _mm256_fmadd_ps(p, s1, acc1);
        }
        _mm256_storeu_ps(acc16, acc0);
        _mm256_storeu_ps(acc16 + 8, acc1);
        return;
    }
    for (int k = 0; k < 16; ++k) acc16[k] = 0.0f;
    for (int r = 0; r < dflash2::kRank; ++r) {
        const float p = pvec[r];
        for (int k = 0; k < 16; ++k)
            acc16[k] = std::fmaf(p, succ_t[size_t(r) * 16 + k], acc16[k]);
    }
}

void dflash2_select_chain_host(const DFlash2Gpu& d, uint32_t anchor_token, int npos,
                               const int32_t* cand_ids, const float* unary,
                               const float* h_proj, uint32_t* out_tokens) {
    if (!d.pred_cb || !d.succ_cb || npos <= 0) return;
    alignas(64) float succ_t[size_t(dflash2::kRank) * dflash2::kTopK];
    alignas(64) float pvec[dflash2::kRank];
    alignas(64) float acc[dflash2::kTopK];
    uint32_t pred = anchor_token;
    for (int pos = 0; pos < npos; ++pos) {
        const float* hp = h_proj + size_t(pos) * dflash2::kRank;
        const uint16_t* prow = d.pred_cb + size_t(pred) * dflash2::kRank;
        dflash2_selector_pvec(prow, hp, pvec);
        const int32_t* c16 = cand_ids + size_t(pos) * dflash2::kTopK;
        dflash2_selector_gather_t(d.succ_cb, c16, dflash2::kVocab, succ_t);
        dflash2_selector_dot16(pvec, succ_t, acc);
        float best = -INFINITY;
        int bestk = 0;
        for (int k = 0; k < dflash2::kTopK; ++k) {
            const int32_t cand = c16[k];
            if (cand < 0 || cand >= dflash2::kVocab) continue;
            const float score = unary[size_t(pos) * dflash2::kTopK + k] + acc[k];
            if (score > best) {
                best = score;
                bestk = k;
            }
        }
        pred = uint32_t(c16[bestk]);
        out_tokens[pos] = pred;
    }
}

}  // namespace q4
