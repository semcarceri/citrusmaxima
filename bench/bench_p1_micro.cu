#include "common/doorbell.h"
#include "common/half.h"
#include "format/model.h"
#include "kernels/cpu/cold_expert_avx512.h"
#include "kernels/cuda/hc_norm.h"
#include "kernels/cuda/hybrid_moe.h"
#include "kernels/cuda/moe_exl3.h"
#include "reference/exl3_ref.h"

#include <cuda_runtime.h>
#include <immintrin.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q4;

namespace {

constexpr double kExpertBytes = 3.0 * 524288.0 + 15360.0;  // 1,588,224 B/expert incl suh/svh
constexpr double kDirectBytes = 1588224.0;
constexpr double kInt8Bytes = double(kInt8ExpertBytes);  // 3,244,032 B: int8 weights + fp16 scales + int16 block rowsums
constexpr double kHcBytes = 256.0 * 8192 * 2 + 8192 * 256 * 2 + 4.0 * 8192 * 2 + 8192 * 2;
constexpr double kVramPeakGbs = 448.0;
constexpr double kDramPeakGbs = 39.0;

#define BENCH_CUDA_TRY(expr)                                                              \
    do {                                                                                  \
        cudaError_t bench_err__ = (expr);                                                 \
        if (bench_err__ != cudaSuccess) {                                                 \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(bench_err__)); \
        }                                                                                 \
    } while (0)

struct Stat {
    double mean_us = 0, min_us = 0, p50_us = 0, max_us = 0;
};

struct Parity {
    double rel_l2 = 0, max_abs = 0, cos = 1.0;
};

struct RouteData {
    int T = 0;
    std::vector<int> expert;  // [R]
    std::vector<int> token;
    std::vector<int> orig;
    std::vector<float> weight;
};

struct HybridCase {
    int T = 0;
    int cold_routes = 0;
    int cold_tasks = 0;
    int hot_routes = 0;
    int hot_unique = 0;
    int cold_unique = 0;
    RouteData routes;
    std::vector<uint8_t> is_host;  // [T*8]
    std::vector<int> task_offset;
    std::vector<int> entry_expert;
    std::vector<int> entry_token;
    std::vector<int> entry_orig;
    std::vector<float> entry_weight;
    HybridColdPlan plan;
    MoeSchedule hot_sched;
    MoeSchedule full_sched;
    uint8_t* d_is_host = nullptr;
    double hyb_direct_us = 0, hyb_int8_us = 0;
    double hot_gpu_us = 0, cpu_cold_direct_us = 0, cpu_cold_int8_us = 0;
    double hyb_direct_gbs = 0, hyb_int8_gbs = 0;
    Parity par_direct;
    Parity par_int8;
    bool det_direct = false, det_int8 = false;
};

struct MoeResult {
    int T = 0, routes = 0, unique = 0;
    Parity parity;
    bool det = false;
    Stat gpu;
    double eff_gbs = 0;
};

struct HcResult {
    int T = 0;
    Parity par_mixed, par_resnew;
    bool det = false;
    Stat gpu;
    double eff_gbs = 0;
};

struct CpuBench {
    int E = 0, T = 0;
    Stat st;
    double eff_gbs = 0;
};

struct CpuParity {
    Parity t1, t8;
};

struct RawBwResult {
    double bytes = 0;
    Stat st;
    double gbs = 0;
    int blocks = 0, threads = 0;
};

__global__ void raw_read_bw_kernel(const uint4* __restrict__ p, size_t n16, uint32_t* sink) {
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t a = 0, b = 0, c = 0, d = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n16; i += stride) {
        uint4 v;
        asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p + i));
        a ^= v.x; b ^= v.y; c ^= v.z; d ^= v.w;
    }
    if ((a ^ b ^ c ^ d) == 0xdeadbeefu) sink[0] = a;
}

std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

std::string jstat(const Stat& s) {
    std::ostringstream o;
    o << "{\"mean_us\":" << jnum(s.mean_us) << ",\"min_us\":" << jnum(s.min_us)
      << ",\"p50_us\":" << jnum(s.p50_us) << ",\"max_us\":" << jnum(s.max_us) << "}";
    return o.str();
}

std::string jpar(const Parity& p) {
    std::ostringstream o;
    o << "{\"rel_l2\":" << jnum(p.rel_l2) << ",\"max_abs\":" << jnum(p.max_abs)
      << ",\"cos\":" << jnum(p.cos) << "}";
    return o.str();
}

template <class F>
Stat time_gpu(int warmup, int iters, cudaStream_t stream, F fn) {
    for (int i = 0; i < warmup; ++i) fn();
    BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
    cudaEvent_t a, b;
    BENCH_CUDA_TRY(cudaEventCreate(&a));
    BENCH_CUDA_TRY(cudaEventCreate(&b));
    std::vector<double> ts;
    ts.reserve(size_t(iters));
    for (int i = 0; i < iters; ++i) {
        BENCH_CUDA_TRY(cudaEventRecord(a, stream));
        fn();
        BENCH_CUDA_TRY(cudaEventRecord(b, stream));
        BENCH_CUDA_TRY(cudaEventSynchronize(b));
        float ms = 0.0f;
        BENCH_CUDA_TRY(cudaEventElapsedTime(&ms, a, b));
        ts.push_back(double(ms) * 1000.0);
    }
    BENCH_CUDA_TRY(cudaEventDestroy(a));
    BENCH_CUDA_TRY(cudaEventDestroy(b));
    std::sort(ts.begin(), ts.end());
    Stat s;
    double sum = 0;
    for (double v : ts) sum += v;
    s.mean_us = sum / double(ts.size());
    s.min_us = ts.front();
    s.p50_us = ts[ts.size() / 2];
    s.max_us = ts.back();
    return s;
}

template <class F>
Stat time_cpu(int warmup, int iters, F fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ts;
    ts.reserve(size_t(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    Stat s;
    double sum = 0;
    for (double v : ts) sum += v;
    s.mean_us = sum / double(ts.size());
    s.min_us = ts.front();
    s.p50_us = ts[ts.size() / 2];
    s.max_us = ts.back();
    return s;
}

Parity compare_f64_f32(const double* ref, const float* got, size_t n) {
    double diff2 = 0, ref2 = 0, norm2 = 0, dot = 0, maxabs = 0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i];
        const double g = double(got[i]);
        const double d = g - r;
        diff2 += d * d;
        ref2 += r * r;
        norm2 += g * g;
        dot += g * r;
        const double ad = std::fabs(d);
        if (ad > maxabs) maxabs = ad;
    }
    Parity p;
    p.rel_l2 = ref2 > 0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
    p.max_abs = maxabs;
    p.cos = (norm2 > 0 && ref2 > 0) ? dot / std::sqrt(norm2 * ref2) : 1.0;
    return p;
}

bool bits_equal(const float* a, const float* b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

float urand(uint64_t& s) {
    return float((splitmix64(s) >> 11) * (1.0 / 9007199254740992.0));
}

float det_normalish(uint64_t& s) {
    return (urand(s) + urand(s) + urand(s) - 1.5f) * 1.2f;
}

std::vector<int> topk_filtered(const double* logits, const std::vector<int>& cand, int k) {
    std::vector<int> ids = cand;
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });
    if (int(ids.size()) > k) ids.resize(k);
    return ids;
}

std::vector<float> softmax_selected(const double* logits, const std::vector<int>& ids) {
    double mx = -1e300;
    for (int id : ids) mx = std::max(mx, logits[id]);
    std::vector<double> ex(ids.size());
    double sum = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        ex[i] = std::exp(logits[ids[i]] - mx);
        sum += ex[i];
    }
    std::vector<float> w(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) w[i] = float(ex[i] / sum);
    return w;
}

MoeSchedule build_schedule(const RouteData& rd, const std::vector<int>& sel, bool grouped) {
    MoeSchedule s;
    s.T = rd.T;
    s.grouped = grouped;
    s.n_routes = int(sel.size());
    for (int r : sel) {
        s.route_token.push_back(rd.token[r]);
        s.route_slot.push_back(rd.expert[r]);
        s.route_orig_id.push_back(rd.orig[r]);
        s.route_weight.push_back(rd.weight[r]);
    }
    if (grouped && s.n_routes > 0) {
        std::map<int, std::vector<int>> groups;
        for (int i = 0; i < s.n_routes; ++i) groups[rd.expert[sel[i]]].push_back(i);
        s.n_groups = int(groups.size());
        for (auto& kv : groups) {
            s.group_slot.push_back(kv.first);
            s.group_offset.push_back(int(s.group_routes.size()));
            for (int idx : kv.second) s.group_routes.push_back(idx);
        }
        s.group_offset.push_back(int(s.group_routes.size()));
    }
    return s;
}

int count_unique(const std::vector<int>& v) {
    std::vector<int> t = v;
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    return int(t.size());
}

int read_int_file(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return -999;
    int v = -999;
    if (std::fscanf(f, "%d", &v) != 1) v = -999;
    std::fclose(f);
    return v;
}

std::string read_first_line(const char* path) {
    std::ifstream in(path);
    std::string line;
    if (in) std::getline(in, line);
    return line;
}

std::string cpu_model_name() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string v = line.substr(pos + 1);
                while (!v.empty() && v[0] == ' ') v.erase(v.begin());
                return v;
            }
        }
    }
    return "unknown";
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir = "models/qwen4-exl3-4.17bpw";
    if (const char* env = std::getenv("Q4_MODEL_DIR")) model_dir = env;
    std::string json_path = "p1_micro.json";
    int iters = 100, warmup = 10;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) json_path = argv[++i];
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    }
    const bool pin_ok = cold_pin_thread_to_core(0);
    try {
        Layer0Model model;
        std::string err;
        if (!load_layer0_model(model_dir, model, err)) {
            std::fprintf(stderr, "model load failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("CitrusMaxima P1 microbench: tensors=%zu experts=%d no_turbo=%d pin_core0=%d\n",
                    model.ckpt.tensor_count(), Layer0Model::kExperts,
                    read_int_file("/sys/devices/system/cpu/intel_pstate/no_turbo"), pin_ok ? 1 : 0);

        int dev = 0;
        cudaDeviceProp prop{};
        BENCH_CUDA_TRY(cudaGetDeviceProperties(&prop, dev));
        int drv_ver = 0, rt_ver = 0;
        cudaDriverGetVersion(&drv_ver);
        cudaRuntimeGetVersion(&rt_ver);
        std::printf("GPU: %s sm_%d%d SMs=%d mem=%.2f GiB cuda=%d/%d\n", prop.name, prop.major,
                    prop.minor, prop.multiProcessorCount,
                    double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0), drv_ver, rt_ver);

        cudaStream_t stream = nullptr;
        BENCH_CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        // Raw GDDR6 read-only bandwidth ceiling: 256 MB streaming ld.global.cs.v4.b32.
        RawBwResult raw_bw;
        {
            const size_t bytes = 256ull * 1024 * 1024;
            uint4* d_bw = nullptr;
            uint32_t* d_sink = nullptr;
            BENCH_CUDA_TRY(cudaMalloc(&d_bw, bytes));
            BENCH_CUDA_TRY(cudaMalloc(&d_sink, 64));
            BENCH_CUDA_TRY(cudaMemset(d_bw, 1, bytes));
            raw_bw.bytes = double(bytes);
            raw_bw.blocks = prop.multiProcessorCount * 8;
            raw_bw.threads = 256;
            const size_t n16 = bytes / 16;
            raw_bw.st = time_gpu(10, 100, stream, [&] {
                raw_read_bw_kernel<<<raw_bw.blocks, raw_bw.threads, 0, stream>>>(
                    d_bw, n16, d_sink);
            });
            raw_bw.gbs = raw_bw.bytes / (raw_bw.st.mean_us * 1e-6) / 1e9;
            cudaFree(d_bw);
            cudaFree(d_sink);
            std::printf("Raw GDDR6 read-only probe (256 MB, v4.b32): %.2f us  %.1f GB/s (%.1f%% of 448)\n",
                        raw_bw.st.mean_us, raw_bw.gbs, 100.0 * raw_bw.gbs / kVramPeakGbs);
        }

        const int mism_gpu = gpu_validate_mul1_codebook(stream);
        const int mism_cpu = cold_validate_mul1_cpu();
        BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
        std::printf("mul1 codebook mismatches: gpu=%d cpu_avx512=%d (int8 per-128-block fp16 scales)\n",
                    mism_gpu, mism_cpu);

        // Deterministic inputs: x [16][2048], HC res [16][8192], block_out [16][2048].
        uint64_t rng = 0x123456789abcdefull;
        std::vector<float> x(size_t(16) * 2048);
        for (float& v : x) v = det_normalish(rng);
        std::vector<float> hc_res(size_t(16) * 8192);
        for (float& v : hc_res) v = det_normalish(rng) * 0.5f;
        std::vector<float> hc_block(size_t(16) * 2048);
        for (float& v : hc_block) v = det_normalish(rng) * 0.5f;

        // Router logits [16][256] = x @ router^T (router f16 [256][2048]).
        std::vector<double> logits(size_t(16) * 256, 0.0);
        for (int t = 0; t < 16; ++t) {
            for (int e = 0; e < 256; ++e) {
                const uint16_t* wr = model.router + size_t(e) * 2048;
                double s = 0.0;
                for (int k = 0; k < 2048; ++k) s += double(x[size_t(t) * 2048 + k]) * double(half_to_float(wr[k]));
                logits[size_t(t) * 256 + e] = s;
            }
        }
        std::vector<int> all_experts(256);
        std::iota(all_experts.begin(), all_experts.end(), 0);
        std::vector<int> hot_experts(218);
        std::iota(hot_experts.begin(), hot_experts.end(), 0);
        std::vector<int> cold_experts(38);
        for (int i = 0; i < 38; ++i) cold_experts[i] = 218 + i;

        // Real router top-8 routing for GPU-only MoE.
        std::map<int, RouteData> route_full;
        for (int T : {1, 8, 16}) {
            RouteData rd;
            rd.T = T;
            for (int t = 0; t < T; ++t) {
                const double* lt = &logits[size_t(t) * 256];
                std::vector<int> ids = topk_filtered(lt, all_experts, 8);
                std::vector<float> w = softmax_selected(lt, ids);
                for (int k = 0; k < 8; ++k) {
                    rd.expert.push_back(ids[k]);
                    rd.token.push_back(t);
                    rd.orig.push_back(t * 8 + k);
                    rd.weight.push_back(w[k]);
                }
            }
            route_full[T] = rd;
        }

        // Buffers shared by GPU paths.
        float *d_x = nullptr, *d_out = nullptr, *d_out2 = nullptr;
        BENCH_CUDA_TRY(cudaMalloc(&d_x, size_t(16) * 2048 * sizeof(float)));
        BENCH_CUDA_TRY(cudaMalloc(&d_out, size_t(16) * 2048 * sizeof(float)));
        BENCH_CUDA_TRY(cudaMalloc(&d_out2, size_t(16) * 2048 * sizeof(float)));
        BENCH_CUDA_TRY(cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));

        // ------------------------------------------------------------------
        // GPU-only MoE + parity/determinism/timing
        // ------------------------------------------------------------------
        GpuMoeContext ctx_all;
        if (!gpu_moe_init(ctx_all, model, all_experts, stream, err)) {
            std::fprintf(stderr, "gpu_moe_init(all) failed: %s\n", err.c_str());
            return 1;
        }
        BENCH_CUDA_TRY(cudaStreamSynchronize(stream));

        std::map<int, MoeResult> moe_res;
        std::map<int, MoeSchedule> moe_full_sched;
        for (int T : {1, 8, 16}) {
            const RouteData& rd = route_full[T];
            std::vector<int> sel(rd.expert.size());
            std::iota(sel.begin(), sel.end(), 0);
            MoeSchedule sched = build_schedule(rd, sel, T > 1);
            if (sched.grouped) {
                std::map<int, int> hist;
                for (int g = 0; g < sched.n_groups; ++g) {
                    const int re = sched.group_offset[g + 1] - sched.group_offset[g];
                    hist[re]++;
                }
                std::printf("  group size histogram T=%d:", T);
                for (auto& kv : hist) std::printf(" r=%d:%d", kv.first, kv.second);
                std::printf("\n");
            }
            moe_full_sched[T] = sched;
            gpu_moe_upload_schedule(ctx_all, sched, stream);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            gpu_moe_launch(ctx_all, sched, d_x, d_out, nullptr, nullptr, stream);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            gpu_moe_launch(ctx_all, sched, d_x, d_out2, nullptr, nullptr, stream);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            std::vector<float> h_out(size_t(T) * 2048), h_out2(size_t(T) * 2048);
            BENCH_CUDA_TRY(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
            BENCH_CUDA_TRY(cudaMemcpy(h_out2.data(), d_out2, h_out2.size() * 4, cudaMemcpyDeviceToHost));
            MoeResult r;
            r.T = T;
            r.routes = int(rd.expert.size());
            r.unique = count_unique(rd.expert);
            r.det = bits_equal(h_out.data(), h_out2.data(), h_out.size());
            std::vector<double> oracle_out;
            std::printf("  oracle GPU MoE T=%d (R=%d, unique=%d) ...\n", T, r.routes, r.unique);
            std::fflush(stdout);
            moe_layer_oracle(model, x.data(), T, rd.expert, rd.token, rd.weight, oracle_out);
            r.parity = compare_f64_f32(oracle_out.data(), h_out.data(), h_out.size());
            r.gpu = time_gpu(warmup, iters, stream, [&] {
                gpu_moe_launch(ctx_all, sched, d_x, d_out, nullptr, nullptr, stream);
            });
            r.eff_gbs = double(r.unique) * kExpertBytes / (r.gpu.mean_us * 1e-6) / 1e9;
            std::printf("  GPU MoE T=%2d: %8.2f us  %6.1f GB/s  relL2=%.3g maxabs=%.3g cos=%.9f det=%d\n",
                        T, r.gpu.mean_us, r.eff_gbs, r.parity.rel_l2, r.parity.max_abs,
                        r.parity.cos, r.det ? 1 : 0);
            moe_res[T] = r;
        }

        // ------------------------------------------------------------------
        // P1b diagnostic: stage breakdown + load-only/decode-only variants
        // ------------------------------------------------------------------
        struct ProbeRes {
            double rotate_us = 0, gate_epi_us = 0, down_epi_us = 0;
            double gate_full_us = 0, gate_load_us = 0, gate_dec_us = 0;
            double down_full_us = 0, down_load_us = 0, down_dec_us = 0;
            double compute_us = 0, combine_us = 0;
            double gate_bytes = 0, down_bytes = 0, total_bytes = 0;
        };
        std::map<int, ProbeRes> probe;
        uint8_t* d_zero_mask = nullptr;
        BENCH_CUDA_TRY(cudaMalloc(&d_zero_mask, 128));
        BENCH_CUDA_TRY(cudaMemset(d_zero_mask, 0, 128));
        const int probe_iters = 50;
        for (int T : {1, 8, 16}) {
            const MoeSchedule& sched = moe_full_sched[T];
            gpu_moe_upload_schedule(ctx_all, sched, stream);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            ProbeRes pr;
            auto tp = [&](int stage, int variant) {
                return time_gpu(5, probe_iters, stream, [&] {
                    gpu_moe_probe_launch(ctx_all, sched, d_x, stage, variant, stream);
                }).mean_us;
            };
            pr.rotate_us = tp(0, 0);
            pr.gate_full_us = tp(1, 0);
            pr.gate_load_us = tp(1, 1);
            pr.gate_dec_us = tp(1, 2);
            pr.gate_epi_us = tp(2, 0);
            pr.down_full_us = tp(3, 0);
            pr.down_load_us = tp(3, 1);
            pr.down_dec_us = tp(3, 2);
            pr.down_epi_us = tp(4, 0);
            pr.compute_us = time_gpu(5, probe_iters, stream, [&] {
                gpu_moe_launch_compute(ctx_all, sched, d_x, stream);
            }).mean_us;
            pr.combine_us = time_gpu(5, probe_iters, stream, [&] {
                gpu_moe_combine_launch(gpu_moe_partial_dev(ctx_all), nullptr, d_zero_mask,
                                       T, d_out, stream);
            }).mean_us;
            pr.gate_bytes = 2.0 * double(moe_res[T].unique) * 524288.0;
            pr.down_bytes = double(moe_res[T].unique) * 524288.0;
            pr.total_bytes = pr.gate_bytes + pr.down_bytes;
            probe[T] = pr;
            std::printf("  PROBE T=%2d us: rot=%.2f gate(full/load/dec)=%.2f/%.2f/%.2f gate_epi=%.2f "
                        "down(full/load/dec)=%.2f/%.2f/%.2f down_epi=%.2f compute=%.2f combine=%.2f\n",
                        T, pr.rotate_us, pr.gate_full_us, pr.gate_load_us, pr.gate_dec_us,
                        pr.gate_epi_us, pr.down_full_us, pr.down_load_us, pr.down_dec_us,
                        pr.down_epi_us, pr.compute_us, pr.combine_us);
            std::printf("  PROBE T=%2d GB/s: gate_load=%.1f gate_full=%.1f down_load=%.1f down_full=%.1f\n",
                        T, pr.gate_bytes / (pr.gate_load_us * 1e-6) / 1e9,
                        pr.gate_bytes / (pr.gate_full_us * 1e-6) / 1e9,
                        pr.down_bytes / (pr.down_load_us * 1e-6) / 1e9,
                        pr.down_bytes / (pr.down_full_us * 1e-6) / 1e9);
        }

        // ------------------------------------------------------------------
        // Fused 4-stream HC + RMSNorm + parity/timing
        // ------------------------------------------------------------------
        GpuHcContext hc_ctx;
        if (!hc_gpu_init(hc_ctx, model.hc_mlp, stream, err)) {
            std::fprintf(stderr, "hc_gpu_init failed: %s\n", err.c_str());
            return 1;
        }
        float *d_hc_res = nullptr, *d_hc_block = nullptr, *d_hc_mixed = nullptr, *d_hc_rn = nullptr;
        float *d_hc_xn = nullptr, *d_hc_inj = nullptr;
        BENCH_CUDA_TRY(cudaMalloc(&d_hc_res, hc_res.size() * 4));
        BENCH_CUDA_TRY(cudaMalloc(&d_hc_block, hc_block.size() * 4));
        BENCH_CUDA_TRY(cudaMalloc(&d_hc_mixed, size_t(16) * 2048 * 4));
        BENCH_CUDA_TRY(cudaMalloc(&d_hc_rn, size_t(16) * 8192 * 4));
        BENCH_CUDA_TRY(cudaMalloc(&d_hc_xn, size_t(16) * 8192 * 4));
        BENCH_CUDA_TRY(cudaMalloc(&d_hc_inj, size_t(16) * 4 * 4));
        BENCH_CUDA_TRY(cudaMemcpy(d_hc_res, hc_res.data(), hc_res.size() * 4, cudaMemcpyHostToDevice));
        BENCH_CUDA_TRY(cudaMemcpy(d_hc_block, hc_block.data(), hc_block.size() * 4, cudaMemcpyHostToDevice));
        BENCH_CUDA_TRY(cudaStreamSynchronize(stream));

        std::map<int, HcResult> hc_res_map;
        for (int T : {1, 8, 16}) {
            hc_gpu_launch(hc_ctx, d_hc_res, d_hc_block, T, d_hc_mixed, d_hc_rn, d_hc_xn, d_hc_inj, stream);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            std::vector<float> mixed1(size_t(T) * 2048), rn1(size_t(T) * 8192);
            std::vector<float> mixed2(size_t(T) * 2048), rn2(size_t(T) * 8192);
            BENCH_CUDA_TRY(cudaMemcpy(mixed1.data(), d_hc_mixed, mixed1.size() * 4, cudaMemcpyDeviceToHost));
            BENCH_CUDA_TRY(cudaMemcpy(rn1.data(), d_hc_rn, rn1.size() * 4, cudaMemcpyDeviceToHost));
            hc_gpu_launch(hc_ctx, d_hc_res, d_hc_block, T, d_hc_mixed, d_hc_rn, nullptr, nullptr, stream);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            BENCH_CUDA_TRY(cudaMemcpy(mixed2.data(), d_hc_mixed, mixed2.size() * 4, cudaMemcpyDeviceToHost));
            BENCH_CUDA_TRY(cudaMemcpy(rn2.data(), d_hc_rn, rn2.size() * 4, cudaMemcpyDeviceToHost));
            HcResult r;
            r.T = T;
            r.det = bits_equal(mixed1.data(), mixed2.data(), mixed1.size()) &&
                    bits_equal(rn1.data(), rn2.data(), rn1.size());
            std::vector<double> dres(size_t(T) * 8192), dblk(size_t(T) * 2048);
            for (size_t i = 0; i < dres.size(); ++i) dres[i] = double(hc_res[i]);
            for (size_t i = 0; i < dblk.size(); ++i) dblk[i] = double(hc_block[i]);
            std::vector<double> omixed(size_t(T) * 2048), orn(size_t(T) * 8192);
            hc_mix_combine_oracle(model.hc_mlp, dres.data(), dblk.data(), T,
                                  omixed.data(), nullptr, nullptr, orn.data());
            r.par_mixed = compare_f64_f32(omixed.data(), mixed1.data(), mixed1.size());
            r.par_resnew = compare_f64_f32(orn.data(), rn1.data(), rn1.size());
            r.gpu = time_gpu(warmup, iters, stream, [&] {
                hc_gpu_launch(hc_ctx, d_hc_res, d_hc_block, T, d_hc_mixed, d_hc_rn, nullptr, nullptr, stream);
            });
            r.eff_gbs = kHcBytes / (r.gpu.mean_us * 1e-6) / 1e9;
            std::printf("  HC    T=%2d: %8.2f us  %6.1f GB/s  relL2(mix=%.3g,rn=%.3g) cos=%.9f det=%d\n",
                        T, r.gpu.mean_us, r.eff_gbs, r.par_mixed.rel_l2, r.par_resnew.rel_l2,
                        std::min(r.par_mixed.cos, r.par_resnew.cos), r.det ? 1 : 0);
            hc_res_map[T] = r;
        }

        // ------------------------------------------------------------------
        // Hybrid routing (85% hot GPU / 15% cold CPU) + ctx_hot
        // ------------------------------------------------------------------
        std::map<int, HybridCase> hyb;
        for (int T : {1, 8, 16}) {
            HybridCase h;
            h.T = T;
            h.is_host.assign(size_t(T) * 8, 0);
            const int cold_total = int(std::lround(0.15 * 8.0 * T));
            const int base = cold_total / T, rem = cold_total % T;
            for (int t = 0; t < T; ++t) {
                const double* lt = &logits[size_t(t) * 256];
                const int n_cold = base + (t < rem ? 1 : 0);
                const int n_hot = 8 - n_cold;
                std::vector<int> hot_ids = topk_filtered(lt, hot_experts, n_hot);
                std::vector<int> cold_ids = topk_filtered(lt, cold_experts, n_cold);
                std::vector<int> ids = hot_ids;
                ids.insert(ids.end(), cold_ids.begin(), cold_ids.end());
                std::vector<float> w = softmax_selected(lt, ids);
                for (int k = 0; k < 8; ++k) {
                    const int r = t * 8 + k;
                    h.routes.expert.push_back(ids[k]);
                    h.routes.token.push_back(t);
                    h.routes.orig.push_back(r);
                    h.routes.weight.push_back(w[k]);
                    h.is_host[r] = (k >= n_hot) ? 1 : 0;
                }
            }
            h.routes.T = T;
            h.cold_routes = cold_total;
            h.hot_routes = 8 * T - cold_total;
            std::vector<int> hot_sel, all_sel;
            for (int r = 0; r < 8 * T; ++r) {
                all_sel.push_back(r);
                if (!h.is_host[r]) hot_sel.push_back(r);
            }
            h.hot_sched = build_schedule(h.routes, hot_sel, T > 1);
            h.full_sched = build_schedule(h.routes, all_sel, T > 1);
            h.hot_unique = count_unique([&] {
                std::vector<int> v;
                for (int r : hot_sel) v.push_back(h.routes.expert[r]);
                return v;
            }());
            // Group cold routes by expert into tasks of <= 8 entries.
            struct E { int expert, token, orig; float weight; };
            std::vector<E> ce;
            for (int r = 0; r < 8 * T; ++r) {
                if (h.is_host[r]) ce.push_back({h.routes.expert[r], h.routes.token[r], r, h.routes.weight[r]});
            }
            std::sort(ce.begin(), ce.end(), [](const E& a, const E& b) {
                if (a.expert != b.expert) return a.expert < b.expert;
                return a.orig < b.orig;
            });
            h.task_offset.push_back(0);
            for (size_t i = 0; i < ce.size(); ++i) {
                if (i > 0 && (ce[i].expert != ce[i - 1].expert || (i % 8) == 0)) {
                    h.task_offset.push_back(int(i));
                }
                h.entry_expert.push_back(ce[i].expert);
                h.entry_token.push_back(ce[i].token);
                h.entry_orig.push_back(ce[i].orig);
                h.entry_weight.push_back(ce[i].weight);
            }
            h.task_offset.push_back(int(ce.size()));
            h.cold_tasks = int(h.task_offset.size()) - 1;
            h.cold_unique = count_unique(h.entry_expert);
            BENCH_CUDA_TRY(cudaMalloc(&h.d_is_host, h.is_host.size()));
            BENCH_CUDA_TRY(cudaMemcpy(h.d_is_host, h.is_host.data(), h.is_host.size(), cudaMemcpyHostToDevice));
            if (!hybrid_plan_init(h.plan, T, kColdModeDirectExl3, h.task_offset, h.entry_expert,
                                  h.entry_token, h.entry_orig, h.entry_weight, stream, err)) {
                std::fprintf(stderr, "hybrid_plan_init T=%d failed: %s\n", T, err.c_str());
                return 1;
            }
            std::printf("  Hybrid T=%2d plan: hot_routes=%d hot_unique=%d cold_routes=%d cold_tasks=%d cold_unique=%d\n",
                        T, h.hot_routes, h.hot_unique, h.cold_routes, h.cold_tasks, h.cold_unique);
            hyb[T] = std::move(h);
        }
        GpuMoeContext ctx_hot;
        if (!gpu_moe_init(ctx_hot, model, hot_experts, stream, err)) {
            std::fprintf(stderr, "gpu_moe_init(hot) failed: %s\n", err.c_str());
            return 1;
        }
        BENCH_CUDA_TRY(cudaStreamSynchronize(stream));

        // ------------------------------------------------------------------
        // CPU cold-expert engine
        // ------------------------------------------------------------------
        ColdExpertEngine* engine = nullptr;
        if (!cold_engine_init(engine, model, true, err)) {
            std::fprintf(stderr, "cold_engine_init failed: %s\n", err.c_str());
            return 1;
        }
        ColdDoorbell* ring_host = cold_engine_doorbell_host(engine);
        ColdDoorbell* ring_dev = cold_engine_doorbell_dev(engine);
        (void)ring_host;

        // Oracle expert 0 for CPU kernel parity (tokens 0..7).
        OracleExpert oe0;
        oe0.init(model, 0);
        std::vector<std::vector<double>> oe0_out(8, std::vector<double>(2048));
        for (int t = 0; t < 8; ++t) {
            std::vector<float> xr(x.begin() + size_t(t) * 2048, x.begin() + size_t(t + 1) * 2048);
            oe0.forward(xr.data(), 1, oe0_out[t].data());
        }

        cold_engine_arm(engine);
        std::map<int, CpuParity> cpu_par;
        bool cpu_det_direct = false, cpu_det_int8 = false;
        std::map<int, std::map<int, CpuBench>> cpu_bench[2];  // [mode][T][E]
        for (int mode = 0; mode < 2; ++mode) {
            const int cmode = mode == 0 ? kColdModeDirectExl3 : kColdModeInt8Vnni;
            for (int T : {1, 8}) {
                // Parity on expert 0, tokens 0..T-1.
                std::vector<int> off = {0, T}, ee(T, 0), et(T), eo(T);
                std::vector<float> ew(T, 1.0f);
                for (int t = 0; t < T; ++t) { et[t] = t; eo[t] = t; }
                cold_engine_run_host(engine, x.data(), T, off, ee, et, eo, ew, cmode);
                std::vector<float> got(size_t(T) * 2048);
                std::memcpy(got.data(), cold_engine_partial_host(engine), got.size() * 4);
                std::vector<double> ref(size_t(T) * 2048);
                for (int t = 0; t < T; ++t)
                    std::memcpy(ref.data() + size_t(t) * 2048, oe0_out[t].data(), 2048 * sizeof(double));
                Parity p = compare_f64_f32(ref.data(), got.data(), ref.size());
                if (T == 1) cpu_par[mode].t1 = p;
                else cpu_par[mode].t8 = p;
                std::printf("  CPU %s T=%d parity vs FP64 oracle: relL2=%.4g maxabs=%.4g cos=%.9f\n",
                            mode == 0 ? "EXL3 " : "INT8 ", T, p.rel_l2, p.max_abs, p.cos);
            }
            // Determinism: E=4, T=8 twice (different worker scheduling order possible).
            {
                const int T = 8, E = 4;
                std::vector<int> off = {0}, ee, et, eo;
                std::vector<float> ew;
                for (int e = 0; e < E; ++e) {
                    for (int t = 0; t < T; ++t) {
                        ee.push_back(e);
                        et.push_back(t);
                        eo.push_back(e * 8 + t);
                        ew.push_back(1.0f);
                    }
                    off.push_back(int(ee.size()));
                }
                cold_engine_run_host(engine, x.data(), T, off, ee, et, eo, ew, cmode);
                std::vector<float> a(size_t(E) * 8 * 2048);
                std::memcpy(a.data(), cold_engine_partial_host(engine), a.size() * 4);
                cold_engine_run_host(engine, x.data(), T, off, ee, et, eo, ew, cmode);
                std::vector<float> b(size_t(E) * 8 * 2048);
                std::memcpy(b.data(), cold_engine_partial_host(engine), b.size() * 4);
                const bool det = bits_equal(a.data(), b.data(), a.size());
                if (mode == 0) cpu_det_direct = det;
                else cpu_det_int8 = det;
            }
            for (int T : {1, 8}) {
                cold_engine_set_x_host(engine, x.data(), T);
                for (int E : {1, 2, 4}) {
                    std::vector<int> off = {0}, ee, et, eo;
                    std::vector<float> ew;
                    for (int e = 0; e < E; ++e) {
                        for (int t = 0; t < T; ++t) {
                            ee.push_back(e);
                            et.push_back(t);
                            eo.push_back(e * 8 + t);
                            ew.push_back(1.0f);
                        }
                        off.push_back(int(ee.size()));
                    }
                    const int n_tasks = int(off.size()) - 1;
                    // Cold-expert rotation: mutate expert ids every call so the
                    // 100-iteration working set exceeds L3 (24 MB) and streams from DDR4.
                    int rot_iter = 0;
                    Stat st = time_cpu(warmup, iters, [&] {
                        for (int e = 0; e < E; ++e) {
                            const int ex_id = (rot_iter * E + e) & 255;
                            for (int t = 0; t < T; ++t) ee[e * T + t] = ex_id;
                        }
                        ++rot_iter;
                        cold_engine_submit_host(engine, off, ee, et, eo, ew, cmode);
                        cold_engine_wait_done(engine, n_tasks);
                    });
                    CpuBench cb;
                    cb.E = E;
                    cb.T = T;
                    cb.st = st;
                    const double bytes = double(E) * (mode == 0 ? kDirectBytes : kInt8Bytes);
                    cb.eff_gbs = bytes / (st.mean_us * 1e-6) / 1e9;
                    cpu_bench[mode][T][E] = cb;
                    std::printf("  CPU-only %s T=%d E=%d: %8.2f us  %5.2f GB/s (%d.%d%% DDR4)\n",
                                mode == 0 ? "EXL3" : "INT8", T, E, st.mean_us, cb.eff_gbs,
                                int(cb.eff_gbs / kDramPeakGbs * 100),
                                int(std::fmod(cb.eff_gbs / kDramPeakGbs * 1000.0, 10.0)));
                }
            }
        }

        // ------------------------------------------------------------------
        // Hybrid overlapped benchmark + parity vs GPU-all reference
        // ------------------------------------------------------------------
        auto launch_hybrid = [&](HybridCase& h, HybridColdPlan& plan) {
            std::string e2;
            if (!hybrid_signal_launch(ring_dev, plan, d_x, stream, e2))
                throw std::runtime_error(e2);
            gpu_moe_launch_compute(ctx_hot, h.hot_sched, d_x, stream);
            if (!hybrid_wait_launch(ring_dev, plan.n_tasks, stream, e2))
                throw std::runtime_error(e2);
            gpu_moe_combine_launch(gpu_moe_partial_dev(ctx_hot), cold_engine_partial_dev(engine),
                                   h.d_is_host, h.T, d_out, stream);
        };

        for (int T : {1, 8, 16}) {
            HybridCase& h = hyb[T];
            // Reference = same hybrid routing executed entirely on GPU (ctx_all).
            gpu_moe_upload_schedule(ctx_all, h.full_sched, stream);
            gpu_moe_launch(ctx_all, h.full_sched, d_x, d_out, nullptr, nullptr, stream);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            std::vector<float> ref_gpu(size_t(T) * 2048);
            BENCH_CUDA_TRY(cudaMemcpy(ref_gpu.data(), d_out, ref_gpu.size() * 4, cudaMemcpyDeviceToHost));

            gpu_moe_upload_schedule(ctx_hot, h.hot_sched, stream);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));

            // Direct parity + determinism.
            h.plan.mode = kColdModeDirectExl3;
            launch_hybrid(h, h.plan);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            std::vector<float> got1(size_t(T) * 2048), got2(size_t(T) * 2048);
            BENCH_CUDA_TRY(cudaMemcpy(got1.data(), d_out, got1.size() * 4, cudaMemcpyDeviceToHost));
            h.par_direct = compare_f64_f32(std::vector<double>(ref_gpu.begin(), ref_gpu.end()).data(),
                                           got1.data(), got1.size());
            launch_hybrid(h, h.plan);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            BENCH_CUDA_TRY(cudaMemcpy(got2.data(), d_out, got2.size() * 4, cudaMemcpyDeviceToHost));
            h.det_direct = bits_equal(got1.data(), got2.data(), got1.size());

            // INT8 parity + determinism.
            h.plan.mode = kColdModeInt8Vnni;
            launch_hybrid(h, h.plan);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            BENCH_CUDA_TRY(cudaMemcpy(got1.data(), d_out, got1.size() * 4, cudaMemcpyDeviceToHost));
            h.par_int8 = compare_f64_f32(std::vector<double>(ref_gpu.begin(), ref_gpu.end()).data(),
                                         got1.data(), got1.size());
            launch_hybrid(h, h.plan);
            BENCH_CUDA_TRY(cudaStreamSynchronize(stream));
            BENCH_CUDA_TRY(cudaMemcpy(got2.data(), d_out, got2.size() * 4, cudaMemcpyDeviceToHost));
            h.det_int8 = bits_equal(got1.data(), got2.data(), got1.size());

            // Hot GPU-only compute (no doorbell / combine).
            h.hot_gpu_us = time_gpu(warmup, iters, stream, [&] {
                gpu_moe_launch_compute(ctx_hot, h.hot_sched, d_x, stream);
            }).mean_us;
            // Cold CPU-only for the same hybrid task list.
            cold_engine_set_x_host(engine, x.data(), T);
            const int n_cold_tasks = h.plan.n_tasks;
            auto cpu_cold = [&](int cmode) {
                Stat st = time_cpu(warmup, iters, [&] {
                    cold_engine_submit_host(engine, h.task_offset, h.entry_expert, h.entry_token,
                                            h.entry_orig, h.entry_weight, cmode);
                    cold_engine_wait_done(engine, n_cold_tasks);
                });
                return st.mean_us;
            };
            h.cpu_cold_direct_us = cpu_cold(kColdModeDirectExl3);
            h.cpu_cold_int8_us = cpu_cold(kColdModeInt8Vnni);

            // Overlapped hybrid timings.
            h.plan.mode = kColdModeDirectExl3;
            h.hyb_direct_us = time_gpu(warmup, iters, stream, [&] { launch_hybrid(h, h.plan); }).mean_us;
            h.plan.mode = kColdModeInt8Vnni;
            h.hyb_int8_us = time_gpu(warmup, iters, stream, [&] { launch_hybrid(h, h.plan); }).mean_us;
            const double hot_bytes = double(h.hot_unique) * kExpertBytes;
            const double cold_direct_bytes = double(h.cold_unique) * kDirectBytes;
            const double cold_int8_bytes = double(h.cold_unique) * kInt8Bytes;
            h.hyb_direct_gbs = (hot_bytes + cold_direct_bytes) / (h.hyb_direct_us * 1e-6) / 1e9;
            h.hyb_int8_gbs = (hot_bytes + cold_int8_bytes) / (h.hyb_int8_us * 1e-6) / 1e9;
            std::printf("  Hybrid T=%2d: total direct=%.1f us (%.1f GB/s) int8=%.1f us (%.1f GB/s) "
                        "hot_gpu=%.1f cold_cpu_dir=%.1f cold_cpu_i8=%.1f par_dir=%.3g det=%d/%d\n",
                        T, h.hyb_direct_us, h.hyb_direct_gbs, h.hyb_int8_us, h.hyb_int8_gbs,
                        h.hot_gpu_us, h.cpu_cold_direct_us, h.cpu_cold_int8_us,
                        h.par_direct.rel_l2, h.det_direct ? 1 : 0, h.det_int8 ? 1 : 0);
        }

        // ------------------------------------------------------------------
        // Merge kernel / wait kernel / doorbell round-trip overheads
        // ------------------------------------------------------------------
        double merge_us[3] = {0, 0, 0}, wait_us[3] = {0, 0, 0};
        const int Ts3[3] = {1, 8, 16};
        for (int ti = 0; ti < 3; ++ti) {
            const int T = Ts3[ti];
            HybridCase& h = hyb[T];
            merge_us[ti] = time_gpu(warmup, iters, stream, [&] {
                gpu_moe_combine_launch(gpu_moe_partial_dev(ctx_hot),
                                       cold_engine_partial_dev(engine), h.d_is_host, T, d_out, stream);
            }).mean_us;
            wait_us[ti] = time_gpu(warmup, iters, stream, [&] {
                std::string e2;
                hybrid_wait_launch(ring_dev, h.plan.n_tasks, stream, e2);
            }).mean_us;
        }
        cold_engine_disarm(engine);

        // Standalone GPU<->CPU<->GPU ping-pong round-trip (workers parked).
        ColdPing *ping_host = nullptr, *ping_dev = nullptr;
        if (!cold_ping_init(&ping_host, &ping_dev, err)) {
            std::fprintf(stderr, "cold_ping_init failed: %s\n", err.c_str());
            return 1;
        }
        const int kPingIters = 200;
        const uint32_t base_seq = std::atomic_ref<uint32_t>(ping_host->req).load(std::memory_order_acquire);
        cudaEvent_t pe0, pe1;
        BENCH_CUDA_TRY(cudaEventCreate(&pe0));
        BENCH_CUDA_TRY(cudaEventCreate(&pe1));
        BENCH_CUDA_TRY(cudaEventRecord(pe0, stream));
        if (!hybrid_ping_launch(ping_dev, base_seq, kPingIters, stream, err)) {
            std::fprintf(stderr, "hybrid_ping_launch failed: %s\n", err.c_str());
            return 1;
        }
        uint32_t echoed = base_seq;
        while (echoed < base_seq + uint32_t(kPingIters)) {
            const uint32_t r = std::atomic_ref<uint32_t>(ping_host->req).load(std::memory_order_acquire);
            if (r > echoed) {
                volatile uint32_t pl = ping_host->payload;
                (void)pl;
                echoed = r;
                std::atomic_ref<uint32_t>(ping_host->ack).store(r, std::memory_order_release);
            } else {
                _mm_pause();
            }
        }
        BENCH_CUDA_TRY(cudaEventRecord(pe1, stream));
        BENCH_CUDA_TRY(cudaEventSynchronize(pe1));
        float pms = 0;
        BENCH_CUDA_TRY(cudaEventElapsedTime(&pms, pe0, pe1));
        const double rtt_us = double(pms) * 1000.0 / double(kPingIters);
        BENCH_CUDA_TRY(cudaEventDestroy(pe0));
        BENCH_CUDA_TRY(cudaEventDestroy(pe1));
        cold_ping_free(ping_host);

        // Signal-kernel-only overhead per T (workers parked; ring advances ignored).
        double signal_us[3] = {0, 0, 0};
        for (int ti = 0; ti < 3; ++ti) {
            const int T = Ts3[ti];
            HybridCase& h = hyb[T];
            h.plan.mode = kColdModeDirectExl3;
            signal_us[ti] = time_gpu(warmup, iters, stream, [&] {
                std::string e2;
                hybrid_signal_launch(ring_dev, h.plan, d_x, stream, e2);
            }).mean_us;
        }
        std::printf("  Doorbell: roundtrip=%.2f us signal(T1/8/16)=%.2f/%.2f/%.2f us "
                    "merge(T1/8/16)=%.2f/%.2f/%.2f us wait=%.2f/%.2f/%.2f us\n",
                    rtt_us, signal_us[0], signal_us[1], signal_us[2],
                    merge_us[0], merge_us[1], merge_us[2],
                    wait_us[0], wait_us[1], wait_us[2]);

        // Projections [P] (explicitly marked as projections in JSON/report).
        double proj_gpu[3] = {0, 0, 0}, proj_hyb[3] = {0, 0, 0}, proj_hyb_i8[3] = {0, 0, 0};
        for (int idx = 0; idx < 3; ++idx) {
            const int T = Ts3[idx];
            proj_gpu[idx] = 40.0 * (moe_res[T].gpu.mean_us + hc_res_map[T].gpu.mean_us) / 1000.0;
            proj_hyb[idx] = 40.0 * (hyb[T].hyb_direct_us + hc_res_map[T].gpu.mean_us) / 1000.0;
            proj_hyb_i8[idx] = 40.0 * (hyb[T].hyb_int8_us + hc_res_map[T].gpu.mean_us) / 1000.0;
        }
        std::printf("  Projected 40-layer MoE+HC [P]: GPU-only T1/8/16 = %.2f/%.2f/%.2f ms; "
                    "Hybrid-direct = %.2f/%.2f/%.2f ms; Hybrid-INT8 = %.2f/%.2f/%.2f ms "
                    "(hist. reference baseline 23.9-28.6 ms/round)\n",
                    proj_gpu[0], proj_gpu[1], proj_gpu[2], proj_hyb[0], proj_hyb[1], proj_hyb[2],
                    proj_hyb_i8[0], proj_hyb_i8[1], proj_hyb_i8[2]);

        // ------------------------------------------------------------------
        // JSON output
        // ------------------------------------------------------------------
        std::filesystem::path jp(json_path);
        if (jp.has_parent_path()) std::filesystem::create_directories(jp.parent_path());
        std::ostringstream o;
        char host[256] = {0};
        gethostname(host, sizeof(host) - 1);
        o << "{\n";
        o << "  \"engine\": \"CitrusMaxima\",\n";
        o << "  \"milestone\": \"P1-Part3\",\n";
        o << "  \"environment\": {\n";
        o << "    \"hostname\": \"" << host << "\",\n";
        o << "    \"cpu_model\": \"" << cpu_model_name() << "\",\n";
        o << "    \"cpu_no_turbo\": " << read_int_file("/sys/devices/system/cpu/intel_pstate/no_turbo") << ",\n";
        o << "    \"cpu_governor\": \"" << read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") << "\",\n";
        o << "    \"worker_physical_cores\": [1,2,3,4,5,6,7],\n";
        o << "    \"main_thread_core\": 0,\n";
        o << "    \"cpu_only_cold_expert_rotation\": true,\n";
        o << "    \"cpu_only_note\": \"CPU-only benchmark cycles distinct expert ids each iteration so working set exceeds L3 (24 MB) and streams from DDR4; hybrid repeats its routed cold set (may cache in L3).\",\n";
        o << "    \"gpu_name\": \"" << prop.name << "\",\n";
        o << "    \"gpu_sm\": \"sm_" << prop.major << prop.minor << "\",\n";
        o << "    \"gpu_sms\": " << prop.multiProcessorCount << ",\n";
        o << "    \"cuda_driver_version\": " << drv_ver << ",\n";
        o << "    \"cuda_runtime_version\": " << rt_ver << ",\n";
        o << "    \"vram_peak_gbs\": " << kVramPeakGbs << ",\n";
        o << "    \"dram_peak_gbs\": " << kDramPeakGbs << ",\n";
        o << "    \"iters\": " << iters << ", \"warmup\": " << warmup << "\n";
        o << "  },\n";
        o << "  \"validation\": {\n";
        o << "    \"mul1_codebook_mismatches_gpu\": " << mism_gpu << ",\n";
        o << "    \"mul1_codebook_mismatches_cpu_avx512\": " << mism_cpu << ",\n";
        o << "    \"int8_weight_quant\": \"per-128-block symmetric fp16 scale\",\n";
        o << "    \"int8_activation_quant\": \"per-128-block symmetric fp32 scale + offset-128 block rowsum compensation\",\n";
        o << "    \"int8_bytes_per_expert\": " << jnum(kInt8Bytes) << ",\n";
        o << "    \"cpu_exl3_det_2x_E4_T8\": " << (cpu_det_direct ? "true" : "false") << ",\n";
        o << "    \"cpu_int8_det_2x_E4_T8\": " << (cpu_det_int8 ? "true" : "false") << "\n";
        o << "  },\n";
        o << "  \"raw_gddr6\": {\"bytes\":" << jnum(raw_bw.bytes)
          << ",\"blocks\":" << raw_bw.blocks << ",\"threads\":" << raw_bw.threads
          << ",\"time\":" << jstat(raw_bw.st)
          << ",\"gbs\":" << jnum(raw_bw.gbs)
          << ",\"pct_theoretical_448\":" << jnum(100.0 * raw_bw.gbs / kVramPeakGbs) << "},\n";
        o << "  \"p1b_probe\": {\n";
        for (int i = 0; i < 3; ++i) {
            const int T = (i == 0 ? 1 : (i == 1 ? 8 : 16));
            const ProbeRes& pr = probe[T];
            o << "    \"T" << T << "\": {"
              << "\"rotation_us\":" << jnum(pr.rotate_us)
              << ",\"gate_full_us\":" << jnum(pr.gate_full_us)
              << ",\"gate_load_only_us\":" << jnum(pr.gate_load_us)
              << ",\"gate_decode_only_us\":" << jnum(pr.gate_dec_us)
              << ",\"gate_epilogue_us\":" << jnum(pr.gate_epi_us)
              << ",\"down_full_us\":" << jnum(pr.down_full_us)
              << ",\"down_load_only_us\":" << jnum(pr.down_load_us)
              << ",\"down_decode_only_us\":" << jnum(pr.down_dec_us)
              << ",\"down_epilogue_us\":" << jnum(pr.down_epi_us)
              << ",\"compute_full_us\":" << jnum(pr.compute_us)
              << ",\"combine_us\":" << jnum(pr.combine_us)
              << ",\"gate_load_gbs\":" << jnum(pr.gate_bytes / (pr.gate_load_us * 1e-6) / 1e9)
              << ",\"gate_full_gbs\":" << jnum(pr.gate_bytes / (pr.gate_full_us * 1e-6) / 1e9)
              << ",\"down_load_gbs\":" << jnum(pr.down_bytes / (pr.down_load_us * 1e-6) / 1e9)
              << ",\"down_full_gbs\":" << jnum(pr.down_bytes / (pr.down_full_us * 1e-6) / 1e9)
              << "}" << (i < 2 ? "," : "") << "\n";
        }
        o << "  },\n";
        o << "  \"gpu_moe\": {\n";
        for (int i = 0; i < 3; ++i) {
            const int T = (i == 0 ? 1 : (i == 1 ? 8 : 16));
            const MoeResult& r = moe_res[T];
            o << "    \"T" << T << "\": {\"unique_experts\":" << r.unique
              << ",\"routes\":" << r.routes << ",\"time\":" << jstat(r.gpu)
              << ",\"eff_gbs\":" << jnum(r.eff_gbs)
              << ",\"pct_vram\":" << jnum(100.0 * r.eff_gbs / kVramPeakGbs)
              << ",\"parity\":" << jpar(r.parity)
              << ",\"det_2x\":" << (r.det ? "true" : "false") << "}"
              << (i < 2 ? "," : "") << "\n";
        }
        o << "  },\n";
        o << "  \"fused_hc\": {\n";
        for (int i = 0; i < 3; ++i) {
            const int T = (i == 0 ? 1 : (i == 1 ? 8 : 16));
            const HcResult& r = hc_res_map[T];
            o << "    \"T" << T << "\": {\"time\":" << jstat(r.gpu)
              << ",\"eff_gbs\":" << jnum(r.eff_gbs)
              << ",\"pct_vram\":" << jnum(100.0 * r.eff_gbs / kVramPeakGbs)
              << ",\"parity_mixed\":" << jpar(r.par_mixed)
              << ",\"parity_res_new\":" << jpar(r.par_resnew)
              << ",\"det_2x\":" << (r.det ? "true" : "false") << "}"
              << (i < 2 ? "," : "") << "\n";
        }
        o << "  },\n";
        o << "  \"cpu_only\": {\n";
        const char* mode_names[2] = {"direct_exl3", "int8_vnni"};
        for (int mode = 0; mode < 2; ++mode) {
            o << "    \"" << mode_names[mode] << "\": {\n";
            o << "      \"parity_expert0_T1\":" << jpar(cpu_par[mode].t1) << ",\n";
            o << "      \"parity_expert0_T8\":" << jpar(cpu_par[mode].t8) << ",\n";
            o << "      \"bytes_per_expert\":" << jnum(mode == 0 ? kDirectBytes : kInt8Bytes) << ",\n";
            o << "      \"cases\": {\n";
            int cnt = 0;
            for (int T : {1, 8}) {
                for (int E : {1, 2, 4}) {
                    const CpuBench& cb = cpu_bench[mode][T][E];
                    o << "        \"T" << T << "_E" << E << "\": {\"time\":" << jstat(cb.st)
                      << ",\"eff_gbs\":" << jnum(cb.eff_gbs)
                      << ",\"pct_dram\":" << jnum(100.0 * cb.eff_gbs / kDramPeakGbs) << "}"
                      << (++cnt < 6 ? "," : "") << "\n";
                }
            }
            o << "      }\n";
            o << "    }" << (mode == 0 ? "," : "") << "\n";
        }
        o << "  },\n";
        o << "  \"hybrid\": {\n";
        for (int i = 0; i < 3; ++i) {
            const int T = (i == 0 ? 1 : (i == 1 ? 8 : 16));
            const HybridCase& h = hyb.at(T);
            o << "    \"T" << T << "\": {\"hot_routes\":" << h.hot_routes
              << ",\"cold_routes\":" << h.cold_routes << ",\"cold_tasks\":" << h.cold_tasks
              << ",\"hot_unique\":" << h.hot_unique << ",\"cold_unique\":" << h.cold_unique
              << ",\"total_us\":" << jnum(h.hyb_direct_us) << ",\"eff_gbs\":" << jnum(h.hyb_direct_gbs)
              << ",\"hot_gpu_us\":" << jnum(h.hot_gpu_us)
              << ",\"cpu_cold_direct_us\":" << jnum(h.cpu_cold_direct_us)
              << ",\"total_int8_us\":" << jnum(h.hyb_int8_us) << ",\"eff_gbs_int8\":" << jnum(h.hyb_int8_gbs)
              << ",\"cpu_cold_int8_us\":" << jnum(h.cpu_cold_int8_us)
              << ",\"merge_kernel_us\":" << jnum(merge_us[i])
              << ",\"parity_vs_gpu_all\":" << jpar(h.par_direct)
              << ",\"parity_int8_vs_gpu_all\":" << jpar(h.par_int8)
              << ",\"det_2x_direct\":" << (h.det_direct ? "true" : "false")
              << ",\"det_2x_int8\":" << (h.det_int8 ? "true" : "false") << "}"
              << (i < 2 ? "," : "") << "\n";
        }
        o << "  },\n";
        o << "  \"doorbell\": {\"roundtrip_us\":" << jnum(rtt_us)
          << ",\"signal_kernel_us\":{\"T1\":" << jnum(signal_us[0]) << ",\"T8\":" << jnum(signal_us[1])
          << ",\"T16\":" << jnum(signal_us[2]) << "}"
          << ",\"wait_kernel_us\":{\"T1\":" << jnum(wait_us[0]) << ",\"T8\":" << jnum(wait_us[1])
          << ",\"T16\":" << jnum(wait_us[2]) << "}"
          << ",\"merge_kernel_us\":{\"T1\":" << jnum(merge_us[0]) << ",\"T8\":" << jnum(merge_us[1])
          << ",\"T16\":" << jnum(merge_us[2]) << "}},\n";
        o << "  \"projections_40layer\": {\n";
        o << "    \"note\": \"[P] projection = 40 * (measured per-layer MoE + measured per-layer HC); "
             "external reference baseline 23.9-28.6 ms/round\",\n";
        o << "    \"gpu_only_ms\": {\"T1\":" << jnum(proj_gpu[0]) << ",\"T8\":" << jnum(proj_gpu[1])
          << ",\"T16\":" << jnum(proj_gpu[2]) << "},\n";
        o << "    \"hybrid_direct_ms\": {\"T1\":" << jnum(proj_hyb[0]) << ",\"T8\":" << jnum(proj_hyb[1])
          << ",\"T16\":" << jnum(proj_hyb[2]) << "},\n";
        o << "    \"hybrid_int8_ms\": {\"T1\":" << jnum(proj_hyb_i8[0]) << ",\"T8\":" << jnum(proj_hyb_i8[1])
          << ",\"T16\":" << jnum(proj_hyb_i8[2]) << "},\n";
        o << "    \"reference_ms_per_round\": [23.9, 28.6]\n";
        o << "  }\n";
        o << "}\n";
        std::ofstream fout(json_path);
        if (!fout) {
            std::fprintf(stderr, "cannot write %s\n", json_path.c_str());
            return 1;
        }
        fout << o.str();
        fout.close();
        std::printf("Wrote %s\n", json_path.c_str());

        // Cleanup.
        for (int T : {1, 8, 16}) {
            hybrid_plan_free(hyb[T].plan);
            cudaFree(hyb[T].d_is_host);
        }
        cold_engine_free(engine);
        hc_gpu_free(hc_ctx);
        gpu_moe_free(ctx_hot);
        gpu_moe_free(ctx_all);
        cudaFree(d_hc_inj); cudaFree(d_hc_xn); cudaFree(d_hc_rn);
        cudaFree(d_hc_mixed); cudaFree(d_hc_block); cudaFree(d_hc_res);
        cudaFree(d_x); cudaFree(d_out); cudaFree(d_out2);
        cudaStreamDestroy(stream);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "bench_p1_micro fatal: %s\n", ex.what());
        return 1;
    }
}
