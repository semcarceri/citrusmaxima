// GPU test / micro-benchmark for the Muse Glimmer 1.5 30B DFlash-2 drafter
// (src/mg/mg_dflash.{h,cu}). Ready to wire into CMake as `citrus_mg_dflash_test`
// and run on an idle sm_86 GPU once M2D/M3 integration completes.
//
// Usage:
//   citrus_mg_dflash_test [--gguf PATH] [--main-gguf PATH]
//                         [--context-rows N] [--bench-iters N]
//                         [--window-test]
//
//   --gguf       dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
//                (default: $MG_DFLASH_GGUF or models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/...)
//   --main-gguf  Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
//                (default: $MG_MAIN_GGUF or models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/...)
//   --context-rows  number of synthetic context rows committed before drafting
//                   (default 48; context ring holds up to 2048 rows)
//   --bench-iters   draft_step_host timing iterations (default 10)
//   --window-test   additionally commit 2100 context rows to exercise the
//                   2048-token sliding window and ring wrap
//
// This test never modifies model files and runs only on the requested GPU.

#include "mg/mg_dflash.h"
#include "mg/mg_loader.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kH = 6656;
constexpr int kFcIn = 33280;
constexpr int kVocab = 202048;

int g_checks = 0;
int g_fail = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

std::string env_or(const char* env, const std::string& def) {
    const char* e = std::getenv(env);
    return (e && *e) ? std::string(e) : def;
}

bool cuda_ok(const char* where) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::printf("CUDA error at %s: %s\n", where, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// Minimal test-only IQ4_XS SoA head repack matching the main engine layout:
// 64-row x 256-K tiles (8,704 B): [64 u32 d2][64 u32 sl][64 x 128 B qs].
__global__ void test_head_soa_repack_kernel(const uint8_t* __restrict__ src, int64_t N, int64_t nb,
                                            uint8_t* __restrict__ dst) {
    const int64_t rt = int64_t(blockIdx.x);
    const int64_t c = int64_t(blockIdx.y);
    const int64_t row0 = rt * 64;
    uint8_t* tile = dst + (rt * nb + c) * 8704;
    const int tid = int(threadIdx.x);
    for (int i = tid; i < 64; i += 256) {
        const int64_t row = row0 + i;
        uint32_t d2 = 0, sl = 0;
        if (row < N) {
            const uint8_t* blk = src + uint64_t(row) * uint64_t(nb) * 136 + uint64_t(c) * 136;
            memcpy(&d2, blk, 4);
            memcpy(&sl, blk + 4, 4);
        }
        memcpy(tile + i * 4, &d2, 4);
        memcpy(tile + 256 + i * 4, &sl, 4);
    }
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        const int r = idx >> 4;
        const int q = idx & 15;
        const int64_t row = row0 + r;
        uint64_t v = 0;
        if (row < N) {
            const uint8_t* blk = src + uint64_t(row) * uint64_t(nb) * 136 + uint64_t(c) * 136;
            memcpy(&v, blk + 8 + q * 8, 8);
        }
        memcpy(tile + 512 + r * 128 + q * 8, &v, 8);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string base_dir = "models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs";
    std::string dflash_path =
        env_or("MG_DFLASH_GGUF", base_dir + "/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf");
    std::string main_path =
        env_or("MG_MAIN_GGUF", base_dir + "/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf");
    int context_rows = 48;
    int bench_iters = 10;
    bool window_test = false;
    bool bench_commit = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--gguf") dflash_path = next();
        else if (a == "--main-gguf") main_path = next();
        else if (a == "--context-rows") context_rows = std::atoi(next().c_str());
        else if (a == "--bench-iters") bench_iters = std::atoi(next().c_str());
        else if (a == "--window-test") window_test = true;
        else if (a == "--bench-commit") bench_commit = true;
        else if (a == "-h" || a == "--help") {
            std::printf("usage: %s [--gguf PATH] [--main-gguf PATH] [--context-rows N] "
                        "[--bench-iters N] [--window-test]\n",
                        argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (context_rows < 1) context_rows = 1;
    if (context_rows > 2047) context_rows = 2047;
    if (bench_iters < 1) bench_iters = 1;

    std::string err;
    mg::MgGgufFile main_gguf;
    if (!main_gguf.open(main_path, err)) {
        std::fprintf(stderr, "open main GGUF failed: %s\n", err.c_str());
        return 2;
    }
    const mg::MgTensor* embed = main_gguf.find("token_embd.weight");
    const mg::MgTensor* outw = main_gguf.find("output.weight");
    if (!embed || embed->type != mg::T_BF16 || embed->ne0() != kH ||
        embed->ne1() != uint64_t(kVocab)) {
        std::fprintf(stderr, "main GGUF token_embd.weight must be BF16 [6656,202048]\n");
        return 2;
    }
    if (!outw || outw->type != mg::T_IQ4_XS || outw->ne0() != kH ||
        outw->ne1() != uint64_t(kVocab)) {
        std::fprintf(stderr, "main GGUF output.weight must be IQ4_XS [6656,202048]\n");
        return 2;
    }
    const uint16_t* embed_host = reinterpret_cast<const uint16_t*>(embed->data);

    // ---- load drafter ----
    mg::df::MgDFlashEngine eng;
    if (!eng.load(dflash_path, err)) {
        std::fprintf(stderr, "dflash load failed: %s\n", err.c_str());
        return 1;
    }
    const mg::df::MgDFlashInfo info = eng.info();
    check(info.layers == 5, "info.layers == 5");
    check(info.hidden == kH, "info.hidden == 6656");
    check(info.ffn == 19968, "info.ffn == 19968");
    check(info.q_heads == 32 && info.kv_heads == 8, "info heads 32/8");
    check(info.head_dim == 128 && info.block_size == 16, "info head_dim/block_size");
    check(info.conv_kernel == 2 && info.conv_group == 16 && info.conv_proj_rows == 1664,
          "info conv geometry");
    check(info.selector_rank == 256 && info.selector_top_k == 16, "info selector geometry");
    check(info.swa_window == 2048 && info.mask_token_id == 201818, "info window/mask");
    check(!info.causal, "info.causal == false (bidirectional)");
    check(info.target_layers[0] == 1 && info.target_layers[1] == 13 &&
              info.target_layers[2] == 25 && info.target_layers[3] == 37 &&
              info.target_layers[4] == 49,
          "target_layers 0-indexed [1,13,25,37,49]");
    check(info.tensor_count == 81 && info.kv_count == 44, "81 tensors / 44 KV");
    check(info.gpu_weight_bytes == 1664005120ull, "GPU weight bytes 1,664,005,120");
    check(info.selector_host_bytes == 206897152ull, "selector host bytes 206,897,152");
    std::printf("dflash loaded: gpu_w=%.3f GB host_cb=%.3f GB load=%.3f s\n",
                double(info.gpu_weight_bytes) / 1e9, double(info.selector_host_bytes) / 1e9,
                info.load_s);

    // ---- build shared head SoA from main output.weight on GPU ----
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "cudaStreamCreate failed\n");
        return 1;
    }
    const size_t raw_head_bytes = size_t(outw->nbytes);
    const size_t soa_head_bytes = size_t(kVocab) * size_t(kH) / 256 * 136;
    uint8_t* d_raw = nullptr;
    uint8_t* d_soa = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_raw), raw_head_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&d_soa), soa_head_bytes) != cudaSuccess) {
        std::fprintf(stderr, "head scratch alloc failed\n");
        return 1;
    }
    if (cudaMemcpyAsync(d_raw, outw->data, raw_head_bytes, cudaMemcpyHostToDevice, stream) !=
        cudaSuccess) {
        std::fprintf(stderr, "head upload failed\n");
        return 1;
    }
    {
        const int nb = kH / 256;
        const int row_tiles = kVocab / 64;
        dim3 grid(row_tiles, nb);
        test_head_soa_repack_kernel<<<grid, 256, 0, stream>>>(d_raw, kVocab, nb, d_soa);
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess || !cuda_ok("head repack")) {
        std::fprintf(stderr, "head repack failed\n");
        return 1;
    }
    cudaFree(d_raw);
    d_raw = nullptr;

    // ---- attach shared embed + head ----
    if (!eng.attach_shared_embed_and_head(embed_host, d_soa, kVocab, kH, stream, err)) {
        std::fprintf(stderr, "attach failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("attached shared embed+head: screen=%.3f GB attach=%.3f s\n",
                double(eng.info().gpu_screen_bytes) / 1e9, eng.info().attach_s);
    check(eng.info().gpu_screen_bytes > 168000000ull &&
              eng.info().gpu_screen_bytes < 170000000ull,
          "sign screen size ~168 MB");

    // ---- capture CUDA graph ----
    const bool cap = eng.capture_graph(stream, err);
    check(cap, "capture_graph succeeded");
    if (!cap) std::fprintf(stderr, "capture failed: %s\n", err.c_str());
    check(eng.graph_captured(), "graph_captured() true");

    if (!eng.reset_context(stream, err) || cudaStreamSynchronize(stream) != cudaSuccess) {
        std::fprintf(stderr, "reset_context failed: %s\n", err.c_str());
        return 1;
    }

    // ---- synthetic context rows [0, nctx) ----
    auto commit_range = [&](int pos0, int rows) -> bool {
        constexpr int kChunk = 16;
        std::vector<float> hrib(size_t(kChunk) * kFcIn);
        float* d_buf = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_buf), hrib.size() * sizeof(float)) !=
            cudaSuccess) {
            return false;
        }
        bool ok = true;
        for (int r0 = 0; r0 < rows && ok; r0 += kChunk) {
            const int n = std::min(kChunk, rows - r0);
            for (int t = 0; t < n; ++t) {
                const int pos = pos0 + r0 + t;
                float* row = hrib.data() + size_t(t) * kFcIn;
                for (int k = 0; k < kFcIn; ++k) {
                    const float phase = 0.0007f * float(k + 31 * pos);
                    row[k] = 0.25f * std::sin(phase) + 0.05f * std::cos(0.011f * float(k % 61));
                }
            }
            if (cudaMemcpyAsync(d_buf, hrib.data(), size_t(n) * kFcIn * sizeof(float),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                ok = false;
                break;
            }
            if (!eng.commit_target_hidden(d_buf, n, pos0 + r0, stream, err)) {
                std::printf("commit failed at pos %d: %s\n", pos0 + r0, err.c_str());
                ok = false;
                break;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                ok = false;
                break;
            }
        }
        cudaFree(d_buf);
        return ok;
    };

    if (!commit_range(0, context_rows)) {
        std::fprintf(stderr, "synthetic context commit failed\n");
        return 1;
    }
    std::printf("committed context positions 0..%d\n", context_rows - 1);

    // ---- draft step determinism + validity ----
    uint32_t toks1[15] = {};
    uint32_t toks2[15] = {};
    const int anchor_tok = 200000;  // BOS is a valid in-vocab anchor
    const int pos = context_rows;
    if (!eng.draft_step_host(nullptr, anchor_tok, pos, toks1, stream, err)) {
        std::fprintf(stderr, "draft_step_host #1 failed: %s\n", err.c_str());
        return 1;
    }
    if (!eng.draft_step_host(nullptr, anchor_tok, pos, toks2, stream, err)) {
        std::fprintf(stderr, "draft_step_host #2 failed: %s\n", err.c_str());
        return 1;
    }
    bool valid_vocab = true, deterministic = true;
    for (int i = 0; i < 15; ++i) {
        valid_vocab = valid_vocab && toks1[i] < uint32_t(kVocab);
        deterministic = deterministic && (toks1[i] == toks2[i]);
    }
    check(valid_vocab, "all 15 draft tokens in vocab");
    check(deterministic, "draft_step deterministic (repeat identical)");
    std::printf("draft tokens:");
    for (int i = 0; i < 15; ++i) std::printf(" %u", toks1[i]);
    std::printf("\n");

    // ---- d_target_hidden_5 commit path ----
    {
        std::vector<float> hrow(size_t(5) * kH);
        for (size_t i = 0; i < hrow.size(); ++i) {
            hrow[i] = 0.1f * std::sin(0.002f * float(i));
        }
        float* d_row = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_row), hrow.size() * sizeof(float)) ==
            cudaSuccess) {
            if (cudaMemcpyAsync(d_row, hrow.data(), hrow.size() * sizeof(float),
                                cudaMemcpyHostToDevice, stream) == cudaSuccess) {
                uint32_t tk[15] = {};
                const bool ok = eng.draft_step_host(d_row, anchor_tok, pos + 1, tk, stream, err);
                check(ok, "draft_step_host with d_target_hidden_5 commit path");
                if (!ok) std::printf("commit-in-draft error: %s\n", err.c_str());
            }
            cudaFree(d_row);
        }
    }

    // ---- optional sliding-window / ring-wrap test ----
    if (window_test) {
        if (!eng.reset_context(stream, err) || cudaStreamSynchronize(stream) != cudaSuccess) {
            std::fprintf(stderr, "reset for window test failed\n");
            return 1;
        }
        const int nwin = 2100;
        const bool ok = commit_range(0, nwin);
        check(ok, "commit 2100 context rows (ring wrap)");
        uint32_t tw[15] = {};
        const bool dok = eng.draft_step_host(nullptr, anchor_tok, nwin, tw, stream, err);
        check(dok, "draft_step_host at pos=2100 (sliding window)");
        if (dok) {
            bool vv = true;
            for (int i = 0; i < 15; ++i) vv = vv && tw[i] < uint32_t(kVocab);
            check(vv, "window draft tokens in vocab");
            std::printf("window draft tokens:");
            for (int i = 0; i < 15; ++i) std::printf(" %u", tw[i]);
            std::printf("\n");
        }
    }

    // ---- timing (wall, includes CPU selector walk) ----
    {
        double total_ms = 0.0;
        const int iters = bench_iters;
        // Warm up 1 iteration outside timing.
        uint32_t tmp[15] = {};
        eng.draft_step_host(nullptr, anchor_tok, pos, tmp, stream, err);
        for (int it = 0; it < iters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = eng.draft_step_host(nullptr, anchor_tok, pos, tmp, stream, err);
            const auto t1 = std::chrono::steady_clock::now();
            if (!ok) {
                std::fprintf(stderr, "bench draft failed: %s\n", err.c_str());
                break;
            }
            total_ms +=
                std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        const double ms = total_ms / double(iters);
        const double gb = double(eng.info().gpu_weight_bytes + eng.info().gpu_screen_bytes) / 1e9;
        std::printf("MEASURED draft_step_host: %.3f ms/round over %d iters "
                    "(streamed %.3f GB -> %.1f GB/s effective)\n",
                    ms, iters, gb, ms > 0.0 ? gb / (ms / 1000.0) : 0.0);
    }

    // ---- optional commit_target_hidden latency breakdown (T buckets) ----
    if (bench_commit) {
        const int kTs[] = {1, 4, 8, 12, 16};
        const int iters = std::max(10, bench_iters);
        float* d_taps = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_taps), size_t(16) * kFcIn * sizeof(float)) !=
            cudaSuccess) {
            std::fprintf(stderr, "commit bench alloc failed\n");
            return 1;
        }
        std::vector<float> h_taps(size_t(16) * kFcIn);
        for (size_t i = 0; i < h_taps.size(); ++i)
            h_taps[i] = 0.1f * std::sin(0.0009f * float(i));
        if (cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "commit bench upload failed\n");
            return 1;
        }
        if (!eng.reset_context(stream, err) || cudaStreamSynchronize(stream) != cudaSuccess) {
            std::fprintf(stderr, "commit bench reset failed\n");
            return 1;
        }
        std::printf("commit_target_hidden breakdown (iters=%d):\n", iters);
        for (int T : kTs) {
            // Warmup.
            for (int w = 0; w < 3; ++w) {
                if (!eng.commit_target_hidden(d_taps, T, 100 + w * 16, stream, err)) {
                    std::fprintf(stderr, "commit warmup failed: %s\n", err.c_str());
                    return 1;
                }
            }
            cudaStreamSynchronize(stream);
            // Spec-loop equivalent: host launch + stream synchronize per call.
            double wall_us = 0.0;
            for (int i = 0; i < iters; ++i) {
                const int pos = 1000 + ((i * 16) % 1000);
                const auto t0 = std::chrono::steady_clock::now();
                if (!eng.commit_target_hidden(d_taps, T, pos, stream, err)) {
                    std::fprintf(stderr, "commit wall failed: %s\n", err.c_str());
                    return 1;
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess) return 1;
                const auto t1 = std::chrono::steady_clock::now();
                wall_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            }
            // Host enqueue only (no sync inside the loop).
            const auto tl0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) {
                const int pos = 2000 + ((i * 16) % 1000);
                if (!eng.commit_target_hidden(d_taps, T, pos, stream, err)) return 1;
            }
            const auto tl1 = std::chrono::steady_clock::now();
            cudaStreamSynchronize(stream);
            const double launch_us =
                std::chrono::duration<double, std::micro>(tl1 - tl0).count() / double(iters);
            // GPU-only: event delta across back-to-back launches.
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0, stream);
            for (int i = 0; i < iters; ++i) {
                const int pos = 3000 + ((i * 16) % 1000);
                if (!eng.commit_target_hidden(d_taps, T, pos, stream, err)) return 1;
            }
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float gpu_ms = 0.f;
            cudaEventElapsedTime(&gpu_ms, e0, e1);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            std::printf("  T=%2d  wall_sync=%.3f ms  launch=%.3f ms  gpu_batch=%.3f ms\n", T,
                        wall_us / 1000.0 / double(iters), launch_us / 1000.0,
                        double(gpu_ms) / double(iters));
            std::fflush(stdout);
        }
        cudaFree(d_taps);
    }

    cudaFree(d_soa);
    if (stream) {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
    }
    std::printf("test_mg_dflash: %d checks, %d failures\n", g_checks, g_fail);
    if (g_fail == 0) std::printf("TEST_MG_DFLASH: PASS\n");
    else std::printf("TEST_MG_DFLASH: FAIL\n");
    return g_fail == 0 ? 0 : 1;
}
