// Standalone DFlash2 draft-forward micro-benchmark (loads draft model only).
#include "runtime/dflash2.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static float ms_between(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
}

int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : "models/dflash2";
    int iters = argc > 2 ? std::atoi(argv[2]) : 200;
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    q4::DFlash2Gpu d;
    std::string err;
    if (!q4::dflash2_load(dir, d, stream, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const int kT = q4::dflash2::kDraft;
    const int kWin = q4::dflash2::kWindow;
    // Use a full 2048-token window (agent_short worst case).
    int32_t start = 4096;
    int32_t* d_start = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_start), sizeof(int32_t));
    cudaMemcpy(d_start, &start, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    auto run_fwd = [&]() {
        q4::dflash2_forward_launch(d, start, nullptr, 0, false, stream, d_start);
        q4::dflash2_hidden_proj_launch(d, kT, stream);
    };
    for (int i = 0; i < 10; ++i) run_fwd();
    cudaStreamSynchronize(stream);

    // Direct launch
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) run_fwd();
    cudaEventRecord(e1, stream);
    cudaStreamSynchronize(stream);
    double direct_ms = ms_between(e0, e1) / iters;

    // Graph replay
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    run_fwd();
    cudaStreamEndCapture(stream, &g);
    cudaGraphInstantiate(&ge, g, 0);
    cudaGraphDestroy(g);
    for (int i = 0; i < 5; ++i) cudaGraphLaunch(ge, stream);
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, stream);
    cudaEventRecord(e1, stream);
    cudaStreamSynchronize(stream);
    double graph_ms = ms_between(e0, e1) / iters;

    // Hidden-proj gemm alone (after a forward primed bpack/bscale)
    run_fwd();
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters * 10; ++i)
        q4::dflash2_hidden_proj_launch(d, kT, stream);
    cudaEventRecord(e1, stream);
    cudaStreamSynchronize(stream);
    double hp_ms = ms_between(e0, e1) / double(iters * 10);

    // fc (O=2048, I=10240 = 20 MiB) via project taps (quant + gemm + norm)
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i)
        q4::dflash2_project_taps_to_ring_launch(d, d.tap_buf, 16, 0, stream);
    cudaEventRecord(e1, stream);
    cudaStreamSynchronize(stream);
    double fc_ms = ms_between(e0, e1) / iters;
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i)
        q4::dflash2_project_taps_to_ring_launch(d, d.tap_buf, 7, 0, stream);
    cudaEventRecord(e1, stream);
    cudaStreamSynchronize(stream);
    double fc7_ms = ms_between(e0, e1) / iters;

    // Empty-context forward (isolates context attention cost).
    int32_t zero = 0;
    cudaMemcpy(d_start, &zero, sizeof(int32_t), cudaMemcpyHostToDevice);
    for (int i = 0; i < 5; ++i) cudaGraphLaunch(ge, stream);
    cudaStreamSynchronize(stream);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, stream);
    cudaEventRecord(e1, stream);
    cudaStreamSynchronize(stream);
    double empty_ms = ms_between(e0, e1) / iters;
    cudaMemcpy(d_start, &start, sizeof(int32_t), cudaMemcpyHostToDevice);
    std::printf("draft forward+hidden_proj: direct=%.4f ms graph=%.4f ms empty_ctx_graph=%.4f ms (T=7)\n",
                direct_ms, graph_ms, empty_ms);
    std::printf("hidden_proj (0.5 MiB, T=7): %.5f ms -> %.1f GB/s\n", hp_ms,
                (0.5 * 1048576.0) / (hp_ms * 1e-3) / 1e9);
    std::printf("fc+quant+norm (20 MiB, T=16): %.4f ms -> %.1f GB/s | T=7: %.4f ms -> %.1f GB/s\n",
                fc_ms, (20.0 * 1048576.0) / (fc_ms * 1e-3) / 1e9, fc7_ms,
                (20.0 * 1024 * 1024) / (fc7_ms * 1e-3) / 1e9);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaGraphExecDestroy(ge);
    cudaFree(d_start);
    q4::dflash2_free(d);
    cudaStreamDestroy(stream);
    return 0;
}
