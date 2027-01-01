// Parallel generator for the M5 repacked-down sidecar ("M5DNSC01").
//
// Portable baseline build (no AVX-512/AVX2 flags; runs on any x86-64 CPU):
//   g++ -O3 -std=c++17 -fopenmp -I src \
//       src/m5/m5_host_down_sidecar.cpp src/m5/m5_host_down_portable.cpp \
//       src/m5/m5_quant.cpp src/m5/m5_model.cpp src/format/gguf_loader.cpp \
//       -o /tmp/m5_host_down_sidecar
//
// Usage:
//   m5_host_down_sidecar <model.gguf> <out.sidecar>
//       [--threads N] [--verify] [--max-bytes N] [--verify-checksums]
//
// --max-bytes limits selected experts using deterministic uniform stride
// coverage across all supported routed experts (layer-major order), so a
// budget-limited sidecar is spread evenly across layers and experts; remaining
// experts fall back to the dense GGUF path.
#include "m5/m5_host_avx512.h"
#include "m5/m5_model.h"

#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace m5;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct GenTask {
    int layer = 0;
    int expert = 0;
    uint32_t type = 0;
    const uint8_t* W = nullptr;
    uint64_t row_bytes = 0;
    uint64_t offset = 0;
    uint64_t checksum = 0;
};

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    const char* out_path = nullptr;
    int threads = 8;
    bool verify = false;
    bool verify_checksums = false;
    uint64_t max_bytes = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--verify"))
            verify = true;
        else if (!std::strcmp(argv[i], "--verify-checksums"))
            verify_checksums = true;
        else if (!std::strcmp(argv[i], "--max-bytes") && i + 1 < argc)
            max_bytes = std::strtoull(argv[++i], nullptr, 10);
        else if (!model_path)
            model_path = argv[i];
        else if (!out_path)
            out_path = argv[i];
        else {
            std::fprintf(stderr, "unknown/extra argument: %s\n", argv[i]);
            return 2;
        }
    }
    if (!model_path || !out_path) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> <out.sidecar> [--threads N] [--verify] "
                     "[--max-bytes N] [--verify-checksums]\n",
                     argv[0]);
        return 2;
    }
    M5Model model;
    std::string err;
    if (!model.open(model_path, err)) {
        std::fprintf(stderr, "open model failed: %s\n", err.c_str());
        return 1;
    }
    const int64_t K = model.cfg.latent;
    const int64_t N = model.cfg.expert_hidden;
    const uint32_t record_bytes = uint32_t(host_down_repack_bytes(T_IQ3_S, K, N));
    if (!record_bytes) {
        std::fprintf(stderr, "unsupported model dims K=%lld N=%lld\n", (long long)K,
                     (long long)N);
        return 1;
    }
    const uint32_t num_layers = uint32_t(model.layers.size());
    const uint32_t num_experts = uint32_t(model.cfg.experts);
    if (!num_layers || !num_experts) {
        std::fprintf(stderr, "invalid layer/expert counts\n");
        return 1;
    }
    std::vector<GenTask> all;
    for (const auto& L : model.layers) {
        if (!L.is_moe || L.index < 0 || uint32_t(L.index) >= num_layers) continue;
        const M5Tensor& D = L.moe.down_exps;
        if (!D.valid() || D.row_bytes == 0) continue;
        if (!host_down_repack_bytes(D.type, K, N)) continue;
        if (D.expert_stride() != uint64_t(K) * D.row_bytes) {
            std::fprintf(stderr,
                         "layer %d down expert_stride=%llu does not match K*row_bytes=%llu\n",
                         L.index, (unsigned long long)D.expert_stride(),
                         (unsigned long long)(uint64_t(K) * D.row_bytes));
            return 1;
        }
        for (uint32_t e = 0; e < num_experts; ++e) {
            GenTask t;
            t.layer = L.index;
            t.expert = int(e);
            t.type = D.type;
            t.W = D.data + uint64_t(e) * D.expert_stride();
            t.row_bytes = D.row_bytes;
            all.push_back(t);
        }
    }
    if (all.empty()) {
        std::fprintf(stderr, "no supported routed down experts found\n");
        return 1;
    }
    const uint64_t table_entries = uint64_t(num_layers) * num_experts;
    const uint64_t header_bytes = sizeof(HostDownSidecarHeader);
    const uint64_t table_offset = header_bytes;
    const uint64_t table_bytes = table_entries * sizeof(HostDownSidecarEntry);
    const uint64_t data_offset = (table_offset + table_bytes + 4095u) & ~uint64_t(4095);
    std::vector<GenTask> tasks;
    if (max_bytes && max_bytes < data_offset + uint64_t(all.size()) * record_bytes) {
        if (max_bytes <= data_offset + record_bytes) {
            std::fprintf(stderr, "--max-bytes too small for header + one record\n");
            return 1;
        }
        const size_t cap = size_t((max_bytes - data_offset) / record_bytes);
        // Deterministic uniform stride selection across layer-major task list.
        std::vector<uint8_t> take(all.size(), 0);
        for (size_t i = 0; i < cap; ++i)
            take[size_t((uint64_t(i) * all.size()) / cap)] = 1;
        for (size_t i = 0; i < all.size(); ++i)
            if (take[i]) tasks.push_back(all[i]);
    } else {
        tasks = all;
    }
    const uint64_t total_bytes = data_offset + uint64_t(tasks.size()) * record_bytes;
    for (size_t i = 0; i < tasks.size(); ++i)
        tasks[i].offset = data_offset + uint64_t(i) * record_bytes;

    std::printf("sidecar: supported=%zu selected=%zu layers=%u experts=%u record=%u\n",
                all.size(), tasks.size(), num_layers, num_experts, record_bytes);
    std::printf("sidecar: data_offset=%llu total_bytes=%llu (%.3f GiB) threads=%d verify=%d\n",
                (unsigned long long)data_offset, (unsigned long long)total_bytes,
                double(total_bytes) / (1024.0 * 1024.0 * 1024.0), threads, int(verify));
    std::fflush(stdout);

    const int fd = ::open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        std::fprintf(stderr, "cannot create %s: %s\n", out_path, std::strerror(errno));
        return 1;
    }
    if (::ftruncate(fd, off_t(total_bytes)) != 0) {
        std::fprintf(stderr, "ftruncate failed: %s\n", std::strerror(errno));
        ::close(fd);
        return 1;
    }
    uint8_t* map = static_cast<uint8_t*>(
        ::mmap(nullptr, size_t(total_bytes), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    if (map == MAP_FAILED) {
        std::fprintf(stderr, "mmap output failed: %s\n", std::strerror(errno));
        ::close(fd);
        return 1;
    }
    std::memset(map, 0, size_t(data_offset));
    HostDownSidecarEntry* table =
        reinterpret_cast<HostDownSidecarEntry*>(map + table_offset);
    std::atomic<int> pack_fail{0};
    std::atomic<int> verify_fail{0};
    omp_set_num_threads(threads);
    const double t0 = now_s();
    int64_t done = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : done)
    for (int i = 0; i < int(tasks.size()); ++i) {
        GenTask& t = tasks[size_t(i)];
        uint8_t* dst = map + t.offset;
        if (!host_down_repack_pack(t.type, t.W, t.row_bytes, K, N, dst, record_bytes)) {
            pack_fail.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        t.checksum = host_down_sidecar_checksum(dst, record_bytes);
        HostDownSidecarEntry e{};
        e.offset = t.offset;
        e.checksum = t.checksum;
        e.down_type = t.type;
        e.flags = 1u;
        std::memcpy(table + size_t(t.layer) * num_experts + size_t(t.expert), &e, sizeof(e));
        if (verify) {
            static thread_local std::vector<float> x0, x1, yd, yp;
            if (x0.size() < size_t(N)) {
                x0.resize(size_t(N));
                x1.resize(size_t(N));
                yd.resize(size_t(K));
                yp.resize(size_t(K));
            }
            for (int pat = 0; pat < 2; ++pat) {
                for (int64_t j = 0; j < N; ++j) {
                    const uint32_t h = uint32_t(j * 37 + i * 17 + pat * 101);
                    if (pat == 0) {
                        x0[size_t(j)] = 0.125f + float(h % 97) * 0.01f;
                    } else {
                        x0[size_t(j)] = ((h % 100) < 86) ? 0.0f : (0.05f + float(h % 53) * 0.02f);
                    }
                }
                const float* xp[1] = {x0.data()};
                float* ydp[1] = {yd.data()};
                float* ypp[1] = {yp.data()};
                host_down_dense_ref(t.type, t.W, t.row_bytes, K, N, 1, xp, ydp);
                host_down_repack_ref(t.type, dst, K, N, 1, xp, ypp);
                int bad = 0;
                for (int64_t r = 0; r < K; ++r) {
                    uint32_t a, b;
                    std::memcpy(&a, &yd[size_t(r)], 4);
                    std::memcpy(&b, &yp[size_t(r)], 4);
                    if (a != b) ++bad;
                }
                if (bad) verify_fail.fetch_add(1, std::memory_order_relaxed);
            }
            (void)x1;
        }
        ++done;
    }
    if (pack_fail.load() || verify_fail.load()) {
        std::fprintf(stderr, "sidecar generation failed: pack_fail=%d verify_fail=%d\n",
                     pack_fail.load(), verify_fail.load());
        ::munmap(map, size_t(total_bytes));
        ::close(fd);
        return 1;
    }
    HostDownSidecarHeader h{};
    std::memcpy(h.magic, "M5DNSC01", 8);
    h.version = kHostDownSidecarVersion;
    h.header_bytes = uint32_t(sizeof(HostDownSidecarHeader));
    h.flags = kHostDownSidecarFlagChecksums;
    h.num_layers = num_layers;
    h.num_experts = num_experts;
    h.record_bytes = record_bytes;
    h.checksum_algo = kHostDownSidecarChecksumAlgo;
    h.K = K;
    h.N = N;
    h.table_offset = table_offset;
    h.table_entries = table_entries;
    h.data_offset = data_offset;
    h.total_bytes = total_bytes;
    h.table_checksum = host_down_sidecar_checksum(map + table_offset, size_t(table_bytes));
    const char* base = std::strrchr(model_path, '/');
    base = base ? base + 1 : model_path;
    std::snprintf(h.model_tag, sizeof(h.model_tag), "%s", base);
    std::memcpy(map, &h, sizeof(h));
    const double t1 = now_s();
    if (::msync(map, size_t(total_bytes), MS_SYNC) != 0) {
        std::fprintf(stderr, "msync failed: %s\n", std::strerror(errno));
        ::munmap(map, size_t(total_bytes));
        ::close(fd);
        return 1;
    }
    ::munmap(map, size_t(total_bytes));
    ::close(fd);
    const double t2 = now_s();
    std::printf("sidecar: wrote %.3f GiB in %.2f s (mmap pack %.2f s, msync %.2f s), "
                "%.1f MB/s, verified=%ld\n",
                double(total_bytes) / (1024.0 * 1024.0 * 1024.0), t2 - t0, t1 - t0, t2 - t1,
                double(total_bytes) / (t2 - t0) / 1e6, (long)done);
    if (verify_checksums) {
        char verr[256];
        HostDownSidecar* sc = host_down_sidecar_open(out_path, 1, verr, sizeof(verr));
        if (!sc) {
            std::fprintf(stderr, "sidecar open failed: %s\n", verr);
            return 1;
        }
        const bool ok = host_down_sidecar_verify_checksums(sc, verr, sizeof(verr));
        host_down_sidecar_close(sc);
        if (!ok) {
            std::fprintf(stderr, "sidecar checksum verification failed: %s\n", verr);
            return 1;
        }
        std::printf("sidecar: all record checksums verified\n");
    }
    return 0;
}
