// `citrus` unified front-door executable: `citrus serve <model> [options]`.
// Host-only (no CUDA dependency; built in both CITRUS_ENABLE_CUDA=OFF/ON).

#include "server/citrus_serve.h"

#include <cstdio>
#include <string>

namespace {

void print_usage(const char* argv0) {
    std::printf(
        "CitrusMaxima unified launcher\n\n"
        "Usage:\n"
        "  %s serve <model> [options] [-- <extra-family-args>...]\n\n"
        "Options:\n"
        "  --host HOST              Listen address (forwarded to family server)\n"
        "  --port PORT              Listen port (forwarded to family server)\n"
        "  --max-seq-len N          Context capacity tokens (forwarded)\n"
        "  --vram-cap-mib N         Committed VRAM cap in MiB (forwarded)\n"
        "  --vram-budget-mib N      Planning VRAM budget in MiB (forwarded)\n"
        "  --api-key KEY            Bearer API key (forwarded)\n"
        "  --image-root DIR         Allowed local image directory (forwarded)\n"
        "  --cors-origin ORIGIN     Opt-in CORS origin (forwarded)\n"
        "  --allow-host HOST        Extra allowed Host header (repeatable)\n"
        "  --family ID              Override detection: qwen4|mistral5|muse_glimmer\n"
        "  --dry-run-dispatch       Print detected family + resolved command JSON and exit 0\n"
        "  -- <args...>             Extra arguments passed verbatim to the family server\n"
        "  -h, --help               Show this help\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage(argv[0]);
        return 0;
    }
    if (cmd != "serve") {
        std::fprintf(stderr, "error: unknown command '%s' (try --help)\n", cmd.c_str());
        return 2;
    }
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        }
        if (a == "--") break;
    }
    q4::server::ServeRequest req;
    std::string err;
    if (!q4::server::parse_serve_args(argc - 2, argv + 2, req, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    const int rc = q4::server::run_serve_dispatch(req, argv[0], err);
    if (!err.empty()) std::fprintf(stderr, "error: %s\n", err.c_str());
    return rc;
}
