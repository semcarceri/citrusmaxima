#pragma once
// Lightweight declarations for registry-backed environment lookups.
//
// Kept free of <variant>/<functional>/<optional> so CUDA translation units
// (e.g. src/vision/vision_encoder.cu) can include this header without pulling
// the full runtime-options registry into NVCC. Implementations live in
// src/common/runtime_options.cpp (the single allowed environment-read site).

#include <cstdint>
#include <string>
#include <string_view>

namespace q4 {

// Look up the canonical option's primary env var (then legacy aliases), parse
// it according to the OptionSpec's type/constraints, and return the parsed
// value. Returns `fallback` when unset or invalid.
std::string get_env_string(std::string_view option_name, std::string fallback = {});
bool get_env_bool(std::string_view option_name, bool fallback = false);
int64_t get_env_int(std::string_view option_name, int64_t fallback = 0);

}  // namespace q4
