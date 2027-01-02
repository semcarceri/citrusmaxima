cmake_minimum_required(VERSION 3.24)

# v1.2 Phase 1: CUDA is optional so CUDA-free host tests, static host
# libraries, sanitizer builds, and PR CI work without an NVIDIA toolkit.
option(CITRUS_ENABLE_CUDA "Build CUDA GPU targets (requires CUDA Toolkit)" ON)

# Deterministic M5 server test hook is a regression-test-only facility and is
# compiled out of release builds unless explicitly requested.
option(CITRUS_ENABLE_TEST_HOOKS "Compile the M5 server deterministic test hook (M5_SERVER_ENABLE_TEST_HOOK)" OFF)

# Phase 8F: configurable multi-arch CUDA fatbin. Default "86" keeps fast dev
# builds; pass -DCITRUS_CUDA_ARCHS="80;86;89;90;120" for a consumer-GPU fatbin.
set(CITRUS_CUDA_ARCHS "86" CACHE STRING "CUDA fatbin architectures (semicolon-separated, e.g. 80;86;89;90;120)")

if(CITRUS_ENABLE_CUDA)
  project(CitrusMaxima LANGUAGES CXX CUDA)
else()
  project(CitrusMaxima LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CITRUS_ENABLE_CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
  find_package(CUDAToolkit REQUIRED)
endif()
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Phase 8F portability: baseline host code targets AVX2 + FMA + F16C only
# (Intel 12-14th gen / AMD Zen 3); AVX-512 kernels live exclusively inside
# runtime-dispatched target regions (Q4_CPU_ISA=auto|avx512|avx2|scalar).
set(CITRUS_HOST_CPU_FLAGS
  -O3
  -mavx2
  -mfma
  -mf16c
  -fno-math-errno
  -pthread
)

enable_testing()

# ---------------------------------------------------------------------------
# CUDA-free host static libraries (built in both CUDA=ON and CUDA=OFF modes)
# ---------------------------------------------------------------------------
add_library(citrus_http_host STATIC
  src/server/tokenizer.cpp
  src/server/tokenizer_contract.cpp
  src/server/chat_dialect.cpp
  src/server/prefix_anchor_cache.cpp
  src/server/http_server.cpp
  src/server/citrus_serve.cpp
  src/vision/image_io.cpp
  src/common/runtime_options.cpp
)
target_include_directories(citrus_http_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_http_host PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_http_host PUBLIC Threads::Threads)

# Unified `citrus serve <model>` front door (host-only; built in CUDA ON/OFF).
add_executable(citrus
  src/server/citrus_serve_main.cpp
)
target_include_directories(citrus PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus PRIVATE citrus_http_host Threads::Threads)
target_link_options(citrus PRIVATE -pthread)

add_library(citrus_m5_sampler_host STATIC
  src/m5/m5_sampler.cpp
)
target_include_directories(citrus_m5_sampler_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_m5_sampler_host PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_m5_sampler_host PUBLIC Threads::Threads)

# Header-only Muse Glimmer suffix drafter/selector/rejection module.
add_library(citrus_mg_suffix_host INTERFACE)
target_include_directories(citrus_mg_suffix_host INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---------------------------------------------------------------------------
# Host-only tests (built in both CUDA=ON and CUDA=OFF modes; CTest label cpu)
# ---------------------------------------------------------------------------
add_executable(citrus_server_host_test
  src/server/test_server_host.cpp
)
target_include_directories(citrus_server_host_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_server_host_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_server_host_test PRIVATE citrus_http_host Threads::Threads)
target_link_options(citrus_server_host_test PRIVATE -pthread)

add_executable(citrus_m5_sampler_test
  bench/test_m5_sampler.cpp
)
target_include_directories(citrus_m5_sampler_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_m5_sampler_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_m5_sampler_test PRIVATE citrus_m5_sampler_host Threads::Threads)
target_link_options(citrus_m5_sampler_test PRIVATE -pthread)

add_executable(citrus_mg_suffix_test bench/test_mg_suffix.cpp)
target_include_directories(citrus_mg_suffix_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_mg_suffix_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_mg_suffix_test PRIVATE citrus_mg_suffix_host Threads::Threads)
target_link_options(citrus_mg_suffix_test PRIVATE -pthread)

add_executable(citrus_runtime_options_test
  bench/test_runtime_options.cpp
)
target_include_directories(citrus_runtime_options_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_runtime_options_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_runtime_options_test PRIVATE citrus_http_host Threads::Threads)
target_link_options(citrus_runtime_options_test PRIVATE -pthread)

add_executable(citrus_chat_dialect_test
  bench/test_chat_dialect.cpp
)
target_include_directories(citrus_chat_dialect_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_chat_dialect_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_chat_dialect_test PRIVATE citrus_http_host Threads::Threads)
target_link_options(citrus_chat_dialect_test PRIVATE -pthread)

add_executable(citrus_serve_test
  bench/test_citrus_serve.cpp
)
target_include_directories(citrus_serve_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_serve_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_serve_test PRIVATE citrus_http_host Threads::Threads)
target_link_options(citrus_serve_test PRIVATE -pthread)

add_test(NAME citrus_server_host_test
  COMMAND citrus_server_host_test --tiktoken ${CMAKE_CURRENT_SOURCE_DIR}/bench/tiktoken.model)
add_test(NAME citrus_m5_sampler_test COMMAND citrus_m5_sampler_test)
add_test(NAME citrus_mg_suffix_test COMMAND citrus_mg_suffix_test)
add_test(NAME citrus_runtime_options_test COMMAND citrus_runtime_options_test)
add_test(NAME citrus_chat_dialect_test
  COMMAND citrus_chat_dialect_test --tiktoken ${CMAKE_CURRENT_SOURCE_DIR}/bench/tiktoken.model)
add_test(NAME citrus_serve_test
  COMMAND citrus_serve_test --citrus $<TARGET_FILE:citrus>)
add_test(NAME citrus_ptxas_spill_tool_test
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_ptxas_spills.py --self-test)
set_tests_properties(
  citrus_server_host_test
  citrus_m5_sampler_test
  citrus_mg_suffix_test
  citrus_runtime_options_test
  citrus_chat_dialect_test
  citrus_serve_test
  citrus_ptxas_spill_tool_test
  PROPERTIES
    LABELS "cpu"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)

# ---------------------------------------------------------------------------
# CUDA GPU targets (default ON; entirely omitted with -DCITRUS_ENABLE_CUDA=OFF)
# ---------------------------------------------------------------------------
if(CITRUS_ENABLE_CUDA)

# Single shared INTERFACE target carrying the sm_86 CUDA compile contract.
# Replaces the previously duplicated per-target CUDA generator expressions.
add_library(citrus_cuda_opts INTERFACE)
target_compile_options(citrus_cuda_opts INTERFACE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-O3,-v --expt-relaxed-constexpr
    -Xcompiler=-O3,-mavx2,-mfma,-mf16c,-fno-math-errno,-pthread>
)

set(CITRUS_HOST_SOURCES
  src/vision/vision_model.cpp
  src/vision/multimodal.cpp
  src/format/gguf_loader.cpp
  src/m5/m5_quant.cpp
  src/format/safetensors.cpp
  src/format/model.cpp
  src/format/qwen4_model.cpp
  src/reference/exl3_ref.cpp
  src/reference/qwen4_ref.cpp
  src/kernels/cpu/ple_engram.cpp
  src/memory/elastic_kv.cpp
  src/memory/vram_planner.cpp
  src/runtime/dflash2.cpp
  src/spec/suffix_matcher.cpp
  src/spec/tree_builder.cpp
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu/cold_expert_avx512.cpp")
  list(APPEND CITRUS_HOST_SOURCES src/kernels/cpu/cold_expert_avx512.cpp)
endif()
foreach(be_src
    src/kernels/cpu/cold_expert_backend_avx512.cpp
    src/kernels/cpu/cold_expert_backend_avx2.cpp
    src/kernels/cpu/cold_expert_backend_scalar.cpp)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${be_src}")
    list(APPEND CITRUS_HOST_SOURCES ${be_src})
  endif()
endforeach()

add_library(citrus_host STATIC ${CITRUS_HOST_SOURCES})
target_include_directories(citrus_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(citrus_host PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_host PUBLIC Threads::Threads citrus_http_host CUDA::cudart PRIVATE CUDA::cuda_driver)

# Phase 8E O2: elastic KV VMM allocator + lendable expert-tail unit test.
add_executable(citrus_elastic_kv_test bench/test_elastic_kv.cpp)
set_target_properties(citrus_elastic_kv_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_elastic_kv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_elastic_kv_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_elastic_kv_test PRIVATE citrus_host citrus_http_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_elastic_kv_test PRIVATE -pthread)

set(CITRUS_CUDA_SOURCES
  src/kernels/cuda/moe_exl3.cu
  src/kernels/cuda/hc_norm.cu
  src/kernels/cuda/hybrid_moe.cu
)

add_executable(citrus_p1_micro bench/bench_p1_micro.cu ${CITRUS_CUDA_SOURCES} src/kernels/cuda/dense_ops.cu)
set_target_properties(citrus_p1_micro PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_p1_micro PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_p1_micro PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_p1_micro PRIVATE citrus_cuda_opts citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_p1_micro PRIVATE -pthread)

set(CITRUS_P2A_CUDA_SOURCES
  src/kernels/cuda/dense_ops.cu
  src/kernels/cuda/gdn.cu
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/ple_gpu.cu
)

add_executable(citrus_p2a_test bench/test_p2a_units.cu ${CITRUS_P2A_CUDA_SOURCES} src/kernels/cuda/hc_norm.cu src/kernels/cuda/moe_exl3.cu)
set_target_properties(citrus_p2a_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_p2a_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_p2a_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_p2a_test PRIVATE citrus_cuda_opts citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_p2a_test PRIVATE -pthread)

# Phase 5E-1A: MTP schema + 6-bit EXL3 host dequant + layer-40 cold engine + planner budget.
add_executable(citrus_p5e1a_test bench/test_p5e1a_units.cpp)
set_target_properties(citrus_p5e1a_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_p5e1a_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_p5e1a_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_p5e1a_test PRIVATE citrus_host citrus_http_host CUDA::cudart Threads::Threads)
target_link_options(citrus_p5e1a_test PRIVATE -pthread)

# Phase 5E-1B-i: standalone MTP GPU module (dense + 1-layer QSA KV + cold layer-40 MoE).
add_executable(citrus_p5e1b_test
  bench/test_p5e1b_units.cu
  src/runtime/mtp_drafter.cu
  src/kernels/cuda/dense_ops.cu
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/hc_norm.cu
  src/kernels/cuda/moe_exl3.cu
)
set_target_properties(citrus_p5e1b_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_p5e1b_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_p5e1b_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_p5e1b_test PRIVATE citrus_cuda_opts citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_p5e1b_test PRIVATE -pthread)

# ---- P2b: full 40-layer CitrusMaxima runtime + CLI driver ----
set(CITRUS_ALL_CUDA_SOURCES
  ${CITRUS_CUDA_SOURCES}
  ${CITRUS_P2A_CUDA_SOURCES}
  src/kernels/cuda/dflash2.cu
  src/kernels/cuda/moe_gguf.cu
  src/runtime/mtp_drafter.cu
)

add_executable(citrus_bench_draft
  bench/bench_draft.cu
  src/kernels/cuda/dense_ops.cu
  src/kernels/cuda/dflash2.cu
)
set_target_properties(citrus_bench_draft PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_bench_draft PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_bench_draft PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_bench_draft PRIVATE citrus_cuda_opts citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_bench_draft PRIVATE -pthread)

add_executable(citrus_cli
  src/cli/citrus_cli.cpp
  src/vision/vision_encoder.cu
  src/runtime/citrus_engine.cu
  ${CITRUS_ALL_CUDA_SOURCES}
)
set_target_properties(citrus_cli PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_cli PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_cli PRIVATE citrus_cuda_opts citrus_http_host citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_cli PRIVATE -pthread)

# ---- Phase 7A: GGUF v3 loader + GSQ-RCO Q3_K dequant/parity/VRAM unit test ----
add_executable(citrus_gguf_test
  bench/test_gguf_units.cu
  src/kernels/cuda/dense_ops.cu
  src/kernels/cuda/gdn.cu
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/hc_norm.cu
  src/kernels/cuda/moe_exl3.cu
  src/kernels/cuda/moe_gguf.cu
)
set_target_properties(citrus_gguf_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_gguf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_gguf_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_gguf_test PRIVATE citrus_cuda_opts citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_gguf_test PRIVATE -pthread)

# ---- G1: QSA linear pool-score / select bitwise exactness (legacy vs multi-CTA) ----
add_executable(citrus_qsa_g1_test
  bench/test_qsa_g1.cu
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/dense_ops.cu
)
set_target_properties(citrus_qsa_g1_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_qsa_g1_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_qsa_g1_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_qsa_g1_test PRIVATE citrus_cuda_opts CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_qsa_g1_test PRIVATE -pthread)

# ---- Phase 8F: runtime CPUID dispatch + multi-arch portability parity test ----
add_executable(citrus_portability_test bench/test_portability.cpp src/kernels/cuda/dense_ops.cu)
set_target_properties(citrus_portability_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_portability_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_portability_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_portability_test PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_portability_test PRIVATE -pthread)

# ---- Phase 8V: vision tower unit/parity gate (GGUF mmproj + EXL3 visual) ----
add_executable(citrus_vision_test
  bench/test_vision_units.cu
  src/vision/vision_encoder.cu
)
set_target_properties(citrus_vision_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_vision_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_vision_test PRIVATE citrus_cuda_opts citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_vision_test PRIVATE -pthread)

# ---- Phase 11/8V: OpenAI-compatible server with multimodal support ----
add_executable(citrus_server
  src/server/citrus_server_main.cpp
  src/vision/vision_encoder.cu
  src/runtime/citrus_engine.cu
  ${CITRUS_ALL_CUDA_SOURCES}
)
set_target_properties(citrus_server PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(citrus_server PRIVATE
  CITRUS_ENABLE_CUDA_ENGINE=1
  CITRUS_ENGINE_HAS_STREAM_API=1
  CITRUS_ENGINE_HAS_PREFIX_SNAPSHOT=1
)
target_compile_options(citrus_server PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_server PRIVATE citrus_cuda_opts citrus_http_host citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_server PRIVATE -pthread)

# ---- Mistral 5 Nano (NemoChonk 95B-A7B) CUDA engine + CLI + self-tests ----
add_executable(citrus_m5
  src/m5/m5_gpu.cu
  src/m5/m5_mtp.cu
  src/m5/m5_prefill.cu
  src/m5/m5_kv_vmm.cpp
  src/m5/m5_cli_gpu.cpp
  src/m5/m5_host_avx512.cpp
  src/m5/m5_host_down_portable.cpp
  src/m5/m5_quant.cpp
  src/m5/m5_model.cpp
  src/m5/m5_cpu.cpp
  src/format/gguf_loader.cpp
  src/common/runtime_options.cpp
)
set_source_files_properties(src/m5/m5_host_avx512.cpp PROPERTIES COMPILE_OPTIONS
  "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mf16c;-mfma")
set_target_properties(citrus_m5 PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_m5 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(citrus_m5 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -mavx2 -mfma -mf16c -fno-math-errno -pthread -fopenmp>
)
target_link_libraries(citrus_m5 PRIVATE citrus_cuda_opts CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_m5 PRIVATE -pthread -fopenmp)

# Mistral 5 Nano OpenAI-compatible HTTP server (same CUDA engine, no CLI).
# Includes the Phase M5-4 Pixtral vision encoder (0 B permanent VRAM).
add_executable(citrus_m5_server
  src/m5/m5_gpu.cu
  src/m5/m5_mtp.cu
  src/m5/m5_prefill.cu
  src/m5/m5_kv_vmm.cpp
  src/m5/m5_server.cpp
  src/m5/m5_backend.cpp
  src/m5/m5_tokenizer.cpp
  src/m5/m5_vision.cpp
  src/m5/m5_vision.cu
  src/m5/m5_host_avx512.cpp
  src/m5/m5_host_down_portable.cpp
  src/m5/m5_quant.cpp
  src/m5/m5_model.cpp
  src/m5/m5_cpu.cpp
  src/format/gguf_loader.cpp
)
set_source_files_properties(src/m5/m5_host_avx512.cpp PROPERTIES COMPILE_OPTIONS
  "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vbmi;-mf16c;-mfma")
set_target_properties(citrus_m5_server PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_m5_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(citrus_m5_server PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -mavx2 -mfma -mf16c -fno-math-errno -pthread -fopenmp>
)
target_link_libraries(citrus_m5_server PRIVATE citrus_cuda_opts citrus_http_host citrus_m5_sampler_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_m5_server PRIVATE -pthread -fopenmp)
if(CITRUS_ENABLE_TEST_HOOKS)
  target_compile_definitions(citrus_m5_server PRIVATE CITRUS_ENABLE_TEST_HOOKS=1)
endif()

# ---- Wave M5-2c/2d prefill selftest/micro/benchmark (m5_prefill_bench) ----
add_executable(m5_prefill_bench
  src/m5/m5_prefill_bench.cu
  src/m5/m5_prefill.cu
  src/m5/m5_kv_vmm.cpp
  src/m5/m5_host_avx512.cpp
  src/m5/m5_host_down_portable.cpp
  src/m5/m5_quant.cpp
  src/m5/m5_model.cpp
  src/format/gguf_loader.cpp
  src/common/runtime_options.cpp
)
set_target_properties(m5_prefill_bench PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(m5_prefill_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(m5_prefill_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -mavx2 -mfma -mf16c -fno-math-errno -pthread -fopenmp>
)
target_link_libraries(m5_prefill_bench PRIVATE citrus_cuda_opts CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(m5_prefill_bench PRIVATE -pthread -fopenmp)

# ---- Host-only M5 repacked-down sidecar generator (CPU; no GPU required) ----
# Portable baseline build: no -mavx512* / -mavx2 flags, so the tool runs on
# AVX2-only x86-64 CPUs (Zen 3 / Intel 10th-gen) without SIGILL.
add_executable(m5_host_down_sidecar
  src/m5/m5_host_down_sidecar.cpp
  src/m5/m5_host_down_portable.cpp
  src/m5/m5_quant.cpp
  src/m5/m5_model.cpp
  src/format/gguf_loader.cpp
  src/common/runtime_options.cpp
)
target_include_directories(m5_host_down_sidecar PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(m5_host_down_sidecar PRIVATE
  -O3 -fno-math-errno -pthread -fopenmp
)
target_link_libraries(m5_host_down_sidecar PRIVATE Threads::Threads)
target_link_options(m5_host_down_sidecar PRIVATE -pthread -fopenmp)

# ---- Phase M5-4: Pixtral vision encoder standalone verification/benchmark ----
add_executable(citrus_m5_vision_test
  bench/test_m5_vision.cpp
  src/m5/m5_vision.cpp
  src/m5/m5_vision.cu
)
set_target_properties(citrus_m5_vision_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_m5_vision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_m5_vision_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -mavx2 -mfma -mf16c -fno-math-errno -pthread -fopenmp>
)
target_link_libraries(citrus_m5_vision_test PRIVATE citrus_cuda_opts citrus_http_host CUDA::cudart Threads::Threads)
target_link_options(citrus_m5_vision_test PRIVATE -pthread -fopenmp)

# ---- Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS (src/mg, isolated additive targets) ----
set(CITRUS_MG_HOST_SOURCES
  src/mg/mg_loader.cpp
  src/mg/mg_quant.cpp
  src/mg/mg_model.cpp
  src/mg/mg_tokenizer.cpp
)
set(CITRUS_MG_CUDA_SOURCES
  src/mg/mg_gpu.cu
)

add_executable(citrus_mg_loader_test
  bench/test_mg_loader.cpp
  ${CITRUS_MG_HOST_SOURCES}
  ${CITRUS_MG_CUDA_SOURCES}
)
set_target_properties(citrus_mg_loader_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_mg_loader_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_mg_loader_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_mg_loader_test PRIVATE citrus_cuda_opts CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_mg_loader_test PRIVATE -pthread)

add_executable(citrus_mg
  src/mg/citrus_mg_main.cpp
  src/mg/mg_dflash.cu
  ${CITRUS_MG_HOST_SOURCES}
  ${CITRUS_MG_CUDA_SOURCES}
)
set_target_properties(citrus_mg PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_mg PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(citrus_mg PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_mg PRIVATE citrus_cuda_opts CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_mg PRIVATE -pthread)

add_executable(citrus_mg_s8_test
  bench/test_mg_s8.cpp
  ${CITRUS_MG_HOST_SOURCES}
  ${CITRUS_MG_CUDA_SOURCES}
)
set_target_properties(citrus_mg_s8_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_mg_s8_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_mg_s8_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_mg_s8_test PRIVATE citrus_cuda_opts CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_mg_s8_test PRIVATE -pthread)

# ---- M3: DFlash-2 drafter self-test / latency benchmark ----
set_source_files_properties(bench/test_mg_dflash.cpp PROPERTIES LANGUAGE CUDA)
add_executable(citrus_mg_dflash_test
  bench/test_mg_dflash.cpp
  src/mg/mg_dflash.cu
  ${CITRUS_MG_HOST_SOURCES}
)
set_target_properties(citrus_mg_dflash_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_mg_dflash_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(citrus_mg_dflash_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_mg_dflash_test PRIVATE citrus_cuda_opts CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_mg_dflash_test PRIVATE -pthread)

# ---- M3/M4: DFlash-2 + Suffix + dynamic vision OpenAI-compatible server ----
add_executable(citrus_mg_server
  src/mg/mg_server.cpp
  src/mg/mg_backend.cpp
  src/mg/mg_dflash.cu
  src/mg/mg_vision.cu
  ${CITRUS_MG_HOST_SOURCES}
  ${CITRUS_MG_CUDA_SOURCES}
)
set_target_properties(citrus_mg_server PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_mg_server PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(citrus_mg_server PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_mg_server PRIVATE citrus_cuda_opts citrus_http_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_mg_server PRIVATE -pthread)

# ---- M4: Muse Glimmer dynamic vision encoder test / 0-MiB-idle-VRAM gate ----
set_source_files_properties(bench/test_mg_vision.cpp PROPERTIES LANGUAGE CUDA)
add_executable(citrus_mg_vision_test
  bench/test_mg_vision.cpp
  src/mg/mg_vision.cu
)
set_target_properties(citrus_mg_vision_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_mg_vision_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(citrus_mg_vision_test PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_mg_vision_test PRIVATE citrus_cuda_opts citrus_http_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_mg_vision_test PRIVATE -pthread)

endif()  # CITRUS_ENABLE_CUDA
