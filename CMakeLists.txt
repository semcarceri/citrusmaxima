cmake_minimum_required(VERSION 3.24)
project(CitrusMaxima LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Phase 8F: configurable multi-arch CUDA fatbin. Default "86" keeps fast dev
# builds; pass -DCITRUS_CUDA_ARCHS="80;86;89;90;120" for a consumer-GPU fatbin.
set(CITRUS_CUDA_ARCHS "86" CACHE STRING "CUDA fatbin architectures (semicolon-separated, e.g. 80;86;89;90;120)")
set(CMAKE_CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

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

set(CITRUS_HOST_SOURCES
  src/vision/image_io.cpp
  src/vision/vision_model.cpp
  src/vision/multimodal.cpp
  src/format/gguf_loader.cpp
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
target_link_libraries(citrus_host PUBLIC Threads::Threads CUDA::cudart PRIVATE CUDA::cuda_driver)

# Phase 8E O2: elastic KV VMM allocator + lendable expert-tail unit test.
add_executable(citrus_elastic_kv_test bench/test_elastic_kv.cpp)
set_target_properties(citrus_elastic_kv_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_elastic_kv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_elastic_kv_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_elastic_kv_test PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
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
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-O3,-v --expt-relaxed-constexpr
    -Xcompiler=-O3,-mavx2,-mfma,-mf16c,-fno-math-errno,-pthread>
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_p1_micro PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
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
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-O3,-v --expt-relaxed-constexpr
    -Xcompiler=-O3,-mavx2,-mfma,-mf16c,-fno-math-errno,-pthread>
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_p2a_test PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_p2a_test PRIVATE -pthread)

# Phase 5E-1A: MTP schema + 6-bit EXL3 host dequant + layer-40 cold engine + planner budget.
add_executable(citrus_p5e1a_test bench/test_p5e1a_units.cpp)
set_target_properties(citrus_p5e1a_test PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_p5e1a_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_p5e1a_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_p5e1a_test PRIVATE citrus_host CUDA::cudart Threads::Threads)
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
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-O3,-v --expt-relaxed-constexpr
    -Xcompiler=-O3,-mavx2,-mfma,-mf16c,-fno-math-errno,-pthread>
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_p5e1b_test PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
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
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-O3,-v --expt-relaxed-constexpr
    -Xcompiler=-O3,-mavx2,-mfma,-mf16c,-fno-math-errno,-pthread>
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_bench_draft PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_bench_draft PRIVATE -pthread)

add_executable(citrus_cli
  src/cli/citrus_cli.cpp
  src/server/tokenizer.cpp
  src/vision/vision_encoder.cu
  src/runtime/citrus_engine.cu
  ${CITRUS_ALL_CUDA_SOURCES}
)
set_target_properties(citrus_cli PROPERTIES CUDA_ARCHITECTURES "${CITRUS_CUDA_ARCHS}")
target_include_directories(citrus_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_cli PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-O3,-v --expt-relaxed-constexpr
    -Xcompiler=-O3,-mavx2,-mfma,-mf16c,-fno-math-errno,-pthread>
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_cli PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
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
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-O3,-v --expt-relaxed-constexpr
    -Xcompiler=-O3,-mavx2,-mfma,-mf16c,-fno-math-errno,-pthread>
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_gguf_test PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_gguf_test PRIVATE -pthread)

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
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-O3,-v --expt-relaxed-constexpr
    -Xcompiler=-O3,-mavx2,-mfma,-mf16c,-fno-math-errno,-pthread>
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_vision_test PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_vision_test PRIVATE -pthread)

# ---- Phase 11/8V: OpenAI-compatible server with multimodal support ----
add_executable(citrus_server
  src/server/citrus_server_main.cpp
  src/server/http_server.cpp
  src/server/tokenizer.cpp
  src/server/prefix_anchor_cache.cpp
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
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-O3,-v --expt-relaxed-constexpr
    -Xcompiler=-O3,-mavx2,-mfma,-mf16c,-fno-math-errno,-pthread>
  $<$<COMPILE_LANGUAGE:CXX>:${CITRUS_HOST_CPU_FLAGS}>
)
target_link_libraries(citrus_server PRIVATE citrus_host CUDA::cudart CUDA::cuda_driver Threads::Threads)
target_link_options(citrus_server PRIVATE -pthread)

# ---- Phase 11A/8V: standalone host-only OpenAI server wire-format test ----
add_executable(citrus_server_host_test
  src/server/test_server_host.cpp
  src/server/tokenizer.cpp
  src/server/prefix_anchor_cache.cpp
  src/server/http_server.cpp
)
target_include_directories(citrus_server_host_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(citrus_server_host_test PRIVATE ${CITRUS_HOST_CPU_FLAGS})
target_link_libraries(citrus_server_host_test PRIVATE Threads::Threads)
target_link_options(citrus_server_host_test PRIVATE -pthread)
