# ----------------------------------------------------------------------------
# Tests
#
# GoogleTest-driven. The framework is discovered through the system install
# via find_package (CONFIG); we deliberately do NOT FetchContent/vendor gtest.
# `gtest_discover_tests` registers each TEST() as its own ctest entry, so a
# failure is reported at the case granularity.
#
# Test source files are organized by module:
#   test_main.cpp          — shared main() (Logger::Init + RUN_ALL_TESTS)
#   test_core_types.cpp    — ScalarType, Device, SmallVector, ArrayRef, Scalar,
#                             TensorKey, TensorOptions
#   test_blob.cpp          — Blob: ownership modes, counting deleter
#   test_tensor_creation.cpp — factories: empty, zeros, ones, full, eye, arange,
#                               from_blob, *_like
#   test_construct.cpp     — cat/stack/hstack/vstack/dstack, split/chunk,
#                            repeat/tile, linspace/logspace (DESIGN §8.6.C)
#   test_tensor_views.cpp  — view, reshape, transpose, permute, squeeze,
#                             unsqueeze, flatten, slice, expand
#   test_tensor_copy.cpp   — clone, copy_, to()
#   test_tensor_assignment.cpp — lvalue shallow, move, rvalue deep, default ctor
#   test_element_wise.cpp  — BinaryEW (+-*/), UnaryEW (neg), comparisons (== !=
#                             < <= > >=), broadcasting, type promotion, inplace
#   test_reduction.cpp     — sum, mean, max, min (full + per-axis, keepdim)
#   test_index.cpp         — basic indexing (int, slice, mixed), advanced
#                             (int64 tensor, boolean mask, broadcast),
#                             index_put_, operator[]
#   test_half.cpp          — Half (float16) type: conversion, arithmetic, tensor
#   test_bfloat16.cpp      — BFloat16 type: conversion, arithmetic, tensor
#   test_cuda.cpp          — CUDA backend (only compiled with BUILD_CUDA_MODULE)
# ----------------------------------------------------------------------------

find_package(GTest CONFIG REQUIRED)

set(ZT_TEST_SOURCES
    test_main.cpp
    test_core_types.cpp
    test_blob.cpp
    test_construct.cpp
    test_tensor_creation.cpp
    test_tensor_views.cpp
    test_tensor_copy.cpp
    test_tensor_assignment.cpp
    test_element_wise.cpp
    test_unary_math.cpp
    test_binary_math.cpp
    test_reduction.cpp
    test_index.cpp
    test_half.cpp
    test_bfloat16.cpp
    test_matmul.cpp
    test_rand.cpp
    test_scan.cpp
    test_dlpack.cpp
    test_eigen_convert.cpp
    test_cuda.cpp
)

add_executable(zt_sanity_test ${ZT_TEST_SOURCES})
target_link_libraries(zt_sanity_test PRIVATE zt::ztensor zt::ztensor_eigen GTest::gtest)
target_include_directories(zt_sanity_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
zt_target_set_warnings(zt_sanity_test)

# GPU-runtime-specific tests that use the runtime API (cudaStream_t /
# cudaEvent_t, macro-remapped to hipStream_t / hipEvent_t under HIP) directly.
# Compiled by the host compiler; they pull the GPU runtime headers in
# transitively via ztensor's vendor header. Linked against the CUDA runtime
# (CUDA) or the HIP host runtime (HIP) for include paths + symbols, since
# ztensor links its GPU runtime PRIVATE.
if(BUILD_CUDA_MODULE OR BUILD_HIP_MODULE)
    target_sources(zt_sanity_test PRIVATE
        test_cuda_stream.cpp
        test_cuda_memory_pool.cpp)
    if(BUILD_CUDA_MODULE)
        target_link_libraries(zt_sanity_test PRIVATE CUDA::cudart)
    else()
        target_link_libraries(zt_sanity_test PRIVATE hip::host)
    endif()
    add_executable(zt_cuda_pool_exit_test test_cuda_pool_exit.cpp)
    target_link_libraries(zt_cuda_pool_exit_test PRIVATE zt::ztensor)
    zt_target_set_warnings(zt_cuda_pool_exit_test)
    add_test(NAME CudaMemPool.ProcessExit COMMAND zt_cuda_pool_exit_test)
endif()

include(GoogleTest)
gtest_discover_tests(zt_sanity_test)

if(ZT_ENABLE_COVERAGE)
    zt_add_coverage_target(zt_sanity_test)
endif()
