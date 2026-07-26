# ----------------------------------------------------------------------------
# ztensor library
# ----------------------------------------------------------------------------

# Public headers.
set(_zt_public_headers
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/ScalarType.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/Scalar.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/Layout.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/MemoryFormat.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/Device.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/TensorOptions.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/ArrayRef.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/SmallVector.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/Blob.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/Tensor.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/TensorFactories.h
    ${CMAKE_SOURCE_DIR}/include/ztensor/zt/utility/Log.h
)

# Core sources (CPU-only for now; CUDA sources added in phase 4).
set(_zt_sources
    core/ScalarType.cpp
    core/Device.cpp
    core/TensorOptions.cpp
    core/Blob.cpp
    core/MemoryManager.cpp
    core/Tensor.cpp
    core/Indexer.cpp
    core/ParallelFor.cpp
    kernel/Fill.cpp
    kernel/FillCPU.cpp
    kernel/BinaryEW.cpp
    kernel/BinaryEWCPU.cpp
    kernel/UnaryEW.cpp
    kernel/UnaryEWCPU.cpp
    kernel/Reduction.cpp
    kernel/ReductionCPU.cpp
    factory/TensorFactories.cpp
    utility/Log.cpp
)

add_library(ztensor ${_zt_sources})
add_library(zt::ztensor ALIAS ztensor)

target_include_directories(ztensor
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_SOURCE_DIR}/src
)

# spdlog: consumers of public Log.h also need it -> PUBLIC.
target_link_libraries(ztensor PUBLIC spdlog::spdlog)

# OpenMP backs the CPU ParallelFor. ParallelFor degrades to serial when it is
# unavailable, so the find is QUIET and the link conditional.
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(ztensor PRIVATE OpenMP::OpenMP_CXX)
endif()

target_compile_features(ztensor PUBLIC cxx_std_17)

# Propagate BUILD_CUDA_MODULE so headers can #ifdef on it.
target_compile_definitions(ztensor PUBLIC
    $<$<BOOL:${BUILD_CUDA_MODULE}>:BUILD_CUDA_MODULE>)

# Version info as compile definitions (usable from Log / build info).
target_compile_definitions(ztensor PUBLIC
    ZT_VERSION="${PROJECT_VERSION}")

# Strict warnings.
zt_target_set_warnings(ztensor)

# Group the public headers in IDEs.
source_group(TREE ${CMAKE_SOURCE_DIR}/include FILES ${_zt_public_headers})
