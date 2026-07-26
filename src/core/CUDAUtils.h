// ztensor/core/CUDAUtils.h
//
// Cross-execution-space annotations and CUDA helpers. Modeled on Open3D's
// open3d/core/CUDAUtils.h, trimmed to what phase 3 (CPU) needs: only the
// ZT_HOST_DEVICE annotation, which is a no-op off CUDA. The RAII device scope,
// stream accessor, and ZT_CUDA_CHECK macros arrive with the CUDA backend in
// phase 4.

#pragma once

// Mark a function/lambda callable from both host and device. On the CPU build
// this expands to nothing; under NVCC it becomes __host__ __device__. Kernel
// code (Indexer methods, element functors) is written against this so the same
// source compiles for both backends.
#ifdef __CUDACC__
#define ZT_HOST_DEVICE __host__ __device__
#else
#define ZT_HOST_DEVICE
#endif
