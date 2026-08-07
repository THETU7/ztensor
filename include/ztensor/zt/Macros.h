// ztensor/zt/Macros.h
//
// Common compiler annotations shared across public and internal headers
// (formerly defined in the internal CUDAUtils.h; now public so no header
// needs to pull in private implementation details).

#pragma once

// Mark a function/lambda callable from both host and device. Under NVCC,
// hip-clang (HIP), or mcc/Moore Threads clang (MUSA) this expands to
// __host__ __device__; otherwise it is a no-op. hip-clang defines __HIPCC__
// and mcc defines __MUSACC__ (neither defines __CUDACC__), so accept any.
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__MUSACC__)
#define ZT_HOST_DEVICE __host__ __device__
#else
#define ZT_HOST_DEVICE
#endif
