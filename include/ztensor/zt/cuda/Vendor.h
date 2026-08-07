// ztensor/zt/cuda/Vendor.h
//
// Single GPU-vendor selection header. Every translation unit that today
// `#include`s <cuda_runtime.h> (and the one that includes <cublas_v2.h>)
// instead includes this header. It then resolves to the right vendor's
// runtime + BLAS headers and, for the HIP/ROCm backend, applies the
// `cuda*`/`cublas*` -> `hip*`/`hipblas*` symbol remap that lets the existing
// CUDA sources compile unchanged as HIP.
//
// This mirrors ggml's vendors/{cuda.h,hip.h} + common.cuh selection (no
// hipify tool: the same .cu files are compiled as HIP via enable_language(HIP),
// and a macro shim translates the NVIDIA-spelled symbols). ztensor's GPU
// surface is far smaller than ggml's (one <<<>>> launch site, no warp
// intrinsics, no shared memory, no driver/VMM/graph API, no PTX), so the shim
// below only remaps the symbols ztensor actually uses.
//
// Build modes (mutually exclusive, set by CMake):
//   * BUILD_CUDA_MODULE — NVIDIA CUDA. Includes the CUDA headers verbatim;
//     no remapping. Identical to the pre-HIP behavior, just centralized.
//   * BUILD_HIP_MODULE  — AMD HIP/ROCm. CMake also defines BUILD_CUDA_MODULE
//     so the existing #ifdef BUILD_CUDA_MODULE dispatch code compiles; this
//     header's HIP branch is what selects the hip runtime + the remap.
//   * BUILD_MUSA_MODULE — Moore Threads MUSA. Same reuse model as HIP: CMake
//     also defines BUILD_CUDA_MODULE so the existing dispatch compiles, and
//     this header's MUSA branch selects the musa runtime + the cuda*/cublas*
//     -> musa*/mublas* remap. Modeled on ggml's vendors/musa.h. Unlike HIP,
//     MUSA is driven by CMake's CXX language: the .cu files are compiled as
//     CXX by Moore Threads' clang (mcc/clang++) with `-x musa`, which defines
//     __MUSACC__ (not __CUDACC__) in device TUs — every kernel-syntax guard
//     therefore accepts __CUDACC__ || __HIPCC__ || __MUSACC__.

#pragma once

#if defined(BUILD_HIP_MODULE)
// ============================================================================
// AMD HIP / ROCm
// ============================================================================
// Suppress the deprecated masked warp-sync builtins; HIP's shuffles take no
// mask. (ztensor uses no warp builtins today, but define it for parity with
// ggml and to silence any transitive header use.)
#define HIP_DISABLE_WARP_SYNC_BUILTINS 1

// Runtime + BLAS only. The fp16/bf16 *device-type* headers (<hip/hip_fp16.h>,
// <hip/hip_bf16.h>) are deliberately NOT included here: hip_bf16.h requires the
// __bf16 compiler builtin, which only hip-clang (defining __HIPCC__) provides —
// plain host g++ lacks it, and these macros are expanded in host .cpp TUs. The
// device half/bf16 interop is pulled in by Half.h / BFloat16.h, gated on
// __HIPCC__, so it only reaches the kernel .cu TUs (compiled by hip-clang).
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#if !defined(__HIP_PLATFORM_AMD__)
#error "ztensor HIP backend supports only AMD targets (__HIP_PLATFORM_AMD__)"
#endif

// CUDART_VERSION is CUDA's runtime-version macro, used in CudaMemoryPool.cpp
// (gates the cudaMallocAsync pool path: #if CUDART_VERSION >= 11020) and logged
// by the pool. HIP has no such macro, so synthesize one. ROCm 7.x supports
// hipMallocAsync, so the async path must always be enabled; pick a CUDA-12-era
// value (>= 11020 AND >= 12000) so every existing guard lights up correctly.
// (MatMulCUDA.cu's #elif CUDART_VERSION >= 12000 is already short-circuited by
// its #if defined(__HIPCC__) branch, but this keeps the value consistent.)
#ifndef CUDART_VERSION
#define CUDART_VERSION 12000
#endif

// ----------------------------------------------------------------------------
// Runtime API: cuda* -> hip*
// ----------------------------------------------------------------------------
#define cudaDeviceGetDefaultMemPool hipDeviceGetDefaultMemPool
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaError_t hipError_t
#define cudaErrorNotReady hipErrorNotReady
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeAsync hipFreeAsync
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetErrorName hipGetErrorName
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaMalloc hipMalloc
#define cudaMallocAsync hipMallocAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemPool_t hipMemPool_t
#define cudaMemPoolAttrReleaseThreshold hipMemPoolAttrReleaseThreshold
#define cudaMemPoolAttrReservedMemCurrent hipMemPoolAttrReservedMemCurrent
#define cudaMemPoolAttrUsedMemCurrent hipMemPoolAttrUsedMemCurrent
#define cudaMemPoolGetAttribute hipMemPoolGetAttribute
#define cudaMemPoolSetAttribute hipMemPoolSetAttribute
#define cudaMemPoolTrimTo hipMemPoolTrimTo
#define cudaMemset hipMemset
#define cudaSetDevice hipSetDevice
#define cudaStreamCreate hipStreamCreate
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

// ----------------------------------------------------------------------------
// cuBLAS -> hipBLAS
// ----------------------------------------------------------------------------
#define cublasCreate_v2 hipblasCreate
#define cublasGemmEx hipblasGemmEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#define cublasHandle_t hipblasHandle_t
#define cublasSetStream_v2 hipblasSetStream
#define cublasStatus_t hipblasStatus_t
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUDA_R_16BF HIPBLAS_R_16B
#define CUDA_R_16F HIPBLAS_R_16F
#define CUDA_R_32F HIPBLAS_R_32F
#define CUDA_R_64F HIPBLAS_R_64F

// Compute-type enums. hipBLAS gained the HIPBLAS_COMPUTE_* /
// hipblasComputeType_t surface in HIP 6.5. ROCm 7.x has it; the guard keeps
// older toolkits on the R_* fallback (cf. ggml vendors/hip.h).
#if defined(HIP_VERSION) && (HIP_VERSION >= 60500000)
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
// cuBLAS's _FAST_16F / _FAST_16BF compute types request the fast (tensor-core)
// float-accumulate path for fp16/bf16 inputs. hipBLAS *defines* the matching
// HIPBLAS_COMPUTE_32F_FAST_16F (=4) / _FAST_16BF (=5) enums (in
// hipblas-common.h), but they are absent from hipBLAS Gemm's supported
// compute-type table (hipblas.h lists only COMPUTE_16F/32F/64F/32I), so the
// call returns HIPBLAS_STATUS_NOT_SUPPORTED for fp16/bf16 inputs (verified:
// MMHalf / MMBFloat16 fail on gfx1103). Map both to plain HIPBLAS_COMPUTE_32F
// — fp16/bf16 inputs with float32 accumulate, numerically identical to the
// intent; HIPBLAS_GEMM_DEFAULT still selects the fastest kernel on the device.
#define CUBLAS_COMPUTE_32F_FAST_16F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_FAST_16BF HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_64F HIPBLAS_COMPUTE_64F
#define cublasComputeType_t hipblasComputeType_t
#define cudaDataType_t hipDataType
#else
#define CUBLAS_COMPUTE_32F HIPBLAS_R_32F
#define CUBLAS_COMPUTE_32F_FAST_16F HIPBLAS_R_32F
#define CUBLAS_COMPUTE_32F_FAST_16BF HIPBLAS_R_32F
#define CUBLAS_COMPUTE_64F HIPBLAS_R_64F
#define cublasComputeType_t hipblasDatatype_t
#define cudaDataType_t hipblasDatatype_t
#endif

#elif defined(BUILD_MUSA_MODULE)
// ============================================================================
// Moore Threads MUSA
// ============================================================================
// Runtime + BLAS only. The fp16/bf16 *device-type* headers (<musa_fp16.h>,
// <musa_bf16.h>) are deliberately NOT included here, mirroring the HIP branch:
// musa_bf16.h pulls in device-only intrinsics (and the __mt_bfloat16 type) that
// must not reach host .cpp translation units. Vendor.h is included by host
// .cpp files (compiled by Moore Threads' clang WITHOUT -x musa, so __MUSACC__
// is undefined); the device half/bf16 interop is pulled in by Half.h /
// BFloat16.h, gated on __MUSACC__, so it only reaches the kernel .cu TUs
// (compiled by mcc/clang++ with -x musa, where __MUSACC__ is defined).
#include <mublas.h>
#include <musa_runtime.h>

// CUDART_VERSION is CUDA's runtime-version macro, gated on in
// CudaMemoryPool.cpp
// (#if CUDART_VERSION >= 11020, the cudaMallocAsync / mem-pool path) and logged
// by the pool. MUSA has no such macro, so synthesize one.
//
// Why CUDART_VERSION >= 11020 stays ON under MUSA (the async path is compiled,
// not #if'd out): MUSA 4.3's async mem-pool family is only PARTIALLY usable
// (verified in musa_runtime_api.h + `nm -D libmusart.so`) —
//   * musaMallocFromPoolAsync           declared AND exported (usable alone)
//   * musaMallocAsync / musaFreeAsync   declared in the header, NOT exported
//                                       -> would LINK-fail, not compile-fail
//   * musaDeviceGetDefaultMemPool /
//     musaMemPool{Get,Set}Attribute /
//     musaMemPoolTrimTo                 only commented-out `// extern` stubs;
//                                       no declaration, not exported
// The pool flow is unusable as a whole: there is no way to OBTAIN or configure
// a musaMemPool_t (GetDefaultMemPool / SetAttribute missing), and even the
// stream-only musaMallocAsync / musaFreeAsync don't link. But the bucketed pool
// in SizeBucketedPool.hpp threads cudaMallocAsync / cudaFreeAsync through
// UNGATED code, so the async tiers can't simply be compiled out. Keeping
// CUDART_VERSION >= 11020 lets those tiers compile unchanged; the six cuda*
// async/pool symbols are then backed by the inline async->sync shims at the
// bottom of this branch, which route alloc/free onto the real, exported sync
// musaMalloc / musaFree (dropping the stream — a sync free is immediately
// complete, so correct, just non-concurrent) and turn the pool query/management
// calls into benign no-ops. Net effect: ztensor's four-tier allocator source is
// untouched; under MUSA the "async" path simply runs synchronously. (Revisit
// when a future MUSA SDK exports GetDefaultMemPool + the attribute/trim
// family.)
#ifndef CUDART_VERSION
#define CUDART_VERSION 11020
#endif

// ----------------------------------------------------------------------------
// Runtime API: cuda* -> musa*
// ----------------------------------------------------------------------------
// The six async mem-pool symbols (cudaMallocAsync, cudaFreeAsync,
// cudaDeviceGetDefaultMemPool, cudaMemPool{Get,Set}Attribute,
// cudaMemPoolTrimTo) are intentionally NOT #define'd here: MUSA 4.3 does not
// export their musa* counterparts. They are provided as inline async->sync
// shims at the bottom of this branch. Every other cuda* symbol ztensor uses
// maps directly to a real musa* runtime symbol.
#define cudaDeviceSynchronize musaDeviceSynchronize
#define cudaError_t musaError_t
#define cudaErrorNotReady musaErrorNotReady
#define cudaEventCreate musaEventCreate
#define cudaEventCreateWithFlags musaEventCreateWithFlags
#define cudaEventDestroy musaEventDestroy
#define cudaEventDisableTiming musaEventDisableTiming
#define cudaEventQuery musaEventQuery
#define cudaEventRecord musaEventRecord
#define cudaEvent_t musaEvent_t
#define cudaFree musaFree
#define cudaGetDevice musaGetDevice
#define cudaGetDeviceCount musaGetDeviceCount
#define cudaGetDeviceProperties musaGetDeviceProperties
#define cudaDeviceProp musaDeviceProp
#define cudaGetErrorName musaGetErrorName
#define cudaGetErrorString musaGetErrorString
#define cudaGetLastError musaGetLastError
#define cudaMalloc musaMalloc
#define cudaMemcpyAsync musaMemcpyAsync
#define cudaMemcpyDeviceToDevice musaMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost musaMemcpyDeviceToHost
#define cudaMemcpyHostToDevice musaMemcpyHostToDevice
#define cudaMemGetInfo musaMemGetInfo
#define cudaMemPool_t musaMemPool_t
#define cudaMemPoolAttrReleaseThreshold musaMemPoolAttrReleaseThreshold
#define cudaMemPoolAttrReservedMemCurrent musaMemPoolAttrReservedMemCurrent
#define cudaMemPoolAttrUsedMemCurrent musaMemPoolAttrUsedMemCurrent
#define cudaMemset musaMemset
#define cudaSetDevice musaSetDevice
#define cudaStreamCreate musaStreamCreate
#define cudaStreamDestroy musaStreamDestroy
#define cudaStreamSynchronize musaStreamSynchronize
#define cudaStreamWaitEvent musaStreamWaitEvent
#define cudaStream_t musaStream_t
#define cudaSuccess musaSuccess

// ----------------------------------------------------------------------------
// cuBLAS -> muBLAS
// ----------------------------------------------------------------------------
// ztensor calls the cuBLAS v2 entry points (cublasCreate_v2 /
// cublasSetStream_v2); mublas ships the unversioned spellings (mublasCreate /
// mublasSetStream), so map the _v2 names to those. The mublas stream type is
// MUstream, which is the same MUstream_st* typedef as musaStream_t, so
// cudaStream_t passes through cleanly.
#define cublasCreate_v2 mublasCreate
#define cublasGemmEx mublasGemmEx
#define cublasGemmStridedBatchedEx mublasGemmStridedBatchedEx
#define cublasHandle_t mublasHandle_t
#define cublasSetStream_v2 mublasSetStream
#define cublasStatus_t mublasStatus_t
#define CUBLAS_GEMM_DEFAULT MUBLAS_GEMM_DEFAULT
#define CUBLAS_OP_N MUBLAS_OP_N
#define CUBLAS_OP_T MUBLAS_OP_T
#define CUBLAS_STATUS_SUCCESS MUBLAS_STATUS_SUCCESS
#define CUDA_R_16BF MUSA_R_16BF
#define CUDA_R_16F MUSA_R_16F
#define CUDA_R_32F MUSA_R_32F
#define CUDA_R_64F MUSA_R_64F

// Compute-type enums. Unlike hipBLAS, muBLAS defines the full
// MUBLAS_COMPUTE_32F_FAST_16F / _FAST_16BF surface (mublas_types.h), so the
// fast (tensor-core) float-accumulate path for fp16/bf16 maps directly — no
// fallback to plain MUBLAS_COMPUTE_32F is needed. MUSA 4.x always has the
// mublasComputeType_t surface, so no version guard (cf. the HIP branch's
// HIP_VERSION >= 60500000 guard).
#define CUBLAS_COMPUTE_32F MUBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_FAST_16F MUBLAS_COMPUTE_32F_FAST_16F
#define CUBLAS_COMPUTE_32F_FAST_16BF MUBLAS_COMPUTE_32F_FAST_16BF
#define CUBLAS_COMPUTE_64F MUBLAS_COMPUTE_64F
#define cublasComputeType_t mublasComputeType_t
#define cudaDataType_t musaDataType_t

// ----------------------------------------------------------------------------
// Async mem-pool API shims
// ----------------------------------------------------------------------------
// MUSA 4.3's async mem-pool family is only partially usable (see the
// CUDART_VERSION note above): the four pool-management symbols
// (musaDeviceGetDefaultMemPool, musaMemPool{Get,Set}Attribute,
// musaMemPoolTrimTo) have no declaration at all, and musaMallocAsync /
// musaFreeAsync are declared but not exported. So these cuda* names are NOT
// #define'd onto musa* names (those would not compile/link); they are provided
// as inline async->sync shims. All macros above are resolved first, so these
// signatures see cudaError_t -> musaError_t, cudaStream_t -> musaStream_t,
// cudaMemPool_t -> musaMemPool_t (a real MUSA type). `static inline` gives each
// including TU its own copy (no ODR clash across the many TUs that include this
// header) and stays quiet under -Wunused-function (clang does not warn on
// unused inline functions), so -Werror host builds are unaffected even when a
// TU pulls in Vendor.h only for the runtime macros. Alloc/free route onto the
// real, exported sync musaMalloc / musaFree (the stream arg is dropped: a
// synchronous free completes immediately, which is correct, just not concurrent
// with other stream work). The pool query/management calls are benign no-ops:
// cudaDeviceGetDefaultMemPool hands back a non-null sentinel so the callers'
// "is the pool supported?" checks read as yes, and the attribute getters zero
// their out-param so the pool-stats logging reads 0 (honest: the shimmed "pool"
// tracks nothing). Trim/set are discarded.
static inline cudaError_t cudaMallocAsync(void** devptr,
                                          size_t size,
                                          cudaStream_t) {
    return musaMalloc(devptr, size);
}
static inline cudaError_t cudaFreeAsync(void* devptr, cudaStream_t) {
    return musaFree(devptr);
}
static inline cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* pool,
                                                      int) {
    if (pool) {
        *pool = reinterpret_cast<cudaMemPool_t>(1);  // non-null sentinel
    }
    return cudaSuccess;
}
static inline cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t,
                                                  int,
                                                  void* value) {
    if (value) {
        *static_cast<size_t*>(value) = 0;
    }
    return cudaSuccess;
}
static inline cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t,
                                                  int,
                                                  const void*) {
    return cudaSuccess;
}
static inline cudaError_t cudaMemPoolTrimTo(cudaMemPool_t, size_t) {
    return cudaSuccess;
}

#elif defined(BUILD_CUDA_MODULE)
// ============================================================================
// NVIDIA CUDA (centralized includes; no symbol remapping)
// ============================================================================
#include <cublas_v2.h>
#include <cuda_runtime.h>

#else
#error \
    "ztensor/zt/cuda/Vendor.h included without BUILD_CUDA_MODULE, BUILD_HIP_MODULE, or BUILD_MUSA_MODULE"
#endif
