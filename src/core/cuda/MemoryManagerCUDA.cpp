// ztensor/core/MemoryManagerCUDA.cu
//
// CUDA backend for zt::MemoryManager. Provides the CUDA_Malloc / CUDA_Free /
// CUDA_Memcpy{H2D,D2H,D2D} functions declared (forward) in MemoryManager.cpp
// and dispatched from the MemoryManager facade when BUILD_CUDA_MODULE is on.
//
// CUDA_Malloc / CUDA_Free are thin shims over CudaMemoryPool (§8.5.E E-3c) —
// the four-tier caching allocator (slab → bucketed → cudaMallocAsync →
// cudaMalloc).  The Memcpy functions are unchanged (they are not pooled).
//
// Compiled only under BUILD_CUDA_MODULE.

#include <cstddef>

#include "core/cuda/CUDAUtils.h"       // cuda::GetStream, CUDAScopedDevice, ZT_CUDA_CHECK
#include "core/cuda/CudaMemoryPool.h"  // CudaMemoryPool::instance()

namespace zt {
namespace {

// Guard that pins the current device to `device_index` for the duration of a
// call. Asserts the device exists first.
struct ScopedDevice {
    CUDAScopedDevice guard;
    explicit ScopedDevice(int device_index) : guard(device_index) {}
};

}  // namespace

// ── Allocation / free ────────────────────────────────────────────────────────

void* CUDA_Malloc(std::size_t byte_size, int device_index) {
    ScopedDevice scoped(device_index);
    if (byte_size == 0) {
        return nullptr;
    }
    return CudaMemoryPool::instance().allocate(
        byte_size, cuda::GetCurrentStream());
}

void CUDA_Free(void* ptr, int device_index) {
    if (ptr == nullptr) {
        return;
    }
    ScopedDevice scoped(device_index);
    CudaMemoryPool::instance().deallocate(ptr, cuda::GetCurrentStream());
}

// ── Copies ───────────────────────────────────────────────────────────────────
// All copies are asynchronous on the current thread-local stream
// (cuda::GetStream()). The host memory touched by H2D/D2H must therefore not
// be reused until the stream is idle; ztensor's MemoryManager facade does no
// synchronization, so callers that need the data ready must cuda::Synchronize()
// themselves (Tensor::copy_ between host-visible transfers relies on the
// synchronous-looking API the facade provides; the CUDA runtime serializes on
// the default stream).

void CUDA_MemcpyH2D(void* dst,
                    const void* src,
                    std::size_t n,
                    int device_index) {
    ScopedDevice scoped(device_index);
    ZT_CUDA_CHECK(cudaMemcpyAsync(
        dst, src, n, cudaMemcpyHostToDevice, cuda::GetStream()));
}

void CUDA_MemcpyD2H(void* dst,
                    const void* src,
                    std::size_t n,
                    int device_index) {
    ScopedDevice scoped(device_index);
    ZT_CUDA_CHECK(cudaMemcpyAsync(
        dst, src, n, cudaMemcpyDeviceToHost, cuda::GetStream()));
}

void CUDA_MemcpyD2D(void* dst,
                    const void* src,
                    std::size_t n,
                    int device_index) {
    ScopedDevice scoped(device_index);
    ZT_CUDA_CHECK(cudaMemcpyAsync(
        dst, src, n, cudaMemcpyDeviceToDevice, cuda::GetStream()));
}

}  // namespace zt
