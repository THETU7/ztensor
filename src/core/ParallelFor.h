// ztensor/core/ParallelFor.h
//
// The single parallel primitive backing every element-wise and reduction op.
// Modeled on Open3D's open3d/core/ParallelFor.h.
//
//   template <typename func_t>
//   void ParallelFor(const Device& device, int64_t n, const func_t& func);
//
// CPU path: an OpenMP `parallel for` over [0, n). The CUDA grid-stride kernel
// (ElementWiseKernel_ / ParallelForCUDA_) is added in phase 4 behind
// #ifdef __CUDACC__; the same template API is used by both backends, so kernels
// are written once.
//
// `func` takes an int64_t workload index and returns void. Capture only what
// each workload needs (by value where a kernel may run on both host and
// device).

#pragma once

#include <cstdint>

#include "ztensor/zt/Device.h"
#include "ztensor/zt/utility/Log.h"

namespace zt::core {

// Estimate the number of worker threads for CPU parallel regions. Wraps
// omp_get_max_threads() when OpenMP is linked, else 1 (serial).
int EstimateMaxThreads();

// True iff the calling thread is inside an active OpenMP parallel region. The
// reduction engine uses this to avoid nested parallelism.
bool InParallel();

// Run func(i) for i in [0, n) on `device`. No-op for n <= 0.
template<typename func_t>
void ParallelFor(const Device& device, int64_t n, const func_t& func) {
#ifdef __CUDACC__
    ParallelForCUDA_(device, n, func);  // phase 4
#else
    if (!device.is_cpu()) {
        ZT_LOG_ERROR("ParallelFor(CPU): device {} is not CPU", device.string());
    }
    if (n <= 0) {
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for num_threads(EstimateMaxThreads())
#endif
    for (int64_t i = 0; i < n; ++i) {
        func(i);
    }
#endif
}

}  // namespace zt::core
