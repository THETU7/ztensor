// ztensor/kernel/ScanCUDA.cu
//
// CUDA Scan kernel.
//
// CUDA uses a device scan for contiguous 1-D Int64 sums. The CPU fallback
// preserves the existing semantics for other scans and the HIP backend.

#include "ztensor/zt/cuda/Guard.h"

#include "kernel/Scan.h"

#ifndef BUILD_HIP_MODULE
#include <cstddef>
#include <cstdint>
#include <limits>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include <cub/device/device_scan.cuh>
#endif

namespace zt {
namespace kernel {

void ScanCUDA(const Tensor& src, Tensor& dst, int64_t dim, ScanOpCode op) {
    if (src.numel() == 0) {
        return;
    }
    CUDAScopedDevice scoped(dst.device());

#ifndef BUILD_HIP_MODULE
    // CUDA 11.8's CUB takes a signed int item count.
    if (op == ScanOpCode::CumSum && src.scalar_type() == kLong &&
        src.dim() == 1 && src.is_contiguous() &&
        src.numel() <= std::numeric_limits<int>::max()) {
        const int count = static_cast<int>(src.numel());
        const auto* input = src.data_ptr<int64_t>();
        auto* output = dst.data_ptr<int64_t>();
        const auto stream = cuda::GetStream();
        std::size_t bytes = 0;
        ZT_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            nullptr, bytes, input, output, count, stream));
        Tensor scratch =
            empty({static_cast<int64_t>(bytes)}, dst.options().dtype(kByte));
        ZT_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            scratch.data_ptr(), bytes, input, output, count, stream));
        return;
    }
#endif

    Tensor src_cpu = src.cpu();
    Tensor dst_cpu = src_cpu.clone();  // same shape/dtype as src
    ScanCPU(src_cpu, dst_cpu, dim, op);
    dst.copy_(dst_cpu);
}

}  // namespace kernel
}  // namespace zt
