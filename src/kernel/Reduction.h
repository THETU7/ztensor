// ztensor/kernel/Reduction.h
//
// Reduction kernel (Sum / Mean / Min / Max) over arbitrary axes. The CPU path
// is a serial scatter-reduce seeded with the op's identity; Mean accumulates as
// Sum and scales by 1/reduction_count afterwards.

#pragma once

#include <cstdint>

#include "ztensor/zt/Tensor.h"

namespace zt::kernel {

enum class ReductionOpCode : std::uint8_t {
    Sum,
    Mean,  // Sum + post-scale by 1/reduction_count.
    Min,
    Max,
};

/// Reduce `src` over `reduction_dims` into `dst`.
///
/// `dst` must already carry the keepdim reduction shape (size-1 on the reduced
/// axes); the caller squeezes afterwards if keepdim=false is desired.
/// `src.scalar_type() == dst.scalar_type()` (DtypePolicy::ALL_SAME) — the
/// caller pre-casts `src` to the intended output dtype.
///
/// CPU-only in phase 3; the CUDA path arrives in phase 4.
void Reduction(const Tensor& src,
               const Tensor& dst,
               IntArrayRef reduction_dims,
               ReductionOpCode op);

/// CPU implementation.
void ReductionCPU(const Tensor& src,
                  const Tensor& dst,
                  IntArrayRef reduction_dims,
                  ReductionOpCode op);

}  // namespace zt::kernel
