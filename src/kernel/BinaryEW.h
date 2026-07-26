// ztensor/kernel/BinaryEW.h
//
// Binary element-wise kernel covering arithmetic (Add/Sub/Mul/Div) and
// comparisons (Eq/Ne/Lt/Le/Gt/Ge). Arithmetic runs ALL_SAME (caller
// pre-promotes lhs/rhs/dst to one dtype); comparisons run
// INPUT_SAME_OUTPUT_BOOL (lhs/rhs share dtype, dst is Bool).

#pragma once

#include <cstdint>

#include "ztensor/zt/Tensor.h"

namespace zt::kernel {

enum class BinaryEWOpCode : std::uint8_t {
    // Arithmetic (dst dtype == lhs/rhs dtype).
    Add,
    Sub,
    Mul,
    Div,
    // Comparisons (dst dtype == Bool).
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
};

/// `dst = op(lhs, rhs)` element-wise with broadcasting (lhs/rhs broadcast to
/// dst's shape). Dispatches on the device (CPU / CUDA under BUILD_CUDA_MODULE).
void BinaryEW(const Tensor& lhs,
              const Tensor& rhs,
              const Tensor& dst,
              BinaryEWOpCode op);

/// CPU implementation.
void BinaryEWCPU(const Tensor& lhs,
                 const Tensor& rhs,
                 const Tensor& dst,
                 BinaryEWOpCode op);

/// CUDA implementation (only declared under BUILD_CUDA_MODULE).
#ifdef BUILD_CUDA_MODULE
void BinaryEWCUDA(const Tensor& lhs,
                  const Tensor& rhs,
                  const Tensor& dst,
                  BinaryEWOpCode op);
#endif

}  // namespace zt::kernel
