// ztensor/kernel/UnaryEW.h
//
// Unary element-wise kernel. Currently only Negate; the structure (op code +
// dispatch) leaves room for Abs / Sqrt / Exp / ... in a later phase.

#pragma once

#include "ztensor/zt/Tensor.h"

namespace zt::kernel {

enum class UnaryEWOpCode : std::uint8_t {
    Neg,
    // Future: Abs, LogicalNot, Sqrt, Exp, ... (phase 5+).
};

/// `dst = op(src)` element-wise (broadcasting not applicable: 1:1 shape).
/// Dispatches on the device (CPU / CUDA under BUILD_CUDA_MODULE).
void UnaryEW(const Tensor& src, const Tensor& dst, UnaryEWOpCode op);

/// CPU implementation.
void UnaryEWCPU(const Tensor& src, const Tensor& dst, UnaryEWOpCode op);

/// CUDA implementation (only declared under BUILD_CUDA_MODULE).
#ifdef BUILD_CUDA_MODULE
void UnaryEWCUDA(const Tensor& src, const Tensor& dst, UnaryEWOpCode op);
#endif

}  // namespace zt::kernel
