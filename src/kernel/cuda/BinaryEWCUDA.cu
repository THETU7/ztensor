// ztensor/kernel/BinaryEWCUDA.cu
//
// CUDA BinaryEW kernel. Mirrors BinaryEWCPU.cpp's two dispatch shapes:
//   * comparisons (Eq/Ne/.../Ge): INPUT_SAME_OUTPUT_BOOL, write bool.
//   * arithmetic  (Add/Sub/Mul/Div): ALL_SAME, write scalar_t.
// The per-element math runs in a __device__ lambda over an Indexer +
// ParallelFor (grid-stride). Results are numerically identical to the CPU
// path.

#include "ztensor/zt/utility/Log.h"

#include "core/cuda/CUDAUtils.h"
#include "core/Dispatch.h"
#include "core/Indexer.h"
#include "core/ParallelFor.h"
#include "kernel/BinaryEW.h"

namespace zt {
namespace kernel {
namespace {

__host__ __device__ inline bool is_comparison_op(BinaryEWOpCode op) noexcept {
    return op >= BinaryEWOpCode::Eq;
}

// Per-element __device__ arithmetic. `static_cast<T>` matches the CPU path
// (covers integral division truncation too).
template<typename T>
__device__ T arith_element(BinaryEWOpCode op, T a, T b) {
    switch (op) {
        case BinaryEWOpCode::Add:
            return static_cast<T>(a + b);
        case BinaryEWOpCode::Sub:
            return static_cast<T>(a - b);
        case BinaryEWOpCode::Mul:
            return static_cast<T>(a * b);
        case BinaryEWOpCode::Div:
            return static_cast<T>(a / b);
        default:
            return static_cast<T>(0);
    }
}

// Per-element __device__ comparison -> bool.
template<typename T>
__device__ bool cmp_element(BinaryEWOpCode op, T a, T b) {
    switch (op) {
        case BinaryEWOpCode::Eq:
            return a == b;
        case BinaryEWOpCode::Ne:
            return a != b;
        case BinaryEWOpCode::Lt:
            return a < b;
        case BinaryEWOpCode::Le:
            return a <= b;
        case BinaryEWOpCode::Gt:
            return a > b;
        case BinaryEWOpCode::Ge:
            return a >= b;
        default:
            return false;
    }
}

}  // namespace

void BinaryEWCUDA(const Tensor& lhs,
                  const Tensor& rhs,
                  const Tensor& dst,
                  BinaryEWOpCode op) {
    CUDAScopedDevice scoped(dst.device());
    if (is_comparison_op(op)) {
        ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE_WITH_BOOL(lhs.scalar_type(), [&] {
            core::Indexer indexer(
                {lhs, rhs}, dst, core::DtypePolicy::INPUT_SAME_OUTPUT_BOOL);
            core::ParallelFor(dst.device(),
                              indexer.NumWorkloads(),
                              [=] __device__(int64_t i) {
                                  *indexer.GetOutputPtr<bool>(i) =
                                      cmp_element<scalar_t>(
                                          op,
                                          *indexer.GetInputPtr<scalar_t>(0, i),
                                          *indexer.GetInputPtr<scalar_t>(1, i));
                              });
        });
        return;
    }
    ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE(lhs.scalar_type(), [&] {
        core::Indexer indexer({lhs, rhs}, dst, core::DtypePolicy::ALL_SAME);
        core::ParallelFor(
            dst.device(), indexer.NumWorkloads(), [=] __device__(int64_t i) {
                *indexer.GetOutputPtr<scalar_t>(i) = arith_element<scalar_t>(
                    op,
                    *indexer.GetInputPtr<scalar_t>(0, i),
                    *indexer.GetInputPtr<scalar_t>(1, i));
            });
    });
}

}  // namespace kernel
}  // namespace zt
