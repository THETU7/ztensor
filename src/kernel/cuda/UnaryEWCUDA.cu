// ztensor/kernel/UnaryEWCUDA.cu
//
// CUDA UnaryEW kernel: resolve the op code to a __device__ element functor
// once, then walk src/dst with an Indexer + ParallelFor (grid-stride). Mirrors
// UnaryEWCPU.cpp; src and dst share shape & dtype (DtypePolicy::ALL_SAME).

#include "ztensor/zt/utility/Log.h"

#include "core/cuda/CUDAUtils.h"
#include "core/Dispatch.h"
#include "core/Indexer.h"
#include "core/ParallelFor.h"
#include "kernel/UnaryEW.h"

namespace zt {
namespace kernel {
namespace {

// Per-element __device__ functor for the dispatched scalar_t. New unary ops
// (Abs, Sqrt, ...) land as further cases.
template<typename T>
__device__ T unary_element(UnaryEWOpCode op, T a) {
    switch (op) {
        case UnaryEWOpCode::Neg:
            return static_cast<T>(-a);
            // Future unary ops (Abs, Sqrt, ...) land here.
    }
    return static_cast<T>(0);
}

}  // namespace

void UnaryEWCUDA(const Tensor& src, const Tensor& dst, UnaryEWOpCode op) {
    CUDAScopedDevice scoped(dst.device());
    ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE(src.scalar_type(), [&] {
        core::Indexer indexer({src}, dst, core::DtypePolicy::ALL_SAME);
        core::ParallelFor(
            dst.device(), indexer.NumWorkloads(), [=] __device__(int64_t i) {
                *indexer.GetOutputPtr<scalar_t>(i) = unary_element<scalar_t>(
                    op, *indexer.GetInputPtr<scalar_t>(0, i));
            });
    });
}

}  // namespace kernel
}  // namespace zt
