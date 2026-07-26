// ztensor/kernel/UnaryEWCPU.cpp
//
// CPU UnaryEW kernel: resolve the op code to a captureless element functor
// once (function pointer), then walk src/dst with an Indexer + ParallelFor.
// src and dst share shape & dtype (DtypePolicy::ALL_SAME).

#include "ztensor/zt/utility/Log.h"

#include "core/Dispatch.h"
#include "core/Indexer.h"
#include "core/ParallelFor.h"
#include "kernel/UnaryEW.h"

namespace zt::kernel {
namespace {

// Map the op code to a per-element functor. Called once per launch so the hot
// path is a plain indirect call rather than a switch per element. New unary
// ops are added as further `case`s; the single handled enumerator keeps
// -Wswitch quiet without a default.
template<typename T>
using UnaryFn = T (*)(T);

template<typename T>
UnaryFn<T> select_unary_fn(UnaryEWOpCode op) {
    switch (op) {
        case UnaryEWOpCode::Neg:
            return +[](T a) { return static_cast<T>(-a); };
            // Future unary ops (Abs, Sqrt, ...) land here.
    }
    ZT_LOG_ERROR("UnaryEWCPU: unsupported op code {}", static_cast<int>(op));
}

}  // namespace

void UnaryEWCPU(const Tensor& src, const Tensor& dst, UnaryEWOpCode op) {
    ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE(src.scalar_type(), [&] {
        const auto f = select_unary_fn<scalar_t>(op);
        core::Indexer indexer({src}, dst, core::DtypePolicy::ALL_SAME);
        core::ParallelFor(dst.device(), indexer.NumWorkloads(), [&](int64_t i) {
            *indexer.GetOutputPtr<scalar_t>(i) =
                f(*indexer.GetInputPtr<scalar_t>(0, i));
        });
    });
}

}  // namespace zt::kernel
