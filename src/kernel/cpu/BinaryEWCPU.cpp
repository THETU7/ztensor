// ztensor/kernel/BinaryEWCPU.cpp
//
// CPU BinaryEW kernel. The op code resolves once to a captureless element
// functor (function pointer) before the loop, so the hot path is a plain
// indirect call. Two dispatch shapes:
//   * comparisons (Eq/Ne/.../Ge): INPUT_SAME_OUTPUT_BOOL, write bool.
//   * arithmetic  (Add/Sub/Mul/Div): ALL_SAME, write scalar_t.
//
// Each op-selecting switch handles only its own enumerators; `default: break`
// keeps -Wswitch quiet and lets the trailing [[noreturn]] ZT_LOG_ERROR reject
// mismatched op codes (e.g. an arithmetic op reaching the comparison path).

#include <cstdint>

#include "ztensor/zt/utility/Log.h"

#include "core/Dispatch.h"
#include "core/Indexer.h"
#include "core/ParallelFor.h"
#include "kernel/BinaryEW.h"

namespace zt::kernel {
namespace {

inline bool is_comparison_op(BinaryEWOpCode op) noexcept {
    return op >= BinaryEWOpCode::Eq;
}

template<typename T>
using ArithFn = T (*)(T, T);

template<typename T>
ArithFn<T> select_arith_fn(BinaryEWOpCode op) {
    switch (op) {
        case BinaryEWOpCode::Add:
            return +[](T a, T b) { return static_cast<T>(a + b); };
        case BinaryEWOpCode::Sub:
            return +[](T a, T b) { return static_cast<T>(a - b); };
        case BinaryEWOpCode::Mul:
            return +[](T a, T b) { return static_cast<T>(a * b); };
        case BinaryEWOpCode::Div:
            return +[](T a, T b) { return static_cast<T>(a / b); };
        default:
            break;
    }
    ZT_LOG_ERROR("BinaryEWCPU: op code {} is not arithmetic",
                 static_cast<int>(op));
}

template<typename T>
using CmpFn = bool (*)(T, T);

template<typename T>
CmpFn<T> select_cmp_fn(BinaryEWOpCode op) {
    switch (op) {
        case BinaryEWOpCode::Eq:
            return +[](T a, T b) { return a == b; };
        case BinaryEWOpCode::Ne:
            return +[](T a, T b) { return a != b; };
        case BinaryEWOpCode::Lt:
            return +[](T a, T b) { return a < b; };
        case BinaryEWOpCode::Le:
            return +[](T a, T b) { return a <= b; };
        case BinaryEWOpCode::Gt:
            return +[](T a, T b) { return a > b; };
        case BinaryEWOpCode::Ge:
            return +[](T a, T b) { return a >= b; };
        default:
            break;
    }
    ZT_LOG_ERROR("BinaryEWCPU: op code {} is not a comparison",
                 static_cast<int>(op));
}

}  // namespace

void BinaryEWCPU(const Tensor& lhs,
                 const Tensor& rhs,
                 const Tensor& dst,
                 BinaryEWOpCode op) {
    if (is_comparison_op(op)) {
        ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE_WITH_BOOL(lhs.scalar_type(), [&] {
            const auto f = select_cmp_fn<scalar_t>(op);
            core::Indexer indexer(
                {lhs, rhs}, dst, core::DtypePolicy::INPUT_SAME_OUTPUT_BOOL);
            core::ParallelFor(
                dst.device(), indexer.NumWorkloads(), [&](int64_t i) {
                    *indexer.GetOutputPtr<bool>(i) =
                        f(*indexer.GetInputPtr<scalar_t>(0, i),
                          *indexer.GetInputPtr<scalar_t>(1, i));
                });
        });
        return;
    }
    ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE(lhs.scalar_type(), [&] {
        const auto f = select_arith_fn<scalar_t>(op);
        core::Indexer indexer({lhs, rhs}, dst, core::DtypePolicy::ALL_SAME);
        core::ParallelFor(dst.device(), indexer.NumWorkloads(), [&](int64_t i) {
            *indexer.GetOutputPtr<scalar_t>(i) =
                f(*indexer.GetInputPtr<scalar_t>(0, i),
                  *indexer.GetInputPtr<scalar_t>(1, i));
        });
    });
}

}  // namespace zt::kernel
