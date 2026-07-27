// ztensor/kernel/UnaryEWCPU.cpp
//
// CPU UnaryEW kernel: resolve the op code to a captureless element functor
// once (function pointer), then walk src/dst with an Indexer + ParallelFor.
// src and dst share shape & dtype (DtypePolicy::ALL_SAME).
//
// Float-only ops (sqrt/exp/log/sin/...) are rejected for integral dtypes at
// runtime via is_float_only_op(). The corresponding functor bodies still
// compile for integral scalars (using an implicit float cast path), but they
// are never invoked on an integral-dtype tensor.

#include <cmath>

#include "ztensor/zt/utility/Log.h"

#include "core/Dispatch.h"
#include "core/Indexer.h"
#include "core/ParallelFor.h"
#include "kernel/UnaryEW.h"

namespace zt::kernel {
namespace {

// ── Helpers ────────────────────────────────────────────────────────────────

inline bool is_float_only_op(UnaryEWOpCode op) noexcept {
    switch (op) {
        case UnaryEWOpCode::Sqrt:
        case UnaryEWOpCode::Rsqrt:
        case UnaryEWOpCode::Exp:
        case UnaryEWOpCode::Expm1:
        case UnaryEWOpCode::Log:
        case UnaryEWOpCode::Log2:
        case UnaryEWOpCode::Log10:
        case UnaryEWOpCode::Log1p:
        case UnaryEWOpCode::Sin:
        case UnaryEWOpCode::Cos:
        case UnaryEWOpCode::Tan:
        case UnaryEWOpCode::Asin:
        case UnaryEWOpCode::Acos:
        case UnaryEWOpCode::Atan:
        case UnaryEWOpCode::Sinh:
        case UnaryEWOpCode::Cosh:
        case UnaryEWOpCode::Tanh:
        case UnaryEWOpCode::Floor:
        case UnaryEWOpCode::Ceil:
        case UnaryEWOpCode::Round:
        case UnaryEWOpCode::Trunc:
        case UnaryEWOpCode::Sigmoid:
        case UnaryEWOpCode::Frac:
            return true;
        default:
            return false;
    }
}

// Convert T to float for math ops. For Half/BFloat16 this goes through
// their implicit float conversion; for plain float/double it's a nop.
template <typename T>
float to_float(T v) {
    return static_cast<float>(v);
}

template <typename T>
T from_float(float v) {
    return static_cast<T>(v);
}

template <typename T>
using UnaryFn = T (*)(T);

// ── Per-op functors (every op has a definition for every T) ────────────

template <typename T>
T fn_neg(T a) {
    return -a;
}

template <typename T>
T fn_abs(T a) {
    return a < T{} ? -a : a;
}

template <typename T>
T fn_sign(T a) {
    return static_cast<T>((T{} < a) - (a < T{}));
}

template <typename T>
T fn_logical_not(T a) {
    return static_cast<T>(!a);
}

template <typename T, bool Integral = std::is_integral_v<T>, bool IsBool = std::is_same_v<T, bool>>
struct BitwiseHelper {
    static T not_(T a) {
        // cast to avoid -Wbool-operation: ~bool triggers clang warning
        using U = std::conditional_t<IsBool, int, T>;
        return static_cast<T>(~static_cast<U>(a));
    }
};
template <typename T>
struct BitwiseHelper<T, false, false> {
    static T not_(T a) { return a; }  // never called; rejected at runtime
};

template <typename T>
T fn_bitwise_not(T a) {
    return BitwiseHelper<T>::not_(a);
}

template <typename T>
T fn_reciprocal(T a) {
    return static_cast<T>(1) / a;
}

template <typename T>
T fn_sigmoid_wrap(T a) {
    const float fa = to_float(a);
    return from_float<T>(1.0f / (1.0f + std::exp(-fa)));
}

// ── Float-passthrough wrappers: call <cmath> via float cast ────────────
#define ZT_UNARY_FLOAT_FN(NAME, EXPR)         \
    template <typename T>                     \
    T fn_##NAME(T a) {                        \
        const float fa = to_float(a);         \
        return from_float<T>(EXPR);           \
    }

ZT_UNARY_FLOAT_FN(sqrt,    std::sqrt(fa))
ZT_UNARY_FLOAT_FN(rsqrt,   T(1) / static_cast<T>(std::sqrt(fa)))
ZT_UNARY_FLOAT_FN(exp,     std::exp(fa))
ZT_UNARY_FLOAT_FN(expm1,   std::expm1(fa))
ZT_UNARY_FLOAT_FN(log,     std::log(fa))
ZT_UNARY_FLOAT_FN(log2,    std::log2(fa))
ZT_UNARY_FLOAT_FN(log10,   std::log10(fa))
ZT_UNARY_FLOAT_FN(log1p,   std::log1p(fa))
ZT_UNARY_FLOAT_FN(sigmoid, static_cast<T>(1) / (static_cast<T>(1) + static_cast<T>(std::exp(-fa))))
ZT_UNARY_FLOAT_FN(frac,    a - from_float<T>(std::floor(fa)))
ZT_UNARY_FLOAT_FN(sin,     std::sin(fa))
ZT_UNARY_FLOAT_FN(cos,     std::cos(fa))
ZT_UNARY_FLOAT_FN(tan,     std::tan(fa))
ZT_UNARY_FLOAT_FN(asin,    std::asin(fa))
ZT_UNARY_FLOAT_FN(acos,    std::acos(fa))
ZT_UNARY_FLOAT_FN(atan,    std::atan(fa))
ZT_UNARY_FLOAT_FN(sinh,    std::sinh(fa))
ZT_UNARY_FLOAT_FN(cosh,    std::cosh(fa))
ZT_UNARY_FLOAT_FN(tanh,    std::tanh(fa))
ZT_UNARY_FLOAT_FN(floor_,  std::floor(fa))
ZT_UNARY_FLOAT_FN(ceil,    std::ceil(fa))
ZT_UNARY_FLOAT_FN(round_,  std::round(fa))
ZT_UNARY_FLOAT_FN(trunc,   std::trunc(fa))

#undef ZT_UNARY_FLOAT_FN

// ── Unified dispatch ───────────────────────────────────────────────────────

template <typename T>
UnaryFn<T> select_unary_fn(UnaryEWOpCode op) {
    switch (op) {
        case UnaryEWOpCode::Neg:        return +fn_neg<T>;
        case UnaryEWOpCode::Abs:        return +fn_abs<T>;
        case UnaryEWOpCode::Sqrt:       return +fn_sqrt<T>;
        case UnaryEWOpCode::Rsqrt:      return +fn_rsqrt<T>;
        case UnaryEWOpCode::Exp:        return +fn_exp<T>;
        case UnaryEWOpCode::Expm1:      return +fn_expm1<T>;
        case UnaryEWOpCode::Log:        return +fn_log<T>;
        case UnaryEWOpCode::Log2:       return +fn_log2<T>;
        case UnaryEWOpCode::Log10:      return +fn_log10<T>;
        case UnaryEWOpCode::Log1p:      return +fn_log1p<T>;
        case UnaryEWOpCode::Reciprocal: return +fn_reciprocal<T>;
        case UnaryEWOpCode::Sigmoid:    return +fn_sigmoid<T>;
        case UnaryEWOpCode::Frac:       return +fn_frac<T>;
        case UnaryEWOpCode::Sin:        return +fn_sin<T>;
        case UnaryEWOpCode::Cos:        return +fn_cos<T>;
        case UnaryEWOpCode::Tan:        return +fn_tan<T>;
        case UnaryEWOpCode::Asin:       return +fn_asin<T>;
        case UnaryEWOpCode::Acos:       return +fn_acos<T>;
        case UnaryEWOpCode::Atan:       return +fn_atan<T>;
        case UnaryEWOpCode::Sinh:       return +fn_sinh<T>;
        case UnaryEWOpCode::Cosh:       return +fn_cosh<T>;
        case UnaryEWOpCode::Tanh:       return +fn_tanh<T>;
        case UnaryEWOpCode::Floor:      return +fn_floor_<T>;
        case UnaryEWOpCode::Ceil:       return +fn_ceil<T>;
        case UnaryEWOpCode::Round:      return +fn_round_<T>;
        case UnaryEWOpCode::Trunc:      return +fn_trunc<T>;
        case UnaryEWOpCode::Sign:       return +fn_sign<T>;
        case UnaryEWOpCode::LogicalNot: return +fn_logical_not<T>;
        case UnaryEWOpCode::BitwiseNot: return +fn_bitwise_not<T>;
    }
    ZT_LOG_ERROR("UnaryEWCPU: unsupported op code {}", static_cast<int>(op));
}

}  // namespace

void UnaryEWCPU(const Tensor& src, const Tensor& dst, UnaryEWOpCode op) {
    // Reject float-only ops on integral dtypes (they'd compile but produce
    // nonsense — PyTorch semantics).
    if (is_float_only_op(op) && zt::isIntegralType(src.scalar_type())) {
        ZT_LOG_ERROR(
            "UnaryEWCPU: op {} requires a floating-point dtype, got {}",
            static_cast<int>(op),
            zt::toString(src.scalar_type()));
    }
    // Reject bitwise_not on float dtypes.
    if (op == UnaryEWOpCode::BitwiseNot &&
        zt::isFloatingType(src.scalar_type())) {
        ZT_LOG_ERROR(
            "UnaryEWCPU: bitwise_not requires an integral dtype, got {}",
            zt::toString(src.scalar_type()));
    }

    ZT_DISPATCH_SCALARTYPE_TO_TEMPLATE_WITH_BOOL(src.scalar_type(), [&] {
        const auto f = select_unary_fn<scalar_t>(op);
        core::Indexer indexer({src}, dst, core::DtypePolicy::ALL_SAME);
        core::ParallelFor(
            dst.device(), indexer.NumWorkloads(), [&](int64_t i) {
                *indexer.GetOutputPtr<scalar_t>(i) =
                    f(*indexer.GetInputPtr<scalar_t>(0, i));
            });
    });
}

}  // namespace zt::kernel
