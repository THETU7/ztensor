// tests/test_bfloat16.cpp
//
// Unit tests for the Brain Floating Point 16 (BFloat16) type (phase 5 §8.5.B):
//   round-trip conversion, special values, numeric_limits, arithmetic ops,
//   comparisons, Scalar integration, Tensor ops, ScalarType traits, reductions

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "ztensor/zt/BFloat16.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ── Round-trip: exact values (same exponent range as float32) ───────────
TEST(BFloat16Test, RoundTripExact) {
    auto check = [](float v) {
        zt::BFloat16 b(v);
        float back = static_cast<float>(b);
        EXPECT_EQ(back, v);
    };
    check(0.0f);
    check(-0.0f);
    check(1.0f);
    check(-1.0f);
    check(2.0f);
    check(0.5f);
    check(256.0f);
}

TEST(BFloat16Test, RoundTripApproximate) {
    // BF16 has only 7 bits of mantissa (~2 decimal digits).
    auto check = [](float v, float tol) {
        zt::BFloat16 b(v);
        float back = static_cast<float>(b);
        float rel = std::abs(back - v) / std::max(std::abs(v), 1e-6f);
        EXPECT_LT(rel, tol) << "v=" << v << " back=" << back;
    };
    check(0.1f, 8e-3f);
    check(0.333f, 8e-3f);
}

// ── Special values ───────────────────────────────────────────────────────
TEST(BFloat16Test, SpecialValues) {
    float inf = std::numeric_limits<float>::infinity();
    float nan = std::numeric_limits<float>::quiet_NaN();

    zt::BFloat16 bi(inf);
    EXPECT_TRUE(std::isinf(static_cast<float>(bi)));

    zt::BFloat16 bn(nan);
    EXPECT_TRUE(std::isnan(static_cast<float>(bn)));
}

// ── numeric_limits ──────────────────────────────────────────────────────
TEST(BFloat16Test, NumericLimits) {
    using lim = std::numeric_limits<zt::BFloat16>;
    EXPECT_TRUE(lim::is_specialized);
    EXPECT_TRUE(lim::is_signed);
    EXPECT_FALSE(lim::is_integer);

    // BF16 has float32 range: max ≈ 3.39e38
    EXPECT_GT(static_cast<float>(lim::max()), 1e38f);
    EXPECT_LT(static_cast<float>(lim::lowest()), -1e38f);
}

// ── Arithmetic ops ──────────────────────────────────────────────────────
TEST(BFloat16Test, ArithmeticOps) {
    zt::BFloat16 a(1.0f);
    zt::BFloat16 b(2.0f);

    EXPECT_EQ(static_cast<float>(a + b), 3.0f);
    EXPECT_EQ(static_cast<float>(a - b), -1.0f);
    EXPECT_EQ(static_cast<float>(a * b), 2.0f);
    EXPECT_EQ(static_cast<float>(b / a), 2.0f);
}

// ── Comparisons ─────────────────────────────────────────────────────────
TEST(BFloat16Test, Comparisons) {
    zt::BFloat16 a(1.0f);
    zt::BFloat16 b(2.0f);
    EXPECT_TRUE(a < b);
    EXPECT_TRUE(a != b);
    EXPECT_FALSE(a > b);
    EXPECT_TRUE(a == zt::BFloat16(1.0f));
}

// ── Scalar integration ──────────────────────────────────────────────────
TEST(BFloat16Test, ScalarConstruction) {
    zt::Scalar s(zt::BFloat16(1.5f));
    EXPECT_EQ(s.type(), zt::kBFloat16);
}

// ── Tensor creation ─────────────────────────────────────────────────────
TEST(BFloat16Test, TensorCreation) {
    auto t = zt::ones({4}, zt::dtype(zt::kBFloat16));
    EXPECT_EQ(t.scalar_type(), zt::kBFloat16);
    EXPECT_EQ(t.element_size(), 2u);
    EXPECT_EQ(t.numel(), 4);
}

// ── Tensor arithmetic ───────────────────────────────────────────────────
TEST(BFloat16Test, TensorArithmetic) {
    auto a = zt::ones({4}, zt::dtype(zt::kBFloat16));
    auto b = zt::ones({4}, zt::dtype(zt::kBFloat16));
    auto c = a.add(b);
    EXPECT_EQ(c.scalar_type(), zt::kBFloat16);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(static_cast<float>(c.data_ptr<zt::BFloat16>()[i]), 2.0f);
    }
}

TEST(BFloat16Test, TensorFill) {
    auto t = zt::empty({4}, zt::dtype(zt::kBFloat16));
    t.fill_(zt::Scalar(zt::BFloat16(5.0f)));
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(t.data_ptr<zt::BFloat16>()[i]),
                        5.0f);
    }
}

// ── ScalarType traits ───────────────────────────────────────────────────
TEST(BFloat16Test, ScalarTypeTraits) {
    static_assert(std::is_same<zt::ScalarTypeToCppType<zt::kBFloat16>::type,
                               zt::BFloat16>::value,
                  "");
    EXPECT_EQ(zt::CppTypeToScalarType<zt::BFloat16>::value, zt::kBFloat16);
    EXPECT_TRUE(zt::isFloatingType(zt::kBFloat16));
    EXPECT_TRUE(zt::isSignedType(zt::kBFloat16));
    EXPECT_EQ(zt::elementSize(zt::kBFloat16), 2u);
    EXPECT_EQ(zt::toString(zt::kBFloat16), "BFloat16");
}

// ── Reduction ───────────────────────────────────────────────────────────
TEST(BFloat16Test, Reduction) {
    auto a = zt::full(
        {2, 3}, zt::Scalar(zt::BFloat16(2.0f)), zt::dtype(zt::kBFloat16));
    auto s = a.sum();
    EXPECT_EQ(s.scalar_type(), zt::kBFloat16);
    EXPECT_FLOAT_EQ(static_cast<float>(s.item<zt::BFloat16>()), 12.0f);
}

// ===========================================================================
// Parity suite — mirrors the Half tests not yet covered for BFloat16.
// BF16's narrower mantissa (7 bits vs Half's 10) means we use loose tolerances
// where exact representation isn't guaranteed.
// ===========================================================================

// ── Compound assignment ─────────────────────────────────────────────────
TEST(BFloat16Test, CompoundAssignment) {
    zt::BFloat16 a(1.0f);
    a += zt::BFloat16(2.0f);
    EXPECT_EQ(static_cast<float>(a), 3.0f);
    a -= zt::BFloat16(1.0f);
    EXPECT_EQ(static_cast<float>(a), 2.0f);
    a *= zt::BFloat16(3.0f);
    EXPECT_EQ(static_cast<float>(a), 6.0f);
    a /= zt::BFloat16(2.0f);
    EXPECT_EQ(static_cast<float>(a), 3.0f);
}

// ── Tensor negation ─────────────────────────────────────────────────────
TEST(BFloat16Test, TensorNegate) {
    auto a =
        zt::full({4}, zt::Scalar(zt::BFloat16(1.5f)), zt::dtype(zt::kBFloat16));
    auto b = a.neg();
    EXPECT_EQ(b.scalar_type(), zt::kBFloat16);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(b.data_ptr<zt::BFloat16>()[i]),
                        -1.5f);
    }
}

// ── Type promotion: BF16 + Float -> Float ───────────────────────────────
TEST(BFloat16Test, PromotionBF16PlusFloat) {
    auto a = zt::ones({4}, zt::dtype(zt::kBFloat16));
    auto b = zt::ones({4}, zt::dtype(zt::kFloat));
    auto c = a.add(b);
    EXPECT_EQ(c.scalar_type(), zt::kFloat);
}

// ── Copy with cast: both directions ─────────────────────────────────────
TEST(BFloat16Test, CopyBF16ToFloat) {
    auto src =
        zt::full({4}, zt::Scalar(zt::BFloat16(2.5f)), zt::dtype(zt::kBFloat16));
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat));
    dst.copy_(src);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dst.data_ptr<float>()[i], 2.5f);
    }
}

TEST(BFloat16Test, CopyFloatToBF16) {
    auto src = zt::full({4}, zt::Scalar(3.0f), zt::dtype(zt::kFloat));
    auto dst = zt::empty({4}, zt::dtype(zt::kBFloat16));
    dst.copy_(src);
    for (int i = 0; i < 4; ++i) {
        // 3.0 is exactly representable in BF16.
        EXPECT_FLOAT_EQ(static_cast<float>(dst.data_ptr<zt::BFloat16>()[i]),
                        3.0f);
    }
}

// ── Reduction min/max (only sum was covered) ────────────────────────────
TEST(BFloat16Test, ReductionMinMax) {
    auto a = zt::full(
        {2, 3}, zt::Scalar(zt::BFloat16(2.0f)), zt::dtype(zt::kBFloat16));
    auto mn = a.min();
    EXPECT_FLOAT_EQ(static_cast<float>(mn.item<zt::BFloat16>()), 2.0f);
    auto mx = a.max();
    EXPECT_FLOAT_EQ(static_cast<float>(mx.item<zt::BFloat16>()), 2.0f);
}

// ── Comparison to Bool ──────────────────────────────────────────────────
TEST(BFloat16Test, ComparisonToBool) {
    auto a =
        zt::full({3}, zt::Scalar(zt::BFloat16(1.0f)), zt::dtype(zt::kBFloat16));
    auto b =
        zt::full({3}, zt::Scalar(zt::BFloat16(2.0f)), zt::dtype(zt::kBFloat16));
    auto lt = a.lt(b);
    EXPECT_EQ(lt.scalar_type(), zt::kBool);
    EXPECT_TRUE(lt.data_ptr<bool>()[0]);
    auto eq = a.eq(b);
    EXPECT_FALSE(eq.data_ptr<bool>()[0]);
}
