// tests/test_half.cpp
//
// Unit tests for the IEEE 754 Half (float16) type (phase 5 §8.5.B):
//   round-trip conversion, special values, numeric_limits, arithmetic ops,
//   comparisons, compound assignment, Scalar integration, Tensor ops,
//   type promotion, copy with cast, ScalarType traits, reductions

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "ztensor/zt/Half.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ── Round-trip: exact values ────────────────────────────────────────────
TEST(HalfTest, RoundTripExact) {
    auto check = [](float v) {
        zt::Half h(v);
        float back = static_cast<float>(h);
        EXPECT_EQ(back, v);
    };
    check(0.0f);
    check(-0.0f);
    check(1.0f);
    check(-1.0f);
    check(0.5f);
    check(2.0f);
    check(3.0f);
    check(10.0f);
}

TEST(HalfTest, RoundTripApproximate) {
    auto check = [](float v, float tol) {
        zt::Half h(v);
        float back = static_cast<float>(h);
        float rel = std::abs(back - v) / std::max(std::abs(v), 1e-6f);
        EXPECT_LT(rel, tol) << "v=" << v << " back=" << back;
    };
    check(0.1f, 1e-3f);
    check(0.001f, 1e-3f);
    check(1.5f, 1e-6f);
}

// ── Special values ───────────────────────────────────────────────────────
TEST(HalfTest, SpecialValues) {
    float inf = std::numeric_limits<float>::infinity();
    float nan = std::numeric_limits<float>::quiet_NaN();

    zt::Half hi(inf);
    EXPECT_TRUE(std::isinf(static_cast<float>(hi)));
    EXPECT_GT(static_cast<float>(hi), 0.0f);

    zt::Half hni(-inf);
    EXPECT_TRUE(std::isinf(static_cast<float>(hni)));
    EXPECT_LT(static_cast<float>(hni), 0.0f);

    zt::Half hn(nan);
    EXPECT_TRUE(std::isnan(static_cast<float>(hn)));
}

// ── numeric_limits ──────────────────────────────────────────────────────
TEST(HalfTest, NumericLimits) {
    using lim = std::numeric_limits<zt::Half>;
    EXPECT_TRUE(lim::is_specialized);
    EXPECT_TRUE(lim::is_signed);
    EXPECT_FALSE(lim::is_integer);
    EXPECT_TRUE(lim::has_infinity);
    EXPECT_TRUE(lim::has_quiet_NaN);

    EXPECT_GT(static_cast<float>(lim::max()), 65000.0f);
    EXPECT_LT(static_cast<float>(lim::lowest()), -65000.0f);
    EXPECT_LT(static_cast<float>(lim::min()), 1e-4f);
    EXPECT_GT(static_cast<float>(lim::min()), 0.0f);
    EXPECT_GT(static_cast<float>(lim::epsilon()), 9e-4f);
    EXPECT_LT(static_cast<float>(lim::epsilon()), 1e-3f);
}

// ── Arithmetic ops ──────────────────────────────────────────────────────
TEST(HalfTest, ArithmeticOps) {
    zt::Half a(1.0f);
    zt::Half b(2.0f);

    EXPECT_EQ(static_cast<float>(a + b), 3.0f);
    EXPECT_EQ(static_cast<float>(a - b), -1.0f);
    EXPECT_EQ(static_cast<float>(a * b), 2.0f);
    EXPECT_EQ(static_cast<float>(b / a), 2.0f);
}

TEST(HalfTest, Negate) {
    zt::Half a(3.0f);
    EXPECT_EQ(static_cast<float>(-a), -3.0f);
}

// ── Comparisons ─────────────────────────────────────────────────────────
TEST(HalfTest, Comparisons) {
    zt::Half a(1.0f);
    zt::Half b(2.0f);
    zt::Half c(1.0f);

    EXPECT_TRUE(a == c);
    EXPECT_TRUE(a != b);
    EXPECT_TRUE(a < b);
    EXPECT_TRUE(a <= c);
    EXPECT_TRUE(b > a);
    EXPECT_TRUE(a >= c);
}

// ── Compound assignment ─────────────────────────────────────────────────
TEST(HalfTest, CompoundAssignment) {
    zt::Half a(1.0f);
    a += zt::Half(2.0f);
    EXPECT_EQ(static_cast<float>(a), 3.0f);
    a -= zt::Half(1.0f);
    EXPECT_EQ(static_cast<float>(a), 2.0f);
    a *= zt::Half(3.0f);
    EXPECT_EQ(static_cast<float>(a), 6.0f);
    a /= zt::Half(2.0f);
    EXPECT_EQ(static_cast<float>(a), 3.0f);
}

// ── Scalar integration ──────────────────────────────────────────────────
TEST(HalfTest, ScalarConstruction) {
    zt::Scalar s(zt::Half(1.5f));
    EXPECT_EQ(s.type(), zt::kHalf);
    EXPECT_FLOAT_EQ(static_cast<float>(s.toDouble()), 1.5f);
}

// ── Tensor creation ─────────────────────────────────────────────────────
TEST(HalfTest, TensorCreation) {
    auto t = zt::ones({4}, zt::dtype(zt::kHalf));
    EXPECT_EQ(t.scalar_type(), zt::kHalf);
    EXPECT_EQ(t.numel(), 4);
    EXPECT_EQ(t.element_size(), 2u);
    EXPECT_EQ(t.nbytes(), 8u);

    auto z = zt::zeros({2, 3}, zt::dtype(zt::kHalf));
    EXPECT_EQ(z.scalar_type(), zt::kHalf);
    EXPECT_EQ(z.numel(), 6);
}

// ── Tensor arithmetic ───────────────────────────────────────────────────
TEST(HalfTest, TensorArithmetic) {
    auto a = zt::ones({4}, zt::dtype(zt::kHalf));
    auto b = zt::ones({4}, zt::dtype(zt::kHalf));
    auto c = a.add(b);
    EXPECT_EQ(c.scalar_type(), zt::kHalf);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(c.data_ptr<zt::Half>()[i]), 2.0f);
    }
}

TEST(HalfTest, TensorFill) {
    auto t = zt::empty({4}, zt::dtype(zt::kHalf));
    t.fill_(zt::Scalar(zt::Half(3.0f)));
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(t.data_ptr<zt::Half>()[i]), 3.0f);
    }
}

TEST(HalfTest, TensorNegate) {
    auto a = zt::full({4}, zt::Scalar(zt::Half(1.5f)), zt::dtype(zt::kHalf));
    auto b = a.neg();
    EXPECT_EQ(b.scalar_type(), zt::kHalf);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(b.data_ptr<zt::Half>()[i]), -1.5f);
    }
}

// ── Type promotion ──────────────────────────────────────────────────────
TEST(HalfTest, PromotionHalfPlusFloat) {
    auto a = zt::ones({4}, zt::dtype(zt::kHalf));
    auto b = zt::ones({4}, zt::dtype(zt::kFloat));
    auto c = a.add(b);
    EXPECT_EQ(c.scalar_type(), zt::kFloat);
}

// ── Copy with cast ──────────────────────────────────────────────────────
TEST(HalfTest, CopyHalfToFloat) {
    auto src = zt::full({4}, zt::Scalar(zt::Half(2.5f)), zt::dtype(zt::kHalf));
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat));
    dst.copy_(src);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dst.data_ptr<float>()[i], 2.5f);
    }
}

TEST(HalfTest, CopyFloatToHalf) {
    auto src = zt::full({4}, zt::Scalar(3.5f), zt::dtype(zt::kFloat));
    auto dst = zt::empty({4}, zt::dtype(zt::kHalf));
    dst.copy_(src);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(dst.data_ptr<zt::Half>()[i]), 3.5f);
    }
}

// ── ScalarType traits ───────────────────────────────────────────────────
TEST(HalfTest, ScalarTypeTraits) {
    static_assert(
        std::is_same<zt::ScalarTypeToCppType<zt::kHalf>::type, zt::Half>::value,
        "");
    EXPECT_EQ(zt::CppTypeToScalarType<zt::Half>::value, zt::kHalf);
    EXPECT_TRUE(zt::isFloatingType(zt::kHalf));
    EXPECT_TRUE(zt::isSignedType(zt::kHalf));
    EXPECT_EQ(zt::elementSize(zt::kHalf), 2u);
    EXPECT_EQ(zt::toString(zt::kHalf), "Float16");
}

// ── Reduction ───────────────────────────────────────────────────────────
TEST(HalfTest, Reduction) {
    auto a = zt::full({2, 3}, zt::Scalar(zt::Half(2.0f)), zt::dtype(zt::kHalf));
    auto s = a.sum();
    EXPECT_EQ(s.scalar_type(), zt::kHalf);
    EXPECT_FLOAT_EQ(static_cast<float>(s.item<zt::Half>()), 12.0f);

    auto mn = a.min();
    EXPECT_FLOAT_EQ(static_cast<float>(mn.item<zt::Half>()), 2.0f);

    auto mx = a.max();
    EXPECT_FLOAT_EQ(static_cast<float>(mx.item<zt::Half>()), 2.0f);
}

// ── Comparison to Bool ──────────────────────────────────────────────────
TEST(HalfTest, ComparisonToBool) {
    auto a = zt::full({3}, zt::Scalar(zt::Half(1.0f)), zt::dtype(zt::kHalf));
    auto b = zt::full({3}, zt::Scalar(zt::Half(2.0f)), zt::dtype(zt::kHalf));
    auto lt = a.lt(b);
    EXPECT_EQ(lt.scalar_type(), zt::kBool);
    EXPECT_TRUE(lt.data_ptr<bool>()[0]);
    auto eq = a.eq(b);
    EXPECT_FALSE(eq.data_ptr<bool>()[0]);
}
