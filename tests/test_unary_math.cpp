// tests/test_unary_math.cpp
//
// Unit tests for unary mathematical operators (§8.6.A):
//   abs, sqrt, rsqrt, exp, expm1, log, log2, log10, log1p,
//   sin, cos, tan, sinh, cosh, tanh, asin, acos, atan,
//   sigmoid, reciprocal, frac, floor, ceil, round, trunc, sign,
//   logical_not, bitwise_not
//
// Each op gets a basic correctness check against known reference values.

#include <cmath>
#include <cstdint>
#include <limits>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ===========================================================================
// Fixture: f = [0.0, 0.5, 1.0, 2.0] (Float)
// ===========================================================================
class UnaryMathTest : public ::testing::Test {
protected:
    zt::Tensor f = zt::arange(0.0F, 4.0F, 1.0F, zt::dtype(zt::kFloat));
    // f = [0.0, 1.0, 2.0, 3.0]
    zt::Tensor neg_f = zt::arange(0.0F, -4.0F, -1.0F, zt::dtype(zt::kFloat));
    // neg_f = [0.0, -1.0, -2.0, -3.0]
};

// ── abs ────────────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Abs) {
    auto r = neg_f.abs();
    const auto* p = r.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0F);
    EXPECT_FLOAT_EQ(p[1], 1.0F);
    EXPECT_FLOAT_EQ(p[2], 2.0F);
    EXPECT_FLOAT_EQ(p[3], 3.0F);
}

TEST_F(UnaryMathTest, AbsInt) {
    auto t = zt::full({3}, zt::Scalar(-5), zt::dtype(zt::kInt));
    auto r = t.abs();
    EXPECT_EQ(r.scalar_type(), zt::kInt);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(r.data_ptr<int32_t>()[i], 5);
}

// ── sqrt ───────────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Sqrt) {
    auto r = f.sqrt();
    const auto* p = r.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0F);
    EXPECT_FLOAT_EQ(p[1], 1.0F);
    EXPECT_FLOAT_EQ(p[2], std::sqrt(2.0F));
    EXPECT_FLOAT_EQ(p[3], std::sqrt(3.0F));
}

// ── rsqrt ──────────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Rsqrt) {
    auto a = zt::full({3}, zt::Scalar(4.0F), zt::dtype(zt::kFloat));
    auto r = a.rsqrt();
    for (int i = 0; i < 3; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 0.5F);
}

// ── exp / expm1 ────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Exp) {
    auto a = zt::full({2}, zt::Scalar(1.0F), zt::dtype(zt::kFloat));
    auto r = a.exp();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], std::exp(1.0F));
}

TEST_F(UnaryMathTest, Expm1) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.expm1();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
}

// ── log / log2 / log10 / log1p ─────────────────────────────────────────────
TEST_F(UnaryMathTest, Log) {
    auto a = zt::full({2}, zt::Scalar(std::exp(1.0F)), zt::dtype(zt::kFloat));
    auto r = a.log();
    EXPECT_NEAR(r.data_ptr<float>()[0], 1.0F, 1e-5F);
}

TEST_F(UnaryMathTest, Log2) {
    auto a = zt::full({2}, zt::Scalar(8.0F), zt::dtype(zt::kFloat));
    auto r = a.log2();
    EXPECT_NEAR(r.data_ptr<float>()[0], 3.0F, 1e-5F);
}

TEST_F(UnaryMathTest, Log10) {
    auto a = zt::full({2}, zt::Scalar(100.0F), zt::dtype(zt::kFloat));
    auto r = a.log10();
    EXPECT_NEAR(r.data_ptr<float>()[0], 2.0F, 1e-5F);
}

TEST_F(UnaryMathTest, Log1p) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.log1p();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
}

// ── sin / cos / tan ────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Sin) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.sin();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
}

TEST_F(UnaryMathTest, Cos) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.cos();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 1.0F);
}

TEST_F(UnaryMathTest, Tan) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.tan();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
}

// ── sinh / cosh / tanh ─────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Sinh) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.sinh();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
}

TEST_F(UnaryMathTest, Cosh) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.cosh();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 1.0F);
}

TEST_F(UnaryMathTest, Tanh) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.tanh();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
}

// ── asin / acos / atan ─────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Asin) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.asin();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
}

TEST_F(UnaryMathTest, Acos) {
    auto a = zt::full({2}, zt::Scalar(1.0F), zt::dtype(zt::kFloat));
    auto r = a.acos();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
}

TEST_F(UnaryMathTest, Atan) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.atan();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
}

// ── sigmoid ────────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Sigmoid) {
    auto a = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.sigmoid();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.5F);
}

// ── reciprocal ─────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Reciprocal) {
    auto a = zt::full({3}, zt::Scalar(2.0F), zt::dtype(zt::kFloat));
    auto r = a.reciprocal();
    for (int i = 0; i < 3; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 0.5F);
}

// ── frac ───────────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Frac) {
    auto a = zt::full({2}, zt::Scalar(1.5F), zt::dtype(zt::kFloat));
    auto r = a.frac();
    EXPECT_NEAR(r.data_ptr<float>()[0], 0.5F, 1e-5F);
}

// ── floor / ceil / round / trunc ───────────────────────────────────────────
TEST_F(UnaryMathTest, Floor) {
    auto a = zt::full({2}, zt::Scalar(1.7F), zt::dtype(zt::kFloat));
    auto r = a.floor();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 1.0F);
}

TEST_F(UnaryMathTest, Ceil) {
    auto a = zt::full({2}, zt::Scalar(1.3F), zt::dtype(zt::kFloat));
    auto r = a.ceil();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 2.0F);
}

TEST_F(UnaryMathTest, Round) {
    auto a = zt::full({2}, zt::Scalar(1.5F), zt::dtype(zt::kFloat));
    auto r = a.round();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 2.0F);
}

TEST_F(UnaryMathTest, Trunc) {
    auto a = zt::full({2}, zt::Scalar(-1.7F), zt::dtype(zt::kFloat));
    auto r = a.trunc();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], -1.0F);
}

// ── sign ───────────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Sign) {
    auto a = zt::full({3}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.sign();
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);

    auto pos = zt::full({1}, zt::Scalar(5.0F), zt::dtype(zt::kFloat));
    EXPECT_FLOAT_EQ(pos.sign().data_ptr<float>()[0], 1.0F);
}

// ── logical_not ────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, LogicalNot) {
    auto a = zt::full({3}, zt::Scalar(true), zt::dtype(zt::kBool));
    auto r = a.logical_not();
    for (int i = 0; i < 3; ++i) EXPECT_FALSE(r.data_ptr<bool>()[i]);
}

// ── bitwise_not ────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, BitwiseNot) {
    auto a = zt::full({3}, zt::Scalar(0), zt::dtype(zt::kInt));
    auto r = a.bitwise_not();
    for (int i = 0; i < 3; ++i) EXPECT_EQ(r.data_ptr<int32_t>()[i], -1);
}

// `~bool` follows PyTorch semantics: logical NOT (`~True == False`). A naive
// `~static_cast<int>(true) = -2 → bool(true)` would invert nothing.
TEST_F(UnaryMathTest, BitwiseNotBool) {
    auto t = zt::full({4}, zt::Scalar(true), zt::dtype(zt::kBool));
    t.data_ptr<bool>()[2] = false;
    auto r = t.bitwise_not();
    ASSERT_EQ(r.scalar_type(), zt::kBool);
    const auto* p = r.data_ptr<bool>();
    EXPECT_FALSE(p[0]);
    EXPECT_FALSE(p[1]);
    EXPECT_TRUE(p[2]);
    EXPECT_FALSE(p[3]);
}

// ── Edge cases ─────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, LogZero) {
    auto a = zt::full({1}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = a.log();
    EXPECT_TRUE(std::isinf(r.data_ptr<float>()[0]));
}

TEST_F(UnaryMathTest, SqrtNegative) {
    auto a = zt::full({1}, zt::Scalar(-1.0F), zt::dtype(zt::kFloat));
    auto r = a.sqrt();
    EXPECT_TRUE(std::isnan(r.data_ptr<float>()[0]));
}

// ── Inplace ────────────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, Inplace) {
    auto a = zt::full({3}, zt::Scalar(2.0F), zt::dtype(zt::kFloat));
    a.abs_();
    EXPECT_FLOAT_EQ(a.data_ptr<float>()[0], 2.0F);
}

// ── int rejects float-only ops ─────────────────────────────────────────────
TEST_F(UnaryMathTest, IntRejectsSqrt) {
    auto a = zt::full({2}, zt::Scalar(4), zt::dtype(zt::kInt));
    EXPECT_THROW(a.sqrt(), std::runtime_error);
}

TEST_F(UnaryMathTest, IntRejectsExp) {
    auto a = zt::full({2}, zt::Scalar(1), zt::dtype(zt::kInt));
    EXPECT_THROW(a.exp(), std::runtime_error);
}

TEST_F(UnaryMathTest, FloatRejectsBitwiseNot) {
    auto a = zt::full({2}, zt::Scalar(1.0F), zt::dtype(zt::kFloat));
    EXPECT_THROW(a.bitwise_not(), std::runtime_error);
}

// ── Double dtype ───────────────────────────────────────────────────────────
TEST_F(UnaryMathTest, DoubleSqrt) {
    auto a = zt::full({2}, zt::Scalar(4.0), zt::dtype(zt::kDouble));
    auto r = a.sqrt();
    EXPECT_DOUBLE_EQ(r.data_ptr<double>()[0], 2.0);
}

// Double precision must be preserved end-to-end (the old `to_float` path
// rounded through `float`, losing ~9 digits). sqrt(2) and exp(1) are not
// exactly representable in float, so EXPECT_DOUBLE_EQ catches the regression.
TEST_F(UnaryMathTest, DoublePrecision) {
    auto a = zt::full({1}, zt::Scalar(2.0), zt::dtype(zt::kDouble));
    EXPECT_DOUBLE_EQ(a.sqrt().data_ptr<double>()[0], std::sqrt(2.0));

    auto b = zt::full({1}, zt::Scalar(1.0), zt::dtype(zt::kDouble));
    EXPECT_DOUBLE_EQ(b.exp().data_ptr<double>()[0], std::exp(1.0));

    auto c = zt::full({1}, zt::Scalar(2.0), zt::dtype(zt::kDouble));
    EXPECT_DOUBLE_EQ(c.log().data_ptr<double>()[0], std::log(2.0));
}

// ── Half dtype smoke ───────────────────────────────────────────────────────
TEST_F(UnaryMathTest, HalfAbs) {
    auto a = zt::full({2}, zt::Scalar(zt::Half(-2.0F)), zt::dtype(zt::kHalf));
    auto r = a.abs();
    EXPECT_FLOAT_EQ(static_cast<float>(r.data_ptr<zt::Half>()[0]), 2.0F);
}

// ── domain / range edge cases (PyTorch parity) ─────────────────────────────
TEST_F(UnaryMathTest, ExpOverflow) {
    auto a = zt::full({1}, zt::Scalar(1000.0F), zt::dtype(zt::kFloat));
    EXPECT_TRUE(std::isinf(a.exp().data_ptr<float>()[0]));
}

TEST_F(UnaryMathTest, LogNegative) {
    auto a = zt::full({1}, zt::Scalar(-1.0F), zt::dtype(zt::kFloat));
    EXPECT_TRUE(std::isnan(a.log().data_ptr<float>()[0]));
}

TEST_F(UnaryMathTest, ReciprocalZero) {
    auto a = zt::zeros({1}, zt::dtype(zt::kFloat));
    EXPECT_TRUE(std::isinf(a.reciprocal().data_ptr<float>()[0]));
    EXPECT_TRUE(std::isinf(a.rsqrt().data_ptr<float>()[0]));
}

TEST_F(UnaryMathTest, AsinAcosDomain) {
    auto a = zt::full({1}, zt::Scalar(2.0F), zt::dtype(zt::kFloat));
    EXPECT_TRUE(std::isnan(a.asin().data_ptr<float>()[0]));
    EXPECT_TRUE(std::isnan(a.acos().data_ptr<float>()[0]));
}
