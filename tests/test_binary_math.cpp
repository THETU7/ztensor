// tests/test_binary_math.cpp
//
// Unit tests for binary/ternary mathematical operators (§8.6.A):
//   pow, fmod, remainder, maximum, minimum, atan2, hypot,
//   logical_and, logical_or, logical_xor,
//   bitwise_and, bitwise_or, bitwise_xor, lshift, rshift,
//   where, clamp, clamp_min, clamp_max

#include <cmath>
#include <cstdint>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ===========================================================================
// Fixture
// ===========================================================================
class BinaryMathTest : public ::testing::Test {
protected:
    zt::Tensor a =
        zt::arange(0.0F, 4.0F, 1.0F, zt::dtype(zt::kFloat));  // [0,1,2,3]
    zt::Tensor b = zt::full({4}, zt::Scalar(2.0F), zt::dtype(zt::kFloat));
};

// ── pow ────────────────────────────────────────────────────────────────────
TEST_F(BinaryMathTest, Pow) {
    auto r = a.pow(b);  // a^2
    const auto* p = r.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0F);
    EXPECT_FLOAT_EQ(p[1], 1.0F);
    EXPECT_FLOAT_EQ(p[2], 4.0F);
    EXPECT_FLOAT_EQ(p[3], 9.0F);
}

TEST_F(BinaryMathTest, PowScalar) {
    auto r = a.pow(zt::Scalar(2.0F));
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[2], 4.0F);
}

TEST_F(BinaryMathTest, PowFreeFunction) {
    auto r = zt::pow(a, b);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[2], 4.0F);
}

TEST_F(BinaryMathTest, InplacePow) {
    auto x = a.clone();
    x.pow_(b);
    EXPECT_FLOAT_EQ(x.data_ptr<float>()[2], 4.0F);
}

// ── fmod ───────────────────────────────────────────────────────────────────
TEST_F(BinaryMathTest, Fmod) {
    auto r = a.fmod(b);  // [0%2, 1%2, 2%2, 3%2]
    const auto* p = r.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0F);
    EXPECT_FLOAT_EQ(p[1], 1.0F);
    EXPECT_FLOAT_EQ(p[2], 0.0F);
    EXPECT_FLOAT_EQ(p[3], 1.0F);
}

// ── remainder (IEEE 754) ───────────────────────────────────────────────────
TEST_F(BinaryMathTest, Remainder) {
    auto r = a.remainder(b);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[1], 1.0F);
}

// ── maximum / minimum ──────────────────────────────────────────────────────
TEST_F(BinaryMathTest, Maximum) {
    auto r = a.maximum(b);
    const auto* p = r.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 2.0F);  // max(0,2)
    EXPECT_FLOAT_EQ(p[1], 2.0F);  // max(1,2)
    EXPECT_FLOAT_EQ(p[2], 2.0F);  // max(2,2)
    EXPECT_FLOAT_EQ(p[3], 3.0F);  // max(3,2)
}

TEST_F(BinaryMathTest, Minimum) {
    auto r = a.minimum(b);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[3], 2.0F);  // min(3,2)
}

TEST_F(BinaryMathTest, MaximumScalar) {
    auto r = a.maximum(zt::Scalar(2));
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 2.0F);
}

// ── atan2 ──────────────────────────────────────────────────────────────────
TEST_F(BinaryMathTest, Atan2) {
    auto x = zt::full({2}, zt::Scalar(1.0F), zt::dtype(zt::kFloat));
    auto y = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    auto r = y.atan2(x);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);  // atan2(0,1)=0
}

// ── hypot ──────────────────────────────────────────────────────────────────
TEST_F(BinaryMathTest, Hypot) {
    auto x = zt::full({2}, zt::Scalar(3.0F), zt::dtype(zt::kFloat));
    auto y = zt::full({2}, zt::Scalar(4.0F), zt::dtype(zt::kFloat));
    auto r = x.hypot(y);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 5.0F);
}

// ── logical_and / logical_or / logical_xor ─────────────────────────────────
TEST_F(BinaryMathTest, LogicalAnd) {
    auto t = zt::full({3}, zt::Scalar(true), zt::dtype(zt::kBool));
    auto f = zt::full({3}, zt::Scalar(false), zt::dtype(zt::kBool));
    auto r = t.logical_and(f);
    EXPECT_EQ(r.scalar_type(), zt::kBool);
    for (int i = 0; i < 3; ++i) EXPECT_FALSE(r.data_ptr<bool>()[i]);
}

TEST_F(BinaryMathTest, LogicalOr) {
    auto t = zt::full({3}, zt::Scalar(true), zt::dtype(zt::kBool));
    auto f = zt::full({3}, zt::Scalar(false), zt::dtype(zt::kBool));
    auto r = t.logical_or(f);
    for (int i = 0; i < 3; ++i) EXPECT_TRUE(r.data_ptr<bool>()[i]);
}

TEST_F(BinaryMathTest, LogicalXor) {
    auto t = zt::full({3}, zt::Scalar(true), zt::dtype(zt::kBool));
    auto r = t.logical_xor(t);
    for (int i = 0; i < 3; ++i) EXPECT_FALSE(r.data_ptr<bool>()[i]);
}

// ── bitwise ops (int) ──────────────────────────────────────────────────────
TEST_F(BinaryMathTest, BitwiseAnd) {
    auto x = zt::full({3}, zt::Scalar(0xF), zt::dtype(zt::kInt));
    auto y = zt::full({3}, zt::Scalar(0x3), zt::dtype(zt::kInt));
    auto r = x.bitwise_and(y);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(r.data_ptr<int32_t>()[i], 0x3);
}

TEST_F(BinaryMathTest, BitwiseOr) {
    auto x = zt::full({3}, zt::Scalar(0x8), zt::dtype(zt::kInt));
    auto y = zt::full({3}, zt::Scalar(0x3), zt::dtype(zt::kInt));
    auto r = x.bitwise_or(y);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(r.data_ptr<int32_t>()[i], 0xB);
}

TEST_F(BinaryMathTest, BitwiseXor) {
    auto x = zt::full({3}, zt::Scalar(0xF), zt::dtype(zt::kInt));
    auto y = zt::full({3}, zt::Scalar(0x3), zt::dtype(zt::kInt));
    auto r = x.bitwise_xor(y);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(r.data_ptr<int32_t>()[i], 0xC);
}

TEST_F(BinaryMathTest, Lshift) {
    auto x = zt::full({3}, zt::Scalar(1), zt::dtype(zt::kInt));
    auto y = zt::full({3}, zt::Scalar(3), zt::dtype(zt::kInt));
    auto r = x.lshift(y);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(r.data_ptr<int32_t>()[i], 8);
}

TEST_F(BinaryMathTest, Rshift) {
    auto x = zt::full({3}, zt::Scalar(8), zt::dtype(zt::kInt));
    auto y = zt::full({3}, zt::Scalar(2), zt::dtype(zt::kInt));
    auto r = x.rshift(y);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(r.data_ptr<int32_t>()[i], 2);
}

TEST_F(BinaryMathTest, FloatRejectsBitwise) {
    auto x = zt::full({2}, zt::Scalar(1.0F), zt::dtype(zt::kFloat));
    auto y = zt::full({2}, zt::Scalar(2.0F), zt::dtype(zt::kFloat));
    EXPECT_THROW(x.bitwise_and(y), std::runtime_error);
}

// ── where ──────────────────────────────────────────────────────────────────
TEST_F(BinaryMathTest, Where) {
    auto cond = zt::full({4}, zt::Scalar(true), zt::dtype(zt::kBool));
    auto x = zt::full({4}, zt::Scalar(1.0F), zt::dtype(zt::kFloat));
    auto y = zt::full({4}, zt::Scalar(2.0F), zt::dtype(zt::kFloat));
    auto r = zt::Tensor::where(cond, x, y);
    for (int i = 0; i < 4; ++i)
        EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 1.0F);
}

TEST_F(BinaryMathTest, WhereMixedCond) {
    auto cond = zt::full({4}, zt::Scalar(false), zt::dtype(zt::kBool));
    auto x = zt::full({4}, zt::Scalar(10), zt::dtype(zt::kInt));
    auto y = zt::full({4}, zt::Scalar(20), zt::dtype(zt::kInt));
    auto r = zt::Tensor::where(cond, x, y);
    for (int i = 0; i < 4; ++i) EXPECT_EQ(r.data_ptr<int32_t>()[i], 20);
}

TEST_F(BinaryMathTest, WhereBroadcast) {
    auto cond = zt::full({1}, zt::Scalar(true), zt::dtype(zt::kBool));
    auto x = zt::full({3}, zt::Scalar(7.0F), zt::dtype(zt::kFloat));
    auto y = zt::full({3}, zt::Scalar(8.0F), zt::dtype(zt::kFloat));
    auto r = zt::Tensor::where(cond, x, y);
    for (int i = 0; i < 3; ++i)
        EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 7.0F);
}

// ── clamp ──────────────────────────────────────────────────────────────────
TEST_F(BinaryMathTest, Clamp) {
    auto x = zt::arange(0.0F, 5.0F, 1.0F, zt::dtype(zt::kFloat));
    // [0, 1, 2, 3, 4]
    auto r = x.clamp(zt::Scalar(1.0F), zt::Scalar(3.0F));
    const auto* p = r.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 1.0F);
    EXPECT_FLOAT_EQ(p[1], 1.0F);
    EXPECT_FLOAT_EQ(p[2], 2.0F);
    EXPECT_FLOAT_EQ(p[3], 3.0F);
    EXPECT_FLOAT_EQ(p[4], 3.0F);
}

TEST_F(BinaryMathTest, ClampMin) {
    auto x = zt::arange(0.0F, 4.0F, 1.0F, zt::dtype(zt::kFloat));
    auto r = x.clamp_min(zt::Scalar(2.0F));
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 2.0F);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[3], 3.0F);
}

TEST_F(BinaryMathTest, ClampMax) {
    auto x = zt::arange(0.0F, 4.0F, 1.0F, zt::dtype(zt::kFloat));
    auto r = x.clamp_max(zt::Scalar(2.0F));
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.0F);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[2], 2.0F);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[3], 2.0F);
}

TEST_F(BinaryMathTest, ClampInplace) {
    auto x = zt::arange(0.0F, 4.0F, 1.0F, zt::dtype(zt::kFloat));
    x.clamp_(zt::Scalar(1.0F), zt::Scalar(2.0F));
    EXPECT_FLOAT_EQ(x.data_ptr<float>()[0], 1.0F);
    EXPECT_FLOAT_EQ(x.data_ptr<float>()[3], 2.0F);
}

// ── Broadcasting for binary ops ────────────────────────────────────────────
TEST_F(BinaryMathTest, BroadcastPow) {
    auto scalar = zt::full({1}, zt::Scalar(2.0F), zt::dtype(zt::kFloat));
    auto vec = zt::full({4}, zt::Scalar(3.0F), zt::dtype(zt::kFloat));
    auto r = scalar.pow(vec);  // 2^3 broadcast
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 8.0F);
}

// ── Scalar overload for pow ────────────────────────────────────────────────
TEST_F(BinaryMathTest, ScalarPowTensor) {
    auto b = zt::full({3}, zt::Scalar(2.0F), zt::dtype(zt::kFloat));
    auto r = zt::pow(zt::Scalar(3.0F), b);  // 3^2
    for (int i = 0; i < 3; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 9.0F);
}
