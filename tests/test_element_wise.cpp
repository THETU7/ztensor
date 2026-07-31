// tests/test_element_wise.cpp
//
// Unit tests for element-wise operations:
//   BinaryEW — add, sub, mul, div (tensor+tensor, tensor+scalar, scalar+tensor)
//   UnaryEW  — negate
//   Comparisons — eq, ne, lt, le, gt, ge -> Bool tensor
//   In-place and compound assignment
//   Broadcasting
//   Type promotion
//   Non-contiguous input

#include <cmath>
#include <cstdint>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ===========================================================================
// Fixture: a = [[0,1,2],[3,4,5]] (int), b = all 10 (int)
// ===========================================================================
class ElementWiseTest : public ::testing::Test {
protected:
    zt::Tensor a =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    zt::Tensor b = zt::full({2, 3}, zt::Scalar(10), zt::dtype(zt::kInt));
};

// ── Tensor + Tensor ──────────────────────────────────────────────────────
TEST_F(ElementWiseTest, TensorPlusTensor) {
    auto r = a + b;  // [[10,11,12],[13,14,15]]
    EXPECT_EQ(r.scalar_type(), zt::kInt);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 10);
    EXPECT_EQ(p[1], 11);
    EXPECT_EQ(p[5], 15);
}

TEST_F(ElementWiseTest, Sub) {
    auto r = a - b;  // [[-10,-9,-8],[-7,-6,-5]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], -10);
    EXPECT_EQ(p[5], -5);
}

TEST_F(ElementWiseTest, Mul) {
    auto r = a * b;  // [[0,10,20],[30,40,50]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[1], 10);
    EXPECT_EQ(p[5], 50);
}

// ── Scalar operands ──────────────────────────────────────────────────────
TEST_F(ElementWiseTest, TensorPlusScalar) {
    auto r = a + 5;  // [[5,6,7],[8,9,10]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 5);
    EXPECT_EQ(p[5], 10);
}

TEST_F(ElementWiseTest, ScalarPlusTensor) {
    auto r = 5 + a;
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 5);
    EXPECT_EQ(p[5], 10);
}

TEST_F(ElementWiseTest, ScalarMinusTensor) {
    auto r = 5 - a;  // [[5,4,3],[2,1,0]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 5);
    EXPECT_EQ(p[1], 4);
    EXPECT_EQ(p[5], 0);
}

TEST_F(ElementWiseTest, TensorTimesScalar) {
    auto r = a * 3;  // [[0,3,6],[9,12,15]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[3], 9);
    EXPECT_EQ(p[5], 15);
}

TEST_F(ElementWiseTest, TensorDivideScalar) {
    // int / scalar -> float (true division)
    auto r = a / 2;
    EXPECT_EQ(r.scalar_type(), zt::kFloat);
    const auto* p = r.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0f);
    EXPECT_FLOAT_EQ(p[1], 0.5f);
    EXPECT_FLOAT_EQ(p[5], 2.5f);
}

// ── Unary negation ───────────────────────────────────────────────────────
TEST_F(ElementWiseTest, Neg) {
    auto r = -a;  // [[0,-1,-2],[-3,-4,-5]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], -1);
    EXPECT_EQ(p[5], -5);
}

TEST_F(ElementWiseTest, NegFloat) {
    auto f = zt::full({3}, zt::Scalar(1.5), zt::dtype(zt::kFloat));
    auto r = -f;
    EXPECT_EQ(r.scalar_type(), zt::kFloat);
    for (int i = 0; i < 3; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], -1.5f);
}

// ── Broadcasting ─────────────────────────────────────────────────────────
TEST_F(ElementWiseTest, BroadcastingRow) {
    auto row = zt::full({3}, zt::Scalar(100), zt::dtype(zt::kInt));
    auto r = a + row;  // [[100,101,102],[103,104,105]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 100);
    EXPECT_EQ(p[2], 102);
    EXPECT_EQ(p[3], 103);
    EXPECT_EQ(p[5], 105);
}

TEST_F(ElementWiseTest, BroadcastingScalar) {
    auto r = a + zt::Scalar(50);  // effectively a + 50
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 50);
    EXPECT_EQ(p[5], 55);
}

TEST_F(ElementWiseTest, Broadcasting2DPlus1D) {
    // {2,3} + {1,3} — the 1 is broadcast.
    auto row = zt::full({1, 3}, zt::Scalar(10), zt::dtype(zt::kInt));
    auto r = a + row;
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 10);
    EXPECT_EQ(p[5], 15);
}

// ── Type promotion ───────────────────────────────────────────────────────
TEST_F(ElementWiseTest, TypePromotionIntPlusDouble) {
    auto r = a + 1.5;  // int + double -> Double
    EXPECT_EQ(r.scalar_type(), zt::kDouble);
    EXPECT_DOUBLE_EQ(r.data_ptr<double>()[0], 1.5);
    EXPECT_DOUBLE_EQ(r.data_ptr<double>()[5], 6.5);
}

TEST_F(ElementWiseTest, TypePromotionFloatPlusDouble) {
    auto f = zt::ones({3}, zt::dtype(zt::kFloat));
    auto d = zt::full({3}, zt::Scalar(2.0), zt::dtype(zt::kDouble));
    auto r = f + d;
    EXPECT_EQ(r.scalar_type(), zt::kDouble);
}

// ── True division ────────────────────────────────────────────────────────
TEST_F(ElementWiseTest, TrueDivisionTensorTensor) {
    auto num = zt::full({3}, zt::Scalar(8), zt::dtype(zt::kInt));
    auto den = zt::full({3}, zt::Scalar(0), zt::dtype(zt::kInt));
    den.data_ptr<int32_t>()[0] = 2;
    den.data_ptr<int32_t>()[1] = 4;
    den.data_ptr<int32_t>()[2] = 8;
    auto r = num / den;  // [4,2,1]
    EXPECT_EQ(r.scalar_type(), zt::kFloat);
    const auto* p = r.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 4.0f);
    EXPECT_FLOAT_EQ(p[1], 2.0f);
    EXPECT_FLOAT_EQ(p[2], 1.0f);
}

TEST_F(ElementWiseTest, ScalarDivideTensor) {
    auto den = zt::full({3}, zt::Scalar(0), zt::dtype(zt::kInt));
    den.data_ptr<int32_t>()[0] = 2;
    den.data_ptr<int32_t>()[1] = 4;
    den.data_ptr<int32_t>()[2] = 8;
    auto r = zt::Scalar(8) / den;  // [4,2,1]
    EXPECT_EQ(r.scalar_type(), zt::kFloat);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[2], 1.0f);
}

// ── Comparisons -> Bool tensors ──────────────────────────────────────────
TEST_F(ElementWiseTest, GtComparison) {
    auto c = zt::arange(1.0, 7.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto msk = c > 3;  // [[F,F,F],[T,T,T]]
    EXPECT_EQ(msk.scalar_type(), zt::kBool);
    const auto* p = msk.data_ptr<bool>();
    EXPECT_FALSE(p[0]);
    EXPECT_FALSE(p[2]);
    EXPECT_TRUE(p[3]);
    EXPECT_TRUE(p[5]);
}

TEST_F(ElementWiseTest, EqNeComparisons) {
    auto c = zt::arange(1.0, 7.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto eq = c == c;
    const auto* ep = eq.data_ptr<bool>();
    for (int i = 0; i < 6; ++i) EXPECT_TRUE(ep[i]);

    auto ne = c != c;
    const auto* np = ne.data_ptr<bool>();
    for (int i = 0; i < 6; ++i) EXPECT_FALSE(np[i]);
}

TEST_F(ElementWiseTest, LtComparison) {
    auto c = zt::arange(1.0, 7.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto msk = c < 4;  // [[T,T,T],[F,F,F]]
    const auto* p = msk.data_ptr<bool>();
    EXPECT_TRUE(p[0]);
    EXPECT_TRUE(p[2]);
    EXPECT_FALSE(p[3]);
    EXPECT_FALSE(p[5]);
}

TEST_F(ElementWiseTest, ScalarGeTensor) {
    auto c = zt::arange(1.0, 7.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto msk = 4 >= c;  // c <= 4 -> [[T,T,T],[T,F,F]]
    const auto* p = msk.data_ptr<bool>();
    EXPECT_TRUE(p[0]);
    EXPECT_TRUE(p[3]);
    EXPECT_FALSE(p[4]);
    EXPECT_FALSE(p[5]);
}

TEST_F(ElementWiseTest, LeGeComparisons) {
    auto c = zt::full({3}, zt::Scalar(5), zt::dtype(zt::kInt));
    auto le = c <= 5;
    EXPECT_TRUE(le.data_ptr<bool>()[0]);
    auto ge = c >= 5;
    EXPECT_TRUE(ge.data_ptr<bool>()[0]);
}

// ── In-place and compound assignment ─────────────────────────────────────
TEST_F(ElementWiseTest, AddInplace) {
    auto x = zt::ones({3}, zt::dtype(zt::kInt));
    x.add_(2);
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 3);
}

TEST_F(ElementWiseTest, MulInplace) {
    auto x = zt::ones({3}, zt::dtype(zt::kInt));
    x.mul_(5);
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 5);
}

TEST_F(ElementWiseTest, CompoundAssignment) {
    auto x = zt::ones({3}, zt::dtype(zt::kInt));
    x += 2;
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 3);
    x -= 1;
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 2);
    x *= 3;
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 6);
    x.neg_();
    EXPECT_EQ(x.data_ptr<int32_t>()[0], -6);
}

TEST_F(ElementWiseTest, InplaceWithTensor) {
    auto x = zt::ones({3}, zt::dtype(zt::kInt));
    auto z = zt::full({3}, zt::Scalar(2), zt::dtype(zt::kInt));
    x.mul_(z);  // [2,2,2]
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 2);
    x += z;  // [4,4,4]
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 4);
    x -= z;  // [2,2,2]
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 2);
}

// ── Non-contiguous input ─────────────────────────────────────────────────
TEST_F(ElementWiseTest, NonContiguousInput) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto mt = m.transpose();  // {3,2}, strides {1,3}
    ASSERT_FALSE(mt.is_contiguous());
    auto r = mt + mt;
    // mt = [[0,3],[1,4],[2,5]] -> mt+mt = [[0,6],[2,8],[4,10]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 6);
    EXPECT_EQ(p[2], 2);
    EXPECT_EQ(p[3], 8);
    EXPECT_EQ(p[4], 4);
    EXPECT_EQ(p[5], 10);
}

// ── Chained operations ───────────────────────────────────────────────────
TEST_F(ElementWiseTest, ChainedAddMul) {
    auto r = (a + b) * 2;  // [[20,22,24],[26,28,30]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 20);
    EXPECT_EQ(p[5], 30);
}

// ── Float arithmetic ─────────────────────────────────────────────────────
TEST(ElementWise, FloatArithmetic) {
    auto x = zt::full({2}, zt::Scalar(1.5), zt::dtype(zt::kFloat));
    auto y = zt::full({2}, zt::Scalar(2.5), zt::dtype(zt::kFloat));

    {
        auto r = x + y;
        EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 4.0f);
    }
    {
        auto r = x - y;
        EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], -1.0f);
    }
    {
        auto r = x * y;
        EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 3.75f);
    }
    {
        auto r = x / y;
        EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 0.6f);
    }
}

// ── Operator/ with scalar denominator ─────────────────────────────────────
TEST(ElementWise, ScalarDivide) {
    auto t = zt::full({3}, zt::Scalar(10), zt::dtype(zt::kFloat));
    auto r = t / 4.0f;
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 2.5f);
}

// ── Acceptance precursor ──────────────────────────────────────────────────
TEST(ElementWise, OnesPlusOnes) {
    auto r = zt::ones({4, 4}, zt::dtype(zt::kFloat)) +
             zt::ones({4, 4}, zt::dtype(zt::kFloat));
    EXPECT_EQ(r.scalar_type(), zt::kFloat);
    const auto* p = r.data_ptr<float>();
    EXPECT_EQ(p[0], 2.0f);
    EXPECT_EQ(p[15], 2.0f);
}

// ── division-by-zero edge cases (PyTorch parity) ──────────────────────────
// Float true division follows IEEE: x/0 = ±inf, 0/0 = NaN.
TEST_F(ElementWiseTest, DivideByZeroFloat) {
    auto num = zt::full({2}, zt::Scalar(1.0F), zt::dtype(zt::kFloat));
    auto den = zt::full({2}, zt::Scalar(0.0F), zt::dtype(zt::kFloat));
    den.data_ptr<float>()[1] = -0.0F;
    auto r = num / den;
    EXPECT_TRUE(std::isinf(r.data_ptr<float>()[0]));
    EXPECT_TRUE(std::isinf(r.data_ptr<float>()[1]));
    EXPECT_LT(r.data_ptr<float>()[1], 0.0F);  // 1 / -0.0 = -inf

    auto z = zt::zeros({1}, zt::dtype(zt::kFloat));
    EXPECT_TRUE(std::isnan((z / z).data_ptr<float>()[0]));
}

// Integer true division promotes to float *before* the divide, so a zero
// denominator yields ±inf instead of UB.
TEST_F(ElementWiseTest, DivideByZeroInt) {
    auto num = zt::full({2}, zt::Scalar(1), zt::dtype(zt::kInt));
    auto den = zt::zeros({2}, zt::dtype(zt::kInt));
    auto r = num / den;
    EXPECT_EQ(r.scalar_type(), zt::kFloat);
    EXPECT_TRUE(std::isinf(r.data_ptr<float>()[0]));
}
