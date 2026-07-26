// tests/test_reduction.cpp
//
// Unit tests for reduction operations:
//   sum, mean, max, min — full (all axes) and per-axis
//   keepdim, negative dim indexing, non-contiguous input, float dtype
//   preservation

#include <cmath>
#include <cstdint>
#include <limits>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ===========================================================================
// Fixture: a = [[0,1,2],[3,4,5]] (int)
// ===========================================================================
class ReductionTest : public ::testing::Test {
protected:
    zt::Tensor a =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
};

// ── Full reductions ──────────────────────────────────────────────────────
TEST_F(ReductionTest, FullSum) {
    auto s = a.sum();
    EXPECT_EQ(s.dim(), 0);
    EXPECT_EQ(s.numel(), 1);
    EXPECT_EQ(s.scalar_type(), zt::kInt);
    EXPECT_EQ(s.item<int32_t>(), 15);  // 0+1+2+3+4+5
}

TEST_F(ReductionTest, FullMinMax) {
    EXPECT_EQ(a.min().item<int32_t>(), 0);
    EXPECT_EQ(a.max().item<int32_t>(), 5);
}

TEST_F(ReductionTest, FullMean) {
    auto m = a.mean();
    EXPECT_EQ(m.scalar_type(), zt::kFloat);  // int mean -> Float
    EXPECT_FLOAT_EQ(m.item<float>(), 2.5f);  // 15/6
}

// ── Per-axis reductions ──────────────────────────────────────────────────
TEST_F(ReductionTest, SumDim0) {
    auto s0 = a.sum(0);  // column sums -> [3,5,7]
    EXPECT_EQ(s0.dim(), 1);
    EXPECT_EQ(s0.size(0), 3);
    const auto* p = s0.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[1], 5);
    EXPECT_EQ(p[2], 7);
}

TEST_F(ReductionTest, SumDim1) {
    auto s1 = a.sum(1);  // row sums -> [3,12]
    EXPECT_EQ(s1.dim(), 1);
    EXPECT_EQ(s1.size(0), 2);
    const auto* p = s1.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[1], 12);
}

TEST_F(ReductionTest, MeanDim1) {
    auto m1 = a.mean(1);  // [(0+1+2)/3, (3+4+5)/3] = [1,4]
    EXPECT_EQ(m1.scalar_type(), zt::kFloat);
    EXPECT_FLOAT_EQ(m1.data_ptr<float>()[0], 1.0f);
    EXPECT_FLOAT_EQ(m1.data_ptr<float>()[1], 4.0f);
}

TEST_F(ReductionTest, MaxDim0MinDim1) {
    auto mx0 = a.max(0);  // [3,4,5]
    auto mn1 = a.min(1);  // [0,3]
    const auto* mxp = mx0.data_ptr<int32_t>();
    const auto* mnp = mn1.data_ptr<int32_t>();
    EXPECT_EQ(mxp[0], 3);
    EXPECT_EQ(mxp[1], 4);
    EXPECT_EQ(mxp[2], 5);
    EXPECT_EQ(mnp[0], 0);
    EXPECT_EQ(mnp[1], 3);
}

// ── keepdim ──────────────────────────────────────────────────────────────
TEST_F(ReductionTest, Keepdim) {
    auto s0k = a.sum(0, /*keepdim=*/true);
    EXPECT_EQ(s0k.dim(), 2);
    EXPECT_EQ(s0k.size(0), 1);
    EXPECT_EQ(s0k.size(1), 3);
    EXPECT_EQ(s0k.data_ptr<int32_t>()[1], 5);
}

TEST_F(ReductionTest, KeepdimDim1) {
    auto s1k = a.sum(1, true);
    EXPECT_EQ(s1k.dim(), 2);
    EXPECT_EQ(s1k.size(0), 2);
    EXPECT_EQ(s1k.size(1), 1);
    EXPECT_EQ(s1k.data_ptr<int32_t>()[0], 3);
    EXPECT_EQ(s1k.data_ptr<int32_t>()[1], 12);
}

// ── Float dtype preservation ─────────────────────────────────────────────
TEST_F(ReductionTest, FloatMeanPreservesDtype) {
    auto af = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat));  // [0,1,2,3]
    auto m = af.mean();
    EXPECT_EQ(m.scalar_type(), zt::kFloat);
    EXPECT_FLOAT_EQ(m.item<float>(), 1.5f);  // 6/4
}

TEST_F(ReductionTest, FloatSumPreservesDtype) {
    auto af = zt::ones({3, 2}, zt::dtype(zt::kFloat));
    auto s = af.sum();
    EXPECT_EQ(s.scalar_type(), zt::kFloat);
    EXPECT_FLOAT_EQ(s.item<float>(), 6.0f);
}

// ── Double dtype ─────────────────────────────────────────────────────────
TEST_F(ReductionTest, DoubleReduction) {
    auto d = zt::full({2, 2}, zt::Scalar(1.5), zt::dtype(zt::kDouble));
    auto s = d.sum();
    EXPECT_EQ(s.scalar_type(), zt::kDouble);
    EXPECT_DOUBLE_EQ(s.item<double>(), 6.0);
}

// ── Non-contiguous input ─────────────────────────────────────────────────
TEST_F(ReductionTest, NonContiguousSum) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto mt = m.transpose();  // {3,2}, strides {1,3} — mt = [[0,3],[1,4],[2,5]]
    ASSERT_FALSE(mt.is_contiguous());
    auto s = mt.sum(1);  // sum along dim 1 -> [3,5,7]
    const auto* p = s.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[1], 5);
    EXPECT_EQ(p[2], 7);
}

TEST_F(ReductionTest, NonContiguousMean) {
    // mt = [[0,3],[1,4],[2,5]], mean(1) = [(0+3)/2, (1+4)/2, (2+5)/2]
    //                              = [1.5, 2.5, 3.5]
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto mt = m.transpose();
    auto mn = mt.mean(1);
    EXPECT_FLOAT_EQ(mn.data_ptr<float>()[0], 1.5f);
    EXPECT_FLOAT_EQ(mn.data_ptr<float>()[1], 2.5f);
    EXPECT_FLOAT_EQ(mn.data_ptr<float>()[2], 3.5f);
}

// ── Negative dim indexing ────────────────────────────────────────────────
TEST_F(ReductionTest, NegativeDim) {
    auto s = a.sum({-1});  // equivalent to sum(1)
    const auto* p = s.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[1], 12);
}

TEST_F(ReductionTest, NegativeDim0) {
    auto s = a.sum({-2});  // equivalent to sum(0)
    const auto* p = s.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[1], 5);
    EXPECT_EQ(p[2], 7);
}

// ── Multi-axis reduction ─────────────────────────────────────────────────
TEST_F(ReductionTest, SumMultipleAxes) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    auto s = t.sum({0, 2});  // sum over dims 0 and 2 -> shape {3}
    EXPECT_EQ(s.dim(), 1);
    EXPECT_EQ(s.size(0), 3);
}

// ── Reduction over size-1 dim ────────────────────────────────────────────
TEST_F(ReductionTest, SizeOneDim) {
    auto t = zt::ones({1, 5}, zt::dtype(zt::kFloat));
    auto s = t.sum(0);
    EXPECT_EQ(s.dim(), 1);
    EXPECT_EQ(s.size(0), 5);
    for (int i = 0; i < 5; ++i) EXPECT_FLOAT_EQ(s.data_ptr<float>()[i], 1.0f);
}

// ── Edge cases ───────────────────────────────────────────────────────────
TEST_F(ReductionTest, OneElementTensor) {
    auto t = zt::full({1}, zt::Scalar(42), zt::dtype(zt::kInt));
    EXPECT_EQ(t.sum().item<int32_t>(), 42);
    EXPECT_EQ(t.mean().item<float>(), 42.0f);
    EXPECT_EQ(t.max().item<int32_t>(), 42);
    EXPECT_EQ(t.min().item<int32_t>(), 42);
}

TEST_F(ReductionTest, ZeroDimInput) {
    auto t = zt::full({}, zt::Scalar(7), zt::dtype(zt::kInt));
    EXPECT_EQ(t.sum().item<int32_t>(), 7);
}

// ── Acceptance ───────────────────────────────────────────────────────────
TEST(ReductionAcceptance, OnesAddOnesSum) {
    const auto total = zt::ones({4, 4}, zt::dtype(zt::kFloat))
                           .add(zt::ones({4, 4}, zt::dtype(zt::kFloat)))
                           .sum();
    EXPECT_EQ(total.dim(), 0);
    EXPECT_FLOAT_EQ(total.item<float>(), 32.0f);
}

// ===========================================================================
// keepdim parity — today only Sum has a keepdim test; exercise the other ops.
// PyTorch test_reductions.py::test_dim_single_keepdim is the canonical case.
// ===========================================================================
TEST_F(ReductionTest, MeanKeepDim) {
    // mean over dim 0 with keepdim: shape {2,3} -> {1,3}.
    auto m = a.mean({0}, /*keepdim=*/true);
    ASSERT_EQ(m.dim(), 2);
    EXPECT_EQ(m.size(0), 1);
    EXPECT_EQ(m.size(1), 3);
    EXPECT_EQ(m.scalar_type(), zt::kFloat);
    EXPECT_FLOAT_EQ(m.data_ptr<float>()[0], 1.5f);  // (0+3)/2
    EXPECT_FLOAT_EQ(m.data_ptr<float>()[1], 2.5f);  // (1+4)/2
    EXPECT_FLOAT_EQ(m.data_ptr<float>()[2], 3.5f);  // (2+5)/2
}

TEST_F(ReductionTest, MaxKeepDim) {
    auto mx = a.max({1}, /*keepdim=*/true);  // row max -> {2,1}
    ASSERT_EQ(mx.dim(), 2);
    EXPECT_EQ(mx.size(0), 2);
    EXPECT_EQ(mx.size(1), 1);
    EXPECT_EQ(mx.scalar_type(), zt::kInt);
    EXPECT_EQ(mx.data_ptr<int32_t>()[0], 2);
    EXPECT_EQ(mx.data_ptr<int32_t>()[1], 5);
}

TEST_F(ReductionTest, MinKeepDim) {
    auto mn = a.min({0}, /*keepdim=*/true);  // column min -> {1,3}
    ASSERT_EQ(mn.dim(), 2);
    EXPECT_EQ(mn.size(0), 1);
    EXPECT_EQ(mn.size(1), 3);
    EXPECT_EQ(mn.data_ptr<int32_t>()[0], 0);
    EXPECT_EQ(mn.data_ptr<int32_t>()[1], 1);
    EXPECT_EQ(mn.data_ptr<int32_t>()[2], 2);
}

TEST_F(ReductionTest, MultiAxisKeepDim) {
    // sum over {0,1} of {2,3} with keepdim -> {1,1}.
    auto s = a.sum({0, 1}, /*keepdim=*/true);
    ASSERT_EQ(s.dim(), 2);
    EXPECT_EQ(s.size(0), 1);
    EXPECT_EQ(s.size(1), 1);
    EXPECT_EQ(s.item<int32_t>(), 15);
}

TEST_F(ReductionTest, MultiAxisUnsorted) {
    // PyTorch test_dim_multi_unsorted: {1,0} must equal {0,1}.
    auto s01 = a.sum({0, 1});
    auto s10 = a.sum({1, 0});
    ASSERT_EQ(s01.dim(), 0);
    ASSERT_EQ(s10.dim(), 0);
    EXPECT_EQ(s01.item<int32_t>(), s10.item<int32_t>());
}

// ===========================================================================
// Error paths (PyTorch test_dim_offbounds / test_dim_multi_duplicate).
// ===========================================================================
TEST_F(ReductionTest, DuplicateDimThrows) {
    EXPECT_THROW(a.sum({0, 0}), std::runtime_error);
    EXPECT_THROW(a.sum({1, 1}), std::runtime_error);
}

TEST_F(ReductionTest, DimOutOfBoundsThrows) {
    // dim == ndim is one-past-the-end (valid dims are 0..ndim-1).
    EXPECT_THROW(a.sum({2}), std::runtime_error);
    // negative out of range: for a 2-D tensor, valid negatives are -1,-2.
    EXPECT_THROW(a.sum({-3}), std::runtime_error);
}

TEST_F(ReductionTest, DimNdimBoundary) {
    // dim == ndim-1 (last) and dim == -(ndim) (first) are both legal.
    EXPECT_NO_THROW(a.sum({a.dim() - 1}));
    EXPECT_NO_THROW(a.sum({-a.dim()}));
}

// ===========================================================================
// Empty-tensor reduction (PyTorch test_dim_empty). Only sum/mean are defined
// on an empty reduction set (sum=0, mean=NaN); min/max of an empty set is
// undefined, so we restrict to sum/mean here.
// ===========================================================================
TEST(ReductionEdgeCases, EmptySumDim) {
    auto t = zt::zeros({3, 0}, zt::dtype(zt::kFloat));
    auto s = t.sum(1);  // each row contributes nothing -> {3} all zero
    ASSERT_EQ(s.dim(), 1);
    ASSERT_EQ(s.size(0), 3);
    for (int i = 0; i < 3; ++i) EXPECT_FLOAT_EQ(s.data_ptr<float>()[i], 0.F);
}

TEST(ReductionEdgeCases, EmptySumFull) {
    auto t = zt::zeros({0, 4}, zt::dtype(zt::kFloat));
    auto s = t.sum();  // empty set -> 0
    ASSERT_EQ(s.dim(), 0);
    EXPECT_FLOAT_EQ(s.item<float>(), 0.F);
}

// ===========================================================================
// Integer-promotion: sum/min/max preserve the input dtype; mean of an integer
// tensor upcasts to Float (matches PyTorch's default accdtype rules).
// ===========================================================================
TEST(ReductionEdgeCases, IntegerDtypePreserved) {
    auto t = zt::full({2, 2}, zt::Scalar(3), zt::dtype(zt::kLong));
    EXPECT_EQ(t.sum().scalar_type(), zt::kLong);
    EXPECT_EQ(t.max().scalar_type(), zt::kLong);
    EXPECT_EQ(t.min().scalar_type(), zt::kLong);
}

TEST(ReductionEdgeCases, IntegerMeanPromotesToFloat) {
    auto t = zt::full({2, 2}, zt::Scalar(3), zt::dtype(zt::kInt));
    auto m = t.mean();
    EXPECT_EQ(m.scalar_type(), zt::kFloat);
    EXPECT_FLOAT_EQ(m.item<float>(), 3.0f);
}

// ===========================================================================
// Inf-aware min/max (PyTorch test_max_with_inf / test_min_with_inf).
// ===========================================================================
TEST(ReductionEdgeCases, MaxWithInf) {
    float inf = std::numeric_limits<float>::infinity();
    auto t = zt::full({3}, inf, zt::dtype(zt::kFloat));
    t.data_ptr<float>()[1] = 1.0f;
    EXPECT_TRUE(std::isinf(t.max().item<float>()));
    EXPECT_GT(t.max().item<float>(), 0.F);  // +inf, not -inf
}

TEST(ReductionEdgeCases, MinWithNegInf) {
    float ninf = -std::numeric_limits<float>::infinity();
    auto t = zt::full({3}, ninf, zt::dtype(zt::kFloat));
    t.data_ptr<float>()[1] = 1.0f;
    EXPECT_TRUE(std::isinf(t.min().item<float>()));
    EXPECT_LT(t.min().item<float>(), 0.F);  // -inf, not +inf
}
