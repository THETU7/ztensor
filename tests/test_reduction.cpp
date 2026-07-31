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

// ===========================================================================
// §8.6.B extended reductions: prod
// ===========================================================================
TEST_F(ReductionTest, ProdFull) {
    auto p = a.prod();
    EXPECT_EQ(p.dim(), 0);
    EXPECT_EQ(p.scalar_type(), zt::kInt);
    EXPECT_EQ(p.item<int32_t>(), 0);  // includes a zero

    auto b = zt::full({3}, zt::Scalar(2), zt::dtype(zt::kInt));
    EXPECT_EQ(b.prod().item<int32_t>(), 8);  // 2*2*2
}

TEST_F(ReductionTest, ProdKeepdim) {
    auto b = zt::full({2, 2}, zt::Scalar(3), zt::dtype(zt::kInt));
    auto p = b.prod({0}, /*keepdim=*/true);  // {1, 2}
    ASSERT_EQ(p.dim(), 2);
    EXPECT_EQ(p.size(0), 1);
    EXPECT_EQ(p.size(1), 2);
    EXPECT_EQ(p.data_ptr<int32_t>()[0], 9);  // 3*3
    EXPECT_EQ(p.data_ptr<int32_t>()[1], 9);
}

TEST_F(ReductionTest, ProdEmpty) {
    auto t = zt::zeros({0, 3}, zt::dtype(zt::kFloat));
    auto p = t.prod(1);  // empty product = 1 for each of 0 rows
    EXPECT_EQ(p.numel(), 0);
}

// ===========================================================================
// §8.6.B extended reductions: argmin / argmax
// ===========================================================================
TEST_F(ReductionTest, ArgMinFull) {
    auto idx = a.argmin();
    EXPECT_EQ(idx.scalar_type(), zt::kLong);
    EXPECT_EQ(idx.item<int64_t>(), 0);  // first zero is at position 0
}

TEST_F(ReductionTest, ArgMaxFull) {
    auto idx = a.argmax();
    EXPECT_EQ(idx.scalar_type(), zt::kLong);
    EXPECT_EQ(idx.item<int64_t>(), 5);  // max=5 at position 5
}

TEST_F(ReductionTest, ArgMinDim) {
    auto am = a.argmin(0);  // column-wise: [[0,3],[1,4],[2,5]] → argmin per col
    EXPECT_EQ(am.dim(), 1);
    EXPECT_EQ(am.size(0), 3);
    const auto* p = am.data_ptr<int64_t>();
    EXPECT_EQ(p[0], 0);  // col 0: min(0,3) → row 0
    EXPECT_EQ(p[1], 0);  // col 1: min(1,4) → row 0
    EXPECT_EQ(p[2], 0);  // col 2: min(2,5) → row 0
}

TEST_F(ReductionTest, ArgMaxDim) {
    auto am = a.argmax(1);  // row-wise: [[0,1,2],[3,4,5]] → argmax per row
    EXPECT_EQ(am.dim(), 1);
    EXPECT_EQ(am.size(0), 2);
    const auto* p = am.data_ptr<int64_t>();
    EXPECT_EQ(p[0], 2);  // row 0: max(0,1,2) → col 2
    EXPECT_EQ(p[1], 2);  // row 1: max(3,4,5) → col 2
}

TEST_F(ReductionTest, ArgMinKeepdim) {
    auto am = a.argmin(1, /*keepdim=*/true);
    ASSERT_EQ(am.dim(), 2);
    EXPECT_EQ(am.size(0), 2);
    EXPECT_EQ(am.size(1), 1);
    EXPECT_EQ(am.data_ptr<int64_t>()[0], 0);
}

TEST_F(ReductionTest, ArgMinTieBreak) {
    // All elements equal: tie-breaking should pick smallest index.
    auto t = zt::full({2, 3}, zt::Scalar(5), zt::dtype(zt::kInt));
    auto idx = t.argmax(0);
    const auto* p = idx.data_ptr<int64_t>();
    // Both rows have 5 in each column → smallest index (row 0) wins.
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 0);
    EXPECT_EQ(p[2], 0);
}

// ===========================================================================
// §8.6.B extended reductions: nanmin / nanmax
// ===========================================================================
TEST(ReductionNanTest, NanMinSkipsNaN) {
    auto t = zt::full({4}, zt::Scalar(0.0), zt::dtype(zt::kFloat));
    t.data_ptr<float>()[0] = std::numeric_limits<float>::quiet_NaN();
    t.data_ptr<float>()[1] = 3.0f;
    t.data_ptr<float>()[2] = 1.0f;
    t.data_ptr<float>()[3] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FLOAT_EQ(t.nanmin().item<float>(), 1.0f);
}

TEST(ReductionNanTest, NanMaxSkipsNaN) {
    auto t = zt::full({4}, zt::Scalar(0.0), zt::dtype(zt::kFloat));
    t.data_ptr<float>()[0] = std::numeric_limits<float>::quiet_NaN();
    t.data_ptr<float>()[1] = 1.0f;
    t.data_ptr<float>()[2] = 3.0f;
    t.data_ptr<float>()[3] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FLOAT_EQ(t.nanmax().item<float>(), 3.0f);
}

TEST(ReductionNanTest, NanMinAllNaN) {
    auto t = zt::full({3}, zt::Scalar(0.0), zt::dtype(zt::kFloat));
    float nan = std::numeric_limits<float>::quiet_NaN();
    t.data_ptr<float>()[0] = nan;
    t.data_ptr<float>()[1] = nan;
    t.data_ptr<float>()[2] = nan;
    // All NaN: no valid element combines, result stays at the identity
    // (FLT_MAX for nanmin, FLT_LOWEST for nanmax).
    EXPECT_FLOAT_EQ(t.nanmin().item<float>(),
                    std::numeric_limits<float>::max());
    EXPECT_FLOAT_EQ(t.nanmax().item<float>(),
                    std::numeric_limits<float>::lowest());
}

TEST(ReductionNanTest, NanMinIntegralFallsThrough) {
    auto t = zt::full({3}, zt::Scalar(42), zt::dtype(zt::kInt));
    EXPECT_EQ(t.nanmin().item<int32_t>(), 42);
}

// ===========================================================================
// §8.6.B extended reductions: all / any
// ===========================================================================
TEST(ReductionBoolTest, AllTrue) {
    auto t = zt::full({3}, zt::Scalar(true), zt::dtype(zt::kBool));
    EXPECT_TRUE(t.all().item<bool>());
}

TEST(ReductionBoolTest, AllFalse) {
    auto t = zt::full({3}, zt::Scalar(true), zt::dtype(zt::kBool));
    t.data_ptr<bool>()[1] = false;
    EXPECT_FALSE(t.all().item<bool>());
}

TEST(ReductionBoolTest, AnyTrue) {
    auto t = zt::full({3}, zt::Scalar(false), zt::dtype(zt::kBool));
    t.data_ptr<bool>()[1] = true;
    EXPECT_TRUE(t.any().item<bool>());
}

TEST(ReductionBoolTest, AnyFalse) {
    auto t = zt::full({3}, zt::Scalar(false), zt::dtype(zt::kBool));
    EXPECT_FALSE(t.any().item<bool>());
}

TEST(ReductionBoolTest, AllAnyKeepdim) {
    auto t = zt::full({2, 2}, zt::Scalar(true), zt::dtype(zt::kBool));
    auto a0 = t.all({0}, true);
    ASSERT_EQ(a0.dim(), 2);
    EXPECT_EQ(a0.size(0), 1);
    EXPECT_EQ(a0.size(1), 2);
    EXPECT_TRUE(a0.data_ptr<bool>()[0]);
}

// ===========================================================================
// §8.6.B: count_nonzero
// ===========================================================================
TEST(ReductionCountTest, CountNonzeroFull) {
    auto t = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kInt));
    EXPECT_EQ(t.count_nonzero().item<int64_t>(), 4);  // 0,1,2,3,4 → 4 nonzero
}

TEST(ReductionCountTest, CountNonzeroAllZero) {
    auto t = zt::zeros({3, 3}, zt::dtype(zt::kFloat));
    EXPECT_EQ(t.count_nonzero().item<int64_t>(), 0);
}

// ===========================================================================
// §8.6.B: var / std
// ===========================================================================
TEST(ReductionStatTest, VarUnbiased) {
    auto t = zt::arange(1.0, 6.0, 1.0, zt::dtype(zt::kFloat));  // [1,2,3,4,5]
    auto v = t.var(true);  // ddof=1 → var = 2.5
    EXPECT_FLOAT_EQ(v.item<float>(), 2.5f);
}

TEST(ReductionStatTest, VarBiased) {
    auto t = zt::arange(1.0, 6.0, 1.0, zt::dtype(zt::kFloat));  // [1,2,3,4,5]
    auto v = t.var(false);  // ddof=0 → var = 2.0
    EXPECT_FLOAT_EQ(v.item<float>(), 2.0f);
}

TEST(ReductionStatTest, StdUnbiased) {
    auto t = zt::arange(1.0, 6.0, 1.0, zt::dtype(zt::kFloat));
    auto s = t.std(true);  // sqrt(2.5) ≈ 1.58113883
    EXPECT_NEAR(s.item<float>(), 1.58113883f, 1e-5f);
}

// ===========================================================================
// §8.6.B: norm
// ===========================================================================
TEST(ReductionNormTest, NormL1) {
    auto t = zt::arange(1.0, 4.0, 1.0, zt::dtype(zt::kFloat));   // [1,2,3]
    EXPECT_FLOAT_EQ(t.norm(zt::Scalar(1)).item<float>(), 6.0f);  // 1+2+3
}

TEST(ReductionNormTest, NormL2) {
    auto t = zt::arange(1.0, 4.0, 1.0, zt::dtype(zt::kFloat));  // [1,2,3]
    float expected = std::sqrt(1.0f + 4.0f + 9.0f);             // sqrt(14)
    EXPECT_FLOAT_EQ(t.norm(zt::Scalar(2)).item<float>(), expected);
}

TEST(ReductionNormTest, NormL0) {
    auto t = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kFloat));  // [0,1,2,3,4]
    auto n = t.norm(zt::Scalar(0)).item<float>();               // count nonzero
    EXPECT_FLOAT_EQ(n, 4.0f);
}

TEST(ReductionNormTest, NormInf) {
    auto t = zt::arange(
        -3.0, 4.0, 1.0, zt::dtype(zt::kFloat));  // [-3,-2,-1,0,1,2,3]
    EXPECT_FLOAT_EQ(t.norm(zt::Scalar(-1)).item<float>(), 3.0f);  // max abs
}

// ── reduction edge cases (PyTorch parity) ─────────────────────────────────
TEST(ReductionEdgeCases, EmptyMeanMaxMinThrow) {
    // sum of an empty set is 0 (see EmptySumFull); mean/max/min of an empty
    // set have no value, so the kernels reject them.
    auto t = zt::zeros({0}, zt::dtype(zt::kFloat));
    EXPECT_THROW(t.mean(), std::runtime_error);
    EXPECT_THROW(t.max(), std::runtime_error);
    EXPECT_THROW(t.min(), std::runtime_error);
}

TEST(ReductionEdgeCases, EmptyAllAny) {
    auto t = zt::zeros({0}, zt::dtype(zt::kBool));
    EXPECT_TRUE(t.all().item<bool>());
    EXPECT_FALSE(t.any().item<bool>());
}

TEST(ReductionEdgeCases, KeepdimEmptyDim) {
    auto t = zt::zeros({3, 0}, zt::dtype(zt::kFloat));
    auto s = t.sum(1, /*keepdim=*/true);
    ASSERT_EQ(s.dim(), 2);
    EXPECT_EQ(s.size(0), 3);
    EXPECT_EQ(s.size(1), 1);
    for (int i = 0; i < 3; ++i) EXPECT_FLOAT_EQ(s.data_ptr<float>()[i], 0.F);
}

TEST(ReductionEdgeCases, ArgMaxTieBreak) {
    // Ties resolve to the first occurrence (stable scan).
    auto t = zt::full({5}, zt::Scalar(3), zt::dtype(zt::kInt));
    EXPECT_EQ(t.argmax().item<int64_t>(), 0);
}

TEST(ReductionNormTest, NormPosInf) {
    auto t = zt::full({3}, zt::Scalar(-5.0F), zt::dtype(zt::kFloat));
    // +inf norm = max |x| (torch parity). Regression: a bare inf used to be
    // converted to int64 (UB) and fell through to the p==0 (L0) branch.
    EXPECT_FLOAT_EQ(t.norm(zt::Scalar(std::numeric_limits<double>::infinity()))
                        .item<float>(),
                    5.0f);
}

TEST(ReductionNormTest, NormNegInf) {
    auto t = zt::full({3}, zt::Scalar(-5.0F), zt::dtype(zt::kFloat));
    // -inf norm = min |x| (torch parity).
    EXPECT_FLOAT_EQ(t.norm(zt::Scalar(-std::numeric_limits<double>::infinity()))
                        .item<float>(),
                    5.0f);
}
