// tests/test_tensor_views.cpp
//
// Unit tests for tensor view operations (all zero-copy — share the Blob):
//   view, reshape, transpose, permute, squeeze, unsqueeze, flatten, slice,
//   expand

#include <cstdint>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ===========================================================================
// view — reinterpret shape (must be same numel, contiguous)
// ===========================================================================
TEST(TensorViews, ViewReshapesContiguous) {
    auto ones = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    auto v = ones.view({6});
    EXPECT_EQ(v.numel(), 6);
    EXPECT_EQ(v.size(0), 6);
    EXPECT_EQ(v.dim(), 1);
    EXPECT_TRUE(v.is_contiguous());

    // Zero-copy: same data pointer.
    EXPECT_EQ(v.data_ptr<float>(), ones.data_ptr<float>());

    // Mutate via the view -> visible in the original.
    v.data_ptr<float>()[0] = 42.0f;
    EXPECT_EQ(*ones.data_ptr<float>(), 42.0f);
}

TEST(TensorViews, ViewHigherDim) {
    auto flat = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kInt));  // [0..11]
    auto v = flat.view({3, 4});
    EXPECT_EQ(v.dim(), 2);
    EXPECT_EQ(v.size(0), 3);
    EXPECT_EQ(v.size(1), 4);
    EXPECT_EQ(v.data_ptr<int32_t>(), flat.data_ptr<int32_t>());
}

TEST(TensorViews, ViewTo0D) {
    auto t = zt::ones({1}, zt::dtype(zt::kFloat));
    auto v = t.view({});
    EXPECT_EQ(v.dim(), 0);
    EXPECT_EQ(v.numel(), 1);
}

// ===========================================================================
// reshape — view when contiguous, copy when not
// ===========================================================================
TEST(TensorViews, ReshapeContiguous) {
    auto rng = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt));
    auto r = rng.reshape({2, 3});
    EXPECT_EQ(r.numel(), 6);
    EXPECT_EQ(r.dim(), 2);
    EXPECT_EQ(r.data_ptr<int32_t>(), rng.data_ptr<int32_t>());  // same pointer
}

TEST(TensorViews, ReshapeOneDim) {
    auto rng = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kInt));
    auto r = rng.reshape({5});
    EXPECT_EQ(r.numel(), 5);
    EXPECT_EQ(r.data_ptr<int32_t>(), rng.data_ptr<int32_t>());
}

// ===========================================================================
// transpose — swap two axes
// ===========================================================================
TEST(TensorViews, Transpose2D) {
    auto base = zt::full({2, 3}, zt::Scalar(0), zt::dtype(zt::kInt));
    for (int i = 0; i < 6; ++i) base.data_ptr<int32_t>()[i] = i;  // 0..5

    auto tr = base.transpose();  // {3,2}, strides {1,3}
    EXPECT_EQ(tr.size(0), 3);
    EXPECT_EQ(tr.size(1), 2);
    EXPECT_FALSE(tr.is_contiguous());
    EXPECT_EQ(tr.stride(0), 1);
    EXPECT_EQ(tr.stride(1), 3);

    // tr[r][c] = base[c][r] = base[c*3 + r]
    auto idx = [&](int r, int c) {
        return tr.data_ptr<int32_t>()[r * tr.stride(0) + c * tr.stride(1)];
    };
    EXPECT_EQ(idx(0, 0), 0);
    EXPECT_EQ(idx(1, 0), 1);
    EXPECT_EQ(idx(0, 1), 3);
}

TEST(TensorViews, TransposeRoundTrip) {
    auto base = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto tr = base.transpose();  // {3, 2}
    auto back = tr.transpose();  // {2, 3}
    EXPECT_EQ(back.size(0), 2);
    EXPECT_EQ(back.size(1), 3);
    EXPECT_TRUE(back.is_contiguous());
    EXPECT_EQ(back.data_ptr<int32_t>(), base.data_ptr<int32_t>());
}

TEST(TensorViews, TransposeSpecifyAxes) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    // transpose dims 0 and 2 -> {4, 3, 2}
    auto tr = t.transpose(0, 2);
    EXPECT_EQ(tr.size(0), 4);
    EXPECT_EQ(tr.size(1), 3);
    EXPECT_EQ(tr.size(2), 2);
}

// ===========================================================================
// contiguous — materialize a contiguous copy when needed
// ===========================================================================
TEST(TensorViews, ContiguousMaterializesCopy) {
    auto base = zt::full({2, 3}, zt::Scalar(0), zt::dtype(zt::kInt));
    for (int i = 0; i < 6; ++i) base.data_ptr<int32_t>()[i] = i;
    auto tr = base.transpose();  // {3,2}, strides {1,3}
    ASSERT_FALSE(tr.is_contiguous());

    auto contig = tr.contiguous();
    EXPECT_TRUE(contig.is_contiguous());
    // Row-major of transposed view: {0,3,1,4,2,5}
    const int32_t* cp = contig.data_ptr<int32_t>();
    EXPECT_EQ(cp[0], 0);
    EXPECT_EQ(cp[1], 3);
    EXPECT_EQ(cp[2], 1);
    EXPECT_EQ(cp[3], 4);
    EXPECT_EQ(cp[4], 2);
    EXPECT_EQ(cp[5], 5);

    // Independent copy: mutate contig doesn't affect base.
    contig.data_ptr<int32_t>()[0] = 99;
    EXPECT_EQ(base.data_ptr<int32_t>()[0], 0);
}

TEST(TensorViews, ContiguousOnAlreadyContiguous) {
    auto t = zt::ones({3, 4}, zt::dtype(zt::kFloat));
    ASSERT_TRUE(t.is_contiguous());
    auto c = t.contiguous();
    EXPECT_EQ(c.data_ptr<float>(), t.data_ptr<float>());  // same pointer
}

// ===========================================================================
// squeeze — remove size-1 dimensions
// ===========================================================================
TEST(TensorViews, SqueezeAll) {
    auto t = zt::ones({1, 3, 1}, zt::dtype(zt::kInt));
    auto sq = t.squeeze();
    EXPECT_EQ(sq.dim(), 1);
    EXPECT_EQ(sq.size(0), 3);
}

TEST(TensorViews, SqueezeSpecificDim) {
    auto t = zt::ones({1, 3, 1}, zt::dtype(zt::kInt));
    auto sq = t.squeeze(0);
    EXPECT_EQ(sq.dim(), 2);
    EXPECT_EQ(sq.size(0), 3);
    EXPECT_EQ(sq.size(1), 1);
}

TEST(TensorViews, SqueezeNoOp) {
    auto t = zt::ones({2, 3}, zt::dtype(zt::kInt));
    auto sq = t.squeeze();
    EXPECT_EQ(sq.dim(), 2);  // no dims of size 1 to squeeze
}

// ===========================================================================
// unsqueeze — add a size-1 dimension
// ===========================================================================
TEST(TensorViews, Unsqueeze) {
    auto t = zt::ones({3}, zt::dtype(zt::kInt));
    auto u0 = t.unsqueeze(0);
    EXPECT_EQ(u0.dim(), 2);
    EXPECT_EQ(u0.size(0), 1);
    EXPECT_EQ(u0.size(1), 3);

    auto u1 = t.unsqueeze(1);
    EXPECT_EQ(u1.dim(), 2);
    EXPECT_EQ(u1.size(0), 3);
    EXPECT_EQ(u1.size(1), 1);
}

// ===========================================================================
// permute — general axis permutation
// ===========================================================================
TEST(TensorViews, Permute) {
    auto base = zt::full({2, 3}, zt::Scalar(0), zt::dtype(zt::kInt));
    for (int i = 0; i < 6; ++i) base.data_ptr<int32_t>()[i] = i;

    // permute({1, 0}) is equivalent to transpose on 2-D.
    auto p = base.permute({1, 0});
    EXPECT_EQ(p.size(0), 3);
    EXPECT_EQ(p.size(1), 2);
}

TEST(TensorViews, Permute3D) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    auto p = t.permute({2, 0, 1});  // {4, 2, 3}
    EXPECT_EQ(p.size(0), 4);
    EXPECT_EQ(p.size(1), 2);
    EXPECT_EQ(p.size(2), 3);
}

// ===========================================================================
// flatten — collapse to 1-D
// ===========================================================================
TEST(TensorViews, FlattenAll) {
    auto base = zt::full({2, 3}, zt::Scalar(0), zt::dtype(zt::kInt));
    for (int i = 0; i < 6; ++i) base.data_ptr<int32_t>()[i] = i;

    auto fl = base.flatten();
    EXPECT_EQ(fl.dim(), 1);
    EXPECT_EQ(fl.numel(), 6);
    for (int i = 0; i < 6; ++i) EXPECT_EQ(fl.data_ptr<int32_t>()[i], i);
}

TEST(TensorViews, FlattenRange) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    // flatten dims 1-2: {2, 3*4} = {2, 12}
    auto fl = t.flatten(1, 2);
    EXPECT_EQ(fl.dim(), 2);
    EXPECT_EQ(fl.size(0), 2);
    EXPECT_EQ(fl.size(1), 12);
}

// ===========================================================================
// slice — extract a sub-view along one axis
// ===========================================================================
TEST(TensorViews, Slice) {
    auto base = zt::full({2, 3}, zt::Scalar(0), zt::dtype(zt::kInt));
    for (int i = 0; i < 6; ++i) base.data_ptr<int32_t>()[i] = i;

    // Slice row 1.
    auto sl = base.slice(0, 1, 2);
    EXPECT_EQ(sl.size(0), 1);
    EXPECT_EQ(sl.size(1), 3);
    EXPECT_EQ(sl.data_ptr<int32_t>()[0], 3);
    EXPECT_EQ(sl.data_ptr<int32_t>()[1], 4);
    EXPECT_EQ(sl.data_ptr<int32_t>()[2], 5);
}

TEST(TensorViews, SliceWithStep) {
    auto t = zt::arange(0.0, 10.0, 1.0, zt::dtype(zt::kInt));  // [0..9]
    // Every other element.
    auto sl = t.slice(0, 0, 10, 2);
    EXPECT_EQ(sl.numel(), 5);
    EXPECT_EQ(sl.stride(0), 2);
    auto c = sl.contiguous();
    EXPECT_EQ(c.data_ptr<int32_t>()[0], 0);
    EXPECT_EQ(c.data_ptr<int32_t>()[1], 2);
    EXPECT_EQ(c.data_ptr<int32_t>()[4], 8);
}

TEST(TensorViews, SliceNegativeStep) {
    // Negative step via index(): a full reversal keeps every element,
    // [4,3,2,1,0] (NumPy/PyTorch parity — the stop sentinel -1 is exclusive
    // of index -1, i.e. includes index 0).
    auto t = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kInt));  // [0,1,2,3,4]
    auto r = t.index({zt::Slice(zt::None, zt::None, -1)});    // reversed
    EXPECT_EQ(r.numel(), 5);
    EXPECT_EQ(r.stride(0), -1);
    auto c = r.contiguous();
    EXPECT_EQ(c.data_ptr<int32_t>()[0], 4);
    EXPECT_EQ(c.data_ptr<int32_t>()[1], 3);
    EXPECT_EQ(c.data_ptr<int32_t>()[2], 2);
    EXPECT_EQ(c.data_ptr<int32_t>()[3], 1);
    EXPECT_EQ(c.data_ptr<int32_t>()[4], 0);
}

// ===========================================================================
// expand / broadcast_to
// ===========================================================================
TEST(TensorViews, Expand) {
    auto t = zt::ones({1, 3}, zt::dtype(zt::kFloat));
    auto e = t.expand({4, 3});
    EXPECT_EQ(e.size(0), 4);
    EXPECT_EQ(e.size(1), 3);
    // The expanded dimension (0) has stride 0 (broadcast).
    EXPECT_EQ(e.stride(0), 0);
    EXPECT_EQ(e.stride(1), 1);
}

TEST(TensorViews, ExpandScalar) {
    auto t = zt::full({1}, zt::Scalar(5), zt::dtype(zt::kInt));
    auto e = t.expand({3, 3});
    EXPECT_EQ(e.numel(), 9);
    EXPECT_EQ(e.stride(0), 0);
    EXPECT_EQ(e.stride(1), 0);
}

// ===========================================================================
// View chain: multiple view ops share the same Blob
// ===========================================================================
TEST(TensorViews, ChainedViewOpsShareBlob) {
    auto base =
        zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    auto sl = base.slice(0, 0, 1);  // {1, 3, 4}
    auto sq = sl.squeeze(0);        // {3, 4}
    auto tr = sq.transpose();       // {4, 3}

    EXPECT_EQ(tr.numel(), 12);
    EXPECT_EQ(tr.data_ptr<int32_t>(), base.data_ptr<int32_t>());  // same Blob
    EXPECT_FALSE(tr.is_contiguous());

    // Mutate through the chain.
    base.data_ptr<int32_t>()[0] = 999;
    EXPECT_EQ(tr.data_ptr<int32_t>()[0], 999);  // visible through tr
}

// ===========================================================================
// Happy path: reshape with a single -1 wildcard (currently untested — view
// tests "at most one -1" but reshape never exercises inference).
// ===========================================================================
TEST(TensorViews, ReshapeWildcardMinusOne) {
    auto t = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kInt));  // 12 elems
    auto r = t.reshape({-1, 4});                               // infer 3
    ASSERT_EQ(r.dim(), 2);
    EXPECT_EQ(r.size(0), 3);
    EXPECT_EQ(r.size(1), 4);
    EXPECT_EQ(r.numel(), 12);
    // Contiguous source -> reshape is a view.
    EXPECT_EQ(r.data_ptr<int32_t>(), t.data_ptr<int32_t>());
}

// ===========================================================================
// Error-path suite (PyTorch test_transposes_errors, test_view* _invalid).
// Every shape op validates its arguments via ZT_CHECK; these lock the throws.
// ===========================================================================
TEST(TensorViews, ReshapeBadNumelThrows) {
    auto t = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt));  // 6 elems
    EXPECT_THROW(t.reshape({2, 4}), std::runtime_error);      // 8 != 6
    EXPECT_THROW(t.reshape({5}), std::runtime_error);         // 5 != 6
}

TEST(TensorViews, ReshapeMultipleWildcardsThrow) {
    auto t = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt));
    EXPECT_THROW(t.reshape({-1, -1, 2}), std::runtime_error);  // two -1s
}

TEST(TensorViews, ReshapeWildcardIndivisibleThrows) {
    // 6 elements cannot be split into rows of 4 with one inferred dim.
    auto t = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt));
    EXPECT_THROW(t.reshape({-1, 4}), std::runtime_error);  // 6 % 4 != 0
}

TEST(TensorViews, ViewOnNonContiguousThrows) {
    auto base = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kInt)).reshape({3, 4});
    auto nc = base.transpose();  // {4,3} non-contiguous
    EXPECT_FALSE(nc.is_contiguous());
    EXPECT_THROW(nc.view({12}), std::runtime_error);
}

TEST(TensorViews, PermuteWrongCountThrows) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    EXPECT_THROW(t.permute({0, 1}), std::runtime_error);        // 2 != 3 dims
    EXPECT_THROW(t.permute({0, 1, 2, 3}), std::runtime_error);  // 4 != 3 dims
}

TEST(TensorViews, PermuteRepeatedDimThrows) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    EXPECT_THROW(t.permute({0, 0, 1}), std::runtime_error);  // dim 0 twice
}

TEST(TensorViews, FlattenStartGtEndThrows) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    // start=2, end=1 (after wrap both are valid) -> start > end.
    EXPECT_THROW(t.flatten(2, 1), std::runtime_error);
}

TEST(TensorViews, ExpandIncompatibleThrows) {
    // Cannot expand a size-3 dim to size-5 (only size-1 dims broadcast).
    auto t = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    EXPECT_THROW(t.expand({2, 5}), std::runtime_error);
}

TEST(TensorViews, ExpandRankTooSmallThrows) {
    auto t = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    // target rank 1 < source rank 2.
    EXPECT_THROW(t.expand({6}), std::runtime_error);
}

TEST(TensorViews, SqueezeNonUnitDimThrows) {
    auto t = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    EXPECT_THROW(t.squeeze(0), std::runtime_error);  // size 2 != 1
    EXPECT_THROW(t.squeeze(1), std::runtime_error);  // size 3 != 1
}

TEST(TensorViews, SliceStepZeroThrows) {
    auto t = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt));
    EXPECT_THROW(t.slice(0, 0, 6, 0), std::runtime_error);
}

TEST(TensorViews, TransposeNoArgOnNon2DThrows) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    EXPECT_THROW(t.transpose(), std::runtime_error);  // no-arg requires 2D
}

TEST(TensorViews, UnsqueezeOutOfRangeThrows) {
    auto t = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt));  // 1D
    // unsqueeze valid range is [0, ndim] = [0, 1]; 2 is out of range.
    EXPECT_THROW(t.unsqueeze(2), std::runtime_error);
}

TEST(TensorViews, ExpandKeepDimMinusOne) {
    // -1 keeps the existing extent (torch.expand contract); a regression: the
    // -1 used to be kept literally in the result shape.
    auto t = zt::ones({1, 3}, zt::dtype(zt::kFloat));
    auto e1 = t.expand({-1, 3});
    ASSERT_EQ(e1.dim(), 2);
    EXPECT_EQ(e1.size(0), 1);
    EXPECT_EQ(e1.size(1), 3);
    auto e2 = t.expand({2, -1});
    ASSERT_EQ(e2.dim(), 2);
    EXPECT_EQ(e2.size(0), 2);
    EXPECT_EQ(e2.size(1), 3);
    EXPECT_EQ(e2.stride(0), 0);  // the expanded dim is stride-0
}
