// tests/test_index.cpp
//
// Unit tests for tensor indexing (phase 5):
//   Basic indexing — integer (drops axis), slice (keeps axis), mixed int+slice
//   View semantics — basic indexing is zero-copy
//   Advanced indexing — int64 tensor gather, boolean mask, broadcast
//   index_put_ — scatter via scalar and tensor values
//   operator[] convenience overloads

#include <cstdint>
#include <vector>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/TensorKey.h"

#include <gtest/gtest.h>

// ===========================================================================
// Fixture: a = [[0,1,2],[3,4,5]] (int)
// ===========================================================================
class IndexTest : public ::testing::Test {
protected:
    zt::Tensor a =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
};

// ── Basic indexing: integer (drops the axis) ─────────────────────────────
TEST_F(IndexTest, IntegerBasic) {
    auto r = a[1];  // row 1 -> [3,4,5]
    EXPECT_EQ(r.dim(), 1);
    EXPECT_EQ(r.size(0), 3);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[1], 4);
    EXPECT_EQ(p[2], 5);
}

TEST_F(IndexTest, NegativeInteger) {
    auto r = a[-1];
    EXPECT_EQ(r.dim(), 1);
    EXPECT_EQ(r.data_ptr<int32_t>()[0], 3);
    EXPECT_EQ(r.data_ptr<int32_t>()[2], 5);
}

TEST_F(IndexTest, TwoIntegers) {
    auto r = a.index({zt::Index(1), zt::Index(2)});  // a[1,2]
    EXPECT_EQ(r.dim(), 0);
    EXPECT_EQ(r.item<int32_t>(), 5);
}

TEST_F(IndexTest, ThreeIntegers) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    auto r = t.index({zt::Index(0), zt::Index(1), zt::Index(2)});
    EXPECT_EQ(r.dim(), 0);
    EXPECT_EQ(r.item<int32_t>(), 6);  // t[0,1,2] = 0*12 + 1*4 + 2 = 6
}

// ── Basic indexing: slice (keeps the axis, zero-copy view) ───────────────
TEST_F(IndexTest, SliceAllRows) {
    auto r = a.index({zt::Slice(0, 2)});
    EXPECT_EQ(r.dim(), 2);
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.size(1), 3);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[5], 5);
}

TEST_F(IndexTest, SliceColumn) {
    // a[:, 1:3] -> [[1,2],[4,5]] — strided view.
    auto r = a.index({zt::Slice(zt::None, zt::None), zt::Slice(1, 3)});
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.size(1), 2);
    EXPECT_FALSE(r.is_contiguous());
    auto c = r.contiguous();
    const auto* p = c.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 1);
    EXPECT_EQ(p[1], 2);
    EXPECT_EQ(p[2], 4);
    EXPECT_EQ(p[3], 5);
}

TEST_F(IndexTest, SliceWithStep) {
    auto v = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kInt));  // [0,1,2,3,4]
    auto r = v.index({zt::Slice(1, zt::None, 2)});            // [1,3]
    EXPECT_EQ(r.dim(), 1);
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.stride(0), 2);
    auto c = r.contiguous();
    EXPECT_EQ(c.data_ptr<int32_t>()[0], 1);
    EXPECT_EQ(c.data_ptr<int32_t>()[1], 3);
}

// ── Mixed int + slice ────────────────────────────────────────────────────
TEST_F(IndexTest, MixedIntSlice) {
    auto r = a.index({zt::Index(1), zt::Slice(0, 2)});  // a[1, 0:2] -> [3,4]
    EXPECT_EQ(r.dim(), 1);
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.data_ptr<int32_t>()[0], 3);
    EXPECT_EQ(r.data_ptr<int32_t>()[1], 4);
}

// ── Basic indexing is a zero-copy view ───────────────────────────────────
TEST_F(IndexTest, BasicIsAView) {
    auto v = a.index({zt::Slice(zt::None, zt::None), zt::Slice(0, 1)});
    const int64_t s0 = v.stride(0);
    v.data_ptr<int32_t>()[0 * s0] = 99;       // a[0,0]
    v.data_ptr<int32_t>()[1 * s0] = 99;       // a[1,0]
    EXPECT_EQ(a.data_ptr<int32_t>()[0], 99);  // a[0,0]
    EXPECT_EQ(a.data_ptr<int32_t>()[3], 99);  // a[1,0]
}

// ── Advanced indexing: int64 tensor (gather, materialized copy) ─────────
TEST_F(IndexTest, AdvancedInt64Tensor) {
    std::vector<int64_t> vals{1, 0, 1};
    auto idx = zt::from_blob(vals.data(), {3}, zt::dtype(zt::kLong));
    auto r = a.index({zt::TensorKey::Tensor(idx)});
    // rows [1,0,1] -> [[3,4,5],[0,1,2],[3,4,5]]
    EXPECT_EQ(r.dim(), 2);
    EXPECT_EQ(r.size(0), 3);
    EXPECT_EQ(r.size(1), 3);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[1], 4);
    EXPECT_EQ(p[5], 2);
    EXPECT_EQ(p[6], 3);
    // Advanced indexing returns a copy, not a view.
    EXPECT_NE(r.data_ptr<int32_t>(), a.data_ptr<int32_t>());
}

// ── Advanced indexing: mixed with a slice ────────────────────────────────
TEST_F(IndexTest, AdvancedMixedWithSlice) {
    std::vector<int64_t> vals{0, 1};
    auto idx = zt::from_blob(vals.data(), {2}, zt::dtype(zt::kLong));
    auto r = a.index({zt::TensorKey::Tensor(idx), zt::Slice(0, 2)});
    // Index dim 0 then slice dim 1 -> {2,2}: [[0,1],[3,4]]
    EXPECT_EQ(r.dim(), 2);
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.size(1), 2);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 1);
    EXPECT_EQ(p[2], 3);
    EXPECT_EQ(p[3], 4);
}

// ── Advanced indexing: two tensor keys broadcast ─────────────────────────
TEST_F(IndexTest, AdvancedBroadcastTwoTensors) {
    auto m = zt::arange(0.0, 9.0, 1.0, zt::dtype(zt::kInt)).reshape({3, 3});
    std::vector<int64_t> rows{0, 1};
    std::vector<int64_t> cols{0, 1, 2};
    auto ridx = zt::from_blob(rows.data(), {2, 1}, zt::dtype(zt::kLong));
    auto cidx = zt::from_blob(cols.data(), {1, 3}, zt::dtype(zt::kLong));
    auto r =
        m.index({zt::TensorKey::Tensor(ridx), zt::TensorKey::Tensor(cidx)});
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.size(1), 3);
    const auto* p = r.data_ptr<int32_t>();
    // [[m[0,0],m[0,1],m[0,2]],[m[1,0],m[1,1],m[1,2]]] = [[0,1,2],[3,4,5]]
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[2], 2);
    EXPECT_EQ(p[3], 3);
    EXPECT_EQ(p[5], 5);
}

// ── Boolean mask indexing ────────────────────────────────────────────────
TEST_F(IndexTest, BooleanMask1D) {
    auto v = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt));  // [0..5]
    auto mask = v > 2;                                        // [F,F,F,T,T,T]
    auto r = v.index({zt::TensorKey::Tensor(mask)});
    EXPECT_EQ(r.dim(), 1);
    EXPECT_EQ(r.numel(), 3);
    EXPECT_EQ(r.data_ptr<int32_t>()[0], 3);
    EXPECT_EQ(r.data_ptr<int32_t>()[1], 4);
    EXPECT_EQ(r.data_ptr<int32_t>()[2], 5);
}

TEST_F(IndexTest, BooleanMaskND) {
    auto mask = a >= 4;  // [[F,F,F],[F,T,T]]
    auto r = a.index({zt::TensorKey::Tensor(mask)});
    EXPECT_EQ(r.dim(), 1);
    EXPECT_EQ(r.numel(), 2);
    EXPECT_EQ(r.data_ptr<int32_t>()[0], 4);
    EXPECT_EQ(r.data_ptr<int32_t>()[1], 5);
}

// ── index_put_: scalar value ─────────────────────────────────────────────
TEST_F(IndexTest, PutScalarBasic) {
    auto b = zt::zeros({4}, zt::dtype(zt::kInt));
    b.index_put_({zt::Index(2)}, zt::Scalar(7));
    EXPECT_EQ(b.data_ptr<int32_t>()[2], 7);
    EXPECT_EQ(b.data_ptr<int32_t>()[0], 0);

    b.index_put_({zt::Slice(0, 2)}, zt::Scalar(9));
    const auto* p = b.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 9);
    EXPECT_EQ(p[1], 9);
    EXPECT_EQ(p[2], 7);
    EXPECT_EQ(p[3], 0);
}

TEST_F(IndexTest, PutTensorAdvanced) {
    auto b = zt::zeros({4}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{0, 2};
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong));
    auto vals = zt::full({2}, zt::Scalar(9), zt::dtype(zt::kInt));
    b.index_put_({zt::TensorKey::Tensor(idx)}, vals);
    const auto* p = b.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 9);
    EXPECT_EQ(p[2], 9);
    EXPECT_EQ(p[1], 0);
    EXPECT_EQ(p[3], 0);
}

TEST_F(IndexTest, PutBoolMask) {
    auto b = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt));  // [0..5]
    auto mask = b > 3;
    b.index_put_({zt::TensorKey::Tensor(mask)}, zt::Scalar(0));
    const auto* p = b.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 1);
    EXPECT_EQ(p[2], 2);
    EXPECT_EQ(p[3], 3);
    EXPECT_EQ(p[4], 0);
    EXPECT_EQ(p[5], 0);
}

// ── operator[] variants ──────────────────────────────────────────────────
TEST_F(IndexTest, OperatorBracketInt) {
    auto r = a[1];
    EXPECT_EQ(r.dim(), 1);
    EXPECT_EQ(r.data_ptr<int32_t>()[0], 3);
}

TEST_F(IndexTest, OperatorBracketSliceSpec) {
    auto r = a[zt::SliceSpec{0, 2, 1}];
    EXPECT_EQ(r.dim(), 2);
    EXPECT_EQ(r.size(0), 2);
}

TEST_F(IndexTest, OperatorBracketTensor) {
    std::vector<int64_t> vals{0};
    auto idx = zt::from_blob(vals.data(), {1}, zt::dtype(zt::kLong));
    auto r = a[idx];
    EXPECT_EQ(r.size(0), 1);
    EXPECT_EQ(r.data_ptr<int32_t>()[0], 0);
}

// ===========================================================================
// Edge cases (PyTorch test_index_put_accumulate_duplicate_indices,
// test_empty_ndim_index, test_boolean_indexing_onedim). ztensor's
// index_put_ is non-atomic last-writer-wins (AGENTS.md "Indexing" pitfall),
// NOT accumulate — the duplicate-index test asserts that contract.
// ===========================================================================

// ── Duplicate indices: non-atomic scatter (AGENTS.md "Indexing" pitfall) ─
// The documented contract is "non-atomic, last-writer-wins, NO accumulate":
// a duplicate index never SUMS its writes. For idx=[0,0,1] the duplicate row
// 0 receives one of the written values (10 or 20 — the per-implementation
// write order is not fixed), never the accumulated 30; row 1 deterministically
// gets 30. We assert the non-accumulation guarantee and the single-write cell.
TEST_F(IndexTest, DuplicateIndicesNonAccumulating) {
    std::vector<int64_t> sel{0, 0, 1};
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong));
    auto vals = zt::full({3, 3}, zt::Scalar(0), zt::dtype(zt::kInt));
    vals.data_ptr<int32_t>()[0 * 3 + 0] = 10;
    vals.data_ptr<int32_t>()[1 * 3 + 0] = 20;
    vals.data_ptr<int32_t>()[2 * 3 + 0] = 30;

    auto b = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    b.index_put_({zt::TensorKey::Tensor(idx)}, vals);
    const auto* p = b.data_ptr<int32_t>();

    // Row 0: duplicate index, NOT accumulated. Would be 30 under accumulate.
    const int32_t row0 = p[0 * 3 + 0];
    EXPECT_TRUE(row0 == 10 || row0 == 20)
        << "duplicate index must hold one written value (got " << row0 << ")";
    EXPECT_NE(row0, 30);  // non-accumulation is the load-bearing guarantee

    // Row 1: single write -> deterministic 30.
    EXPECT_EQ(p[1 * 3 + 0], 30);
    // Untouched cells remain zero.
    EXPECT_EQ(p[0 * 3 + 1], 0);
    EXPECT_EQ(p[1 * 3 + 2], 0);
}

TEST_F(IndexTest, IndexPutScalarToDuplicate) {
    // index_put_ with a Scalar value broadcast across the gather shape.
    // All three selected rows get the same value; duplicate row 0 written twice
    // (idempotent here since the value is constant).
    std::vector<int64_t> sel{0, 0, 1};
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong));
    auto b = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    b.index_put_({zt::TensorKey::Tensor(idx)}, zt::Scalar(7));
    const auto* p = b.data_ptr<int32_t>();
    EXPECT_EQ(p[0 * 3 + 0], 7);
    EXPECT_EQ(p[0 * 3 + 1], 7);
    EXPECT_EQ(p[1 * 3 + 0], 7);
    EXPECT_EQ(p[1 * 3 + 2], 7);
}

// ── Empty index array gather (PyTorch test_empty_ndim_index) ──────────────
TEST_F(IndexTest, EmptyIndexArrayGather) {
    // An empty int64 index selects zero rows -> result has a zero-sized dim.
    auto idx = zt::empty({0}, zt::dtype(zt::kLong));
    auto r = a.index({zt::TensorKey::Tensor(idx)});
    ASSERT_EQ(r.dim(), 2);
    EXPECT_EQ(r.size(0), 0);
    EXPECT_EQ(r.size(1), 3);
    EXPECT_EQ(r.numel(), 0);
}

TEST_F(IndexTest, EmptyIndexPut) {
    // Scatter into an empty selection touches nothing; base unchanged.
    auto idx = zt::empty({0}, zt::dtype(zt::kLong));
    auto vals = zt::empty({0, 3}, zt::dtype(zt::kInt));
    auto b = a.clone();
    b.index_put_({zt::TensorKey::Tensor(idx)}, vals);
    const auto* p = b.data_ptr<int32_t>();
    for (int i = 0; i < 6; ++i) EXPECT_EQ(p[i], i);  // unchanged
}

// ── Boolean mask on an all-False mask -> empty gather ─────────────────────
TEST_F(IndexTest, BoolMaskAllFalseGatherEmpty) {
    auto mask = zt::zeros({2, 3}, zt::dtype(zt::kBool));
    auto r = a.index({zt::TensorKey::Tensor(mask)});
    EXPECT_EQ(r.dim(), 1);
    EXPECT_EQ(r.numel(), 0);
}

TEST_F(IndexTest, BoolMaskOnEmptyResultPut) {
    // index_put_ with an all-False mask writes nothing.
    auto mask = zt::zeros({2, 3}, zt::dtype(zt::kBool));
    auto b = a.clone();
    b.index_put_({zt::TensorKey::Tensor(mask)}, zt::Scalar(99));
    const auto* p = b.data_ptr<int32_t>();
    for (int i = 0; i < 6; ++i) EXPECT_EQ(p[i], i);  // unchanged
}

// ── Value-shape mismatch: the broadcast RHS must match the gather shape ──
TEST_F(IndexTest, IndexPutValueShapeMismatchThrows) {
    // idx selects 2 rows of a {2,3} tensor -> gather shape {2,3} (6 elems).
    // A {2,2} value tensor (4 elems) cannot broadcast onto {2,3}.
    std::vector<int64_t> sel{0, 1};
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong));
    auto vals = zt::full({2, 2}, zt::Scalar(1), zt::dtype(zt::kInt));
    auto b = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    EXPECT_THROW(b.index_put_({zt::TensorKey::Tensor(idx)}, vals),
                 std::runtime_error);
}

// ===========================================================================
// §8.6.D — index enhancements: Ellipsis, NewAxis, index_add_, scatter_/
// scatter_add_, gather, index_fill_/index_copy_, masked_fill_/masked_select,
// nonzero/argwhere. CPU coverage (the CUDA build runs the same suite plus
// device-specific cases in test_cuda.cpp).
// ===========================================================================

// ── Ellipsis (...) expands to full slices covering unlisted dims ──────────
TEST_F(IndexTest, EllipsisTrailingColumn) {
    auto r = a.index({zt::Ellipsis, zt::Index(0)});  // a[..., 0] == a[:, 0]
    ASSERT_EQ(r.dim(), 1);
    EXPECT_EQ(r.size(0), 2);
    EXPECT_FALSE(r.is_contiguous());  // strided column view
    auto c = r.contiguous();
    const auto* p = c.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 3);
}

TEST_F(IndexTest, EllipsisLeadingOn3D) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    auto r =
        t.index({zt::Index(0), zt::Ellipsis, zt::Index(1)});  // t[0, ..., 1]
    ASSERT_EQ(r.dim(), 1);
    EXPECT_EQ(r.size(0), 3);  // t[0, :, 1] -> {3}
    auto c = r.contiguous();  // strided view -> materialize for flat read
    const auto* p = c.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 1);  // 0*12 + 0*4 + 1
    EXPECT_EQ(p[1], 5);  // 0*12 + 1*4 + 1
    EXPECT_EQ(p[2], 9);  // 0*12 + 2*4 + 1
}

TEST_F(IndexTest, EllipsisMiddleFillsOneAxis) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3, 4});
    // consumed=2 (two Index keys), ndim=3 -> ellipsis fills 1 axis.
    auto r = t.index({zt::Ellipsis, zt::Index(0), zt::Index(1)});  // t[:, 0, 1]
    ASSERT_EQ(r.dim(), 1);
    EXPECT_EQ(r.size(0), 2);
    auto c = r.contiguous();  // strided view -> materialize for flat read
    const auto* p = c.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 1);   // 0*12 + 1
    EXPECT_EQ(p[1], 13);  // 1*12 + 1
}

TEST_F(IndexTest, EllipsisRedundantIsFullSlice) {
    // An ellipsis with no unlisted dims expands to zero slices (no-op marker).
    auto r = a.index({zt::Slice(0, 2), zt::Ellipsis});
    ASSERT_EQ(r.dim(), 2);
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.size(1), 3);
}

TEST_F(IndexTest, TwoEllipsesThrow) {
    EXPECT_THROW(a.index({zt::Ellipsis, zt::Ellipsis}), std::runtime_error);
}

// ── NewAxis (None) inserts a size-1 dimension (unsqueeze) ─────────────────
TEST_F(IndexTest, NewAxisLeading) {
    auto r = a.index({zt::NewAxis});  // a[None] -> {1,2,3}
    ASSERT_EQ(r.dim(), 3);
    EXPECT_EQ(r.size(0), 1);
    EXPECT_EQ(r.size(1), 2);
    EXPECT_EQ(r.size(2), 3);
    EXPECT_EQ(r.data_ptr<int32_t>(), a.data_ptr<int32_t>());  // zero-copy
}

TEST_F(IndexTest, NewAxisMiddle) {
    auto r = a.index({zt::Slice(zt::None, zt::None, zt::None), zt::NewAxis});
    ASSERT_EQ(r.dim(), 3);  // a[:, None] -> {2,1,3}
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.size(1), 1);
    EXPECT_EQ(r.size(2), 3);
}

TEST_F(IndexTest, NewAxisAfterEllipsis) {
    auto r = a.index({zt::Ellipsis, zt::NewAxis});  // a[..., None] -> {2,3,1}
    ASSERT_EQ(r.dim(), 3);
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.size(1), 3);
    EXPECT_EQ(r.size(2), 1);
}

TEST_F(IndexTest, NewAxisMultiple) {
    auto r = a.index({zt::NewAxis, zt::NewAxis});  // {1,1,2,3}
    ASSERT_EQ(r.dim(), 4);
    EXPECT_EQ(r.size(0), 1);
    EXPECT_EQ(r.size(1), 1);
    EXPECT_EQ(r.size(2), 2);
    EXPECT_EQ(r.size(3), 3);
}

// ── index_add_: basic (slice) path and advanced (Tensor) accumulation ─────
TEST_F(IndexTest, IndexAddBasicSlice) {
    auto b = zt::full({4}, zt::Scalar(1), zt::dtype(zt::kInt));  // [1,1,1,1]
    std::vector<int32_t> v{10, 20};
    auto vals = zt::from_blob(v.data(), {2}, zt::dtype(zt::kInt));
    b.index_add_({zt::Slice(1, 3)}, vals);  // b[1:3] += [10,20]
    const auto* p = b.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 1);
    EXPECT_EQ(p[1], 11);
    EXPECT_EQ(p[2], 21);
    EXPECT_EQ(p[3], 1);
}

TEST_F(IndexTest, IndexAddAdvancedAccumulatesDuplicates) {
    // Duplicate target index 0 must SUM (atomic/serial accumulation), unlike
    // index_put_'s last-writer-wins.
    std::vector<int64_t> sel{0, 0, 1};
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong));
    std::vector<int32_t> v{10, 20, 30};
    auto vals = zt::from_blob(v.data(), {3}, zt::dtype(zt::kInt));
    auto b = zt::zeros({2}, zt::dtype(zt::kInt));
    b.index_add_({zt::TensorKey::Tensor(idx)}, vals);
    const auto* p = b.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 30);  // 10 + 20
    EXPECT_EQ(p[1], 30);
}

TEST_F(IndexTest, IndexAddRejectsBoolDtype) {
    auto b = zt::zeros({2}, zt::dtype(zt::kBool));
    std::vector<int64_t> sel{0, 1};
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong));
    auto vals = zt::zeros({2}, zt::dtype(zt::kBool));
    EXPECT_THROW(b.index_add_({zt::TensorKey::Tensor(idx)}, vals),
                 std::runtime_error);
}

// ── scatter_ / scatter_add_ / gather (dim + int64 index form) ─────────────
TEST(IndexEnh, ScatterOverwrite1D) {
    auto dst = zt::zeros({4}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{0, 2, 2};  // duplicate target 2
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong));
    std::vector<int32_t> v{7, 8, 9};
    auto src = zt::from_blob(v.data(), {3}, zt::dtype(zt::kInt));
    dst.scatter_(0, idx, src);
    const auto* p = dst.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 7);
    EXPECT_TRUE(p[2] == 8 ||
                p[2] == 9);  // duplicate -> one value, order unspecified
    EXPECT_NE(p[2], 17);     // never accumulated
    EXPECT_EQ(p[1], 0);
    EXPECT_EQ(p[3], 0);
}

TEST(IndexEnh, ScatterScalarOverload) {
    auto dst = zt::zeros({3}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{0, 2};
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong));
    dst.scatter_(0, idx, zt::Scalar(5));
    const auto* p = dst.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 5);
    EXPECT_EQ(p[1], 0);
    EXPECT_EQ(p[2], 5);
}

TEST(IndexEnh, ScatterAddAccumulates) {
    auto dst = zt::zeros({3}, zt::dtype(zt::kFloat));
    std::vector<int64_t> sel{0, 0, 1};
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong));
    std::vector<float> v{1.F, 2.F, 4.F};
    auto src = zt::from_blob(v.data(), {3}, zt::dtype(zt::kFloat));
    dst.scatter_add_(0, idx, src);
    const auto* p = dst.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 3.F);  // 1 + 2
    EXPECT_FLOAT_EQ(p[1], 4.F);
    EXPECT_FLOAT_EQ(p[2], 0.F);
}

TEST(IndexEnh, Scatter2DAlongDim1) {
    auto dst = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{
        2, 0, 1, 2};  // row0 -> cols 2,0 ; row1 -> cols 1,2
    auto idx = zt::from_blob(sel.data(), {2, 2}, zt::dtype(zt::kLong));
    std::vector<int32_t> v{10, 20, 30, 40};
    auto src = zt::from_blob(v.data(), {2, 2}, zt::dtype(zt::kInt));
    dst.scatter_(1, idx, src);
    const auto* p = dst.data_ptr<int32_t>();
    EXPECT_EQ(p[0 * 3 + 0], 20);  // dst[0,0]
    EXPECT_EQ(p[0 * 3 + 2], 10);  // dst[0,2]
    EXPECT_EQ(p[1 * 3 + 1], 30);  // dst[1,1]
    EXPECT_EQ(p[1 * 3 + 2], 40);  // dst[1,2]
    EXPECT_EQ(p[0 * 3 + 1], 0);   // untouched
    EXPECT_EQ(p[1 * 3 + 0], 0);
}

TEST(IndexEnh, Gather1D) {
    std::vector<int32_t> v{10, 20, 30, 40};
    auto src = zt::from_blob(v.data(), {4}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{3, 1, 0};
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong));
    auto r = src.gather(0, idx);
    ASSERT_EQ(r.dim(), 1);
    EXPECT_EQ(r.size(0), 3);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 40);
    EXPECT_EQ(p[1], 20);
    EXPECT_EQ(p[2], 10);
}

TEST(IndexEnh, Gather2DAlongDim1) {
    auto src = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    std::vector<int64_t> sel{2, 0, 1, 2};
    auto idx = zt::from_blob(sel.data(), {2, 2}, zt::dtype(zt::kLong));
    auto r = src.gather(1, idx);
    ASSERT_EQ(r.dim(), 2);
    ASSERT_EQ(r.size(0), 2);
    ASSERT_EQ(r.size(1), 2);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 2);  // src[0,2]
    EXPECT_EQ(p[1], 0);  // src[0,0]
    EXPECT_EQ(p[2], 4);  // src[1,1]
    EXPECT_EQ(p[3], 5);  // src[1,2]
}

TEST(IndexEnh, GatherScatterRoundtrip) {
    // gather then scatter back into a zero tensor reconstructs the source.
    auto src = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kInt)).reshape({3, 4});
    // Each row reverses its columns: {3,2,1,0} repeated across 3 rows.
    std::vector<int64_t> sel{3, 2, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0};
    auto idx = zt::from_blob(sel.data(), {3, 4}, zt::dtype(zt::kLong)).clone();
    auto gathered = src.gather(1, idx);
    auto dst = zt::zeros({3, 4}, zt::dtype(zt::kInt));
    dst.scatter_(1, idx, gathered);
    for (int i = 0; i < 12; ++i) {
        EXPECT_EQ(dst.data_ptr<int32_t>()[i], src.data_ptr<int32_t>()[i]);
    }
}

// Out-of-range indices are rejected (PyTorch parity): positive values must be
// < size(dim), negatives must be >= -size(dim). Without this check the kernels
// would read/write out-of-bounds memory (UB on CPU, corruption on CUDA).
// The check is debug-only (compiled out under NDEBUG), so these tests are too.
#ifndef NDEBUG
TEST(IndexEnh, ScatterRejectsOutOfBounds) {
    auto dst = zt::zeros({4}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{0, 4};  // 4 == size, off-by-one
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong));
    std::vector<int32_t> v{1, 2};
    auto src = zt::from_blob(v.data(), {2}, zt::dtype(zt::kInt));
    EXPECT_THROW(dst.scatter_(0, idx, src), std::runtime_error);
}

TEST(IndexEnh, GatherRejectsNegativeOutOfBounds) {
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{0, -5};  // -5 < -size(4)=-4
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong));
    EXPECT_THROW(src.gather(0, idx), std::runtime_error);
}
#endif  // NDEBUG

// In-range negatives still work (they wrap, handled in the kernel).
TEST(IndexEnh, ScatterAcceptsValidNegativeIndex) {
    auto dst = zt::zeros({4}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{-1, -4};  // last and first element
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong));
    std::vector<int32_t> v{7, 9};
    auto src = zt::from_blob(v.data(), {2}, zt::dtype(zt::kInt));
    dst.scatter_(0, idx, src);
    const auto* p = dst.data_ptr<int32_t>();
    EXPECT_EQ(p[3], 7);  // -1 -> index 3
    EXPECT_EQ(p[0], 9);  // -4 -> index 0
}

// A zero-size dimension accepts no indices at all (PyTorch parity): skipping
// the check here would let the kernels divide by / write past a zero-element
// buffer.
// The bounds check is debug-only (NDEBUG), so these throw-expecting tests are
// too; the empty-index no-op below runs in every build.
#ifndef NDEBUG
TEST(IndexEnh, ScatterRejectsEmptyDim) {
    auto dst = zt::zeros({0, 3}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{0, 0, 0};  // any value is invalid on size-0 dim
    auto idx = zt::from_blob(sel.data(), {1, 3}, zt::dtype(zt::kLong));
    std::vector<int32_t> v{1, 2, 3};
    auto src = zt::from_blob(v.data(), {1, 3}, zt::dtype(zt::kInt));
    EXPECT_THROW(dst.scatter_(0, idx, src), std::runtime_error);
}

TEST(IndexEnh, GatherRejectsEmptyDim) {
    auto src = zt::empty({0, 3}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{0, 0, 0};
    auto idx = zt::from_blob(sel.data(), {1, 3}, zt::dtype(zt::kLong));
    EXPECT_THROW(src.gather(0, idx), std::runtime_error);
}
#endif  // NDEBUG

// An EMPTY index on an empty dimension is a no-op, not an error.
TEST(IndexEnh, EmptyDimEmptyIndexNoOp) {
    auto dst = zt::zeros({0, 3}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{};
    auto idx = zt::from_blob(sel.data(), {0, 3}, zt::dtype(zt::kLong));
    std::vector<int32_t> v{};
    auto src = zt::from_blob(v.data(), {0, 3}, zt::dtype(zt::kInt));
    EXPECT_NO_THROW(dst.scatter_(0, idx, src));
    EXPECT_NO_THROW(dst.gather(0, idx));
}

// ── index_fill_ / index_copy_ (forwarded to index_put_) ───────────────────
TEST(IndexEnh, IndexFillScalarAdvanced) {
    auto b = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{0, 1};
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong));
    b.index_fill_({zt::TensorKey::Tensor(idx)}, zt::Scalar(9));
    const auto* p = b.data_ptr<int32_t>();
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(p[i], 9);
    }
}

TEST(IndexEnh, IndexFillTensorBasic) {
    auto b = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    auto val = zt::full({}, zt::Scalar(7), zt::dtype(zt::kInt));  // 0-d fill
    b.index_fill_({zt::Slice(0, 1)}, val);  // row 0 filled with 7
    const auto* p = b.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 7);
    EXPECT_EQ(p[1], 7);
    EXPECT_EQ(p[2], 7);
    EXPECT_EQ(p[3], 0);  // row 1 untouched
    EXPECT_EQ(p[4], 0);
    EXPECT_EQ(p[5], 0);
}

TEST(IndexEnh, IndexCopyAdvanced) {
    auto b = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    std::vector<int64_t> sel{1};
    auto idx = zt::from_blob(sel.data(), {1}, zt::dtype(zt::kLong));
    std::vector<int32_t> v{7, 8, 9};
    auto src = zt::from_blob(v.data(), {1, 3}, zt::dtype(zt::kInt));
    b.index_copy_({zt::TensorKey::Tensor(idx)}, src);
    const auto* p = b.data_ptr<int32_t>();
    EXPECT_EQ(p[3], 7);  // b[1] = [7,8,9]
    EXPECT_EQ(p[4], 8);
    EXPECT_EQ(p[5], 9);
    EXPECT_EQ(p[0], 0);  // b[0] untouched
}

// ── masked_fill_ / masked_select (bool mask) ──────────────────────────────
TEST(IndexEnh, MaskedFillScalar) {
    auto b = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    std::vector<uint8_t> m{1, 0, 1, 0, 1, 0};  // true where index is even
    auto mask = zt::from_blob(m.data(), {2, 3}, zt::dtype(zt::kBool));
    b.masked_fill_(mask, zt::Scalar(-1));
    const auto* p = b.data_ptr<int32_t>();
    EXPECT_EQ(p[0], -1);  // 0 even -> filled
    EXPECT_EQ(p[1], 1);
    EXPECT_EQ(p[2], -1);  // 2 even
    EXPECT_EQ(p[3], 3);
    EXPECT_EQ(p[4], -1);  // 4 even
    EXPECT_EQ(p[5], 5);
}

TEST(IndexEnh, MaskedSelect) {
    auto b = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    std::vector<uint8_t> m{1, 0, 1, 0, 1, 0};
    auto mask = zt::from_blob(m.data(), {2, 3}, zt::dtype(zt::kBool));
    auto r = b.masked_select(mask);
    ASSERT_EQ(r.dim(), 1);
    ASSERT_EQ(r.numel(), 3);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 2);
    EXPECT_EQ(p[2], 4);
}

TEST(IndexEnh, MaskedSelectBroadcastsMask) {
    // A 1-D mask broadcasts across the leading axis of a 2-D tensor.
    auto b = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    std::vector<uint8_t> m{0, 1, 0};  // select column 1 of every row
    auto mask = zt::from_blob(m.data(), {3}, zt::dtype(zt::kBool));
    auto r = b.masked_select(mask);
    ASSERT_EQ(r.numel(), 2);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 1);
    EXPECT_EQ(p[1], 4);
}

// ── nonzero / argwhere ────────────────────────────────────────────────────
TEST(IndexEnh, Nonzero1D) {
    std::vector<int32_t> v{0, 3, 0, 5, 0};
    auto t = zt::from_blob(v.data(), {5}, zt::dtype(zt::kInt));
    auto r = t.nonzero();
    ASSERT_EQ(r.dim(), 2);
    ASSERT_EQ(r.size(0), 2);  // two nonzero
    ASSERT_EQ(r.size(1), 1);
    const auto* p = r.data_ptr<int64_t>();
    EXPECT_EQ(p[0], 1);
    EXPECT_EQ(p[1], 3);
}

TEST(IndexEnh, Nonzero2D) {
    std::vector<int32_t> v{0, 1, 0, 2, 0, 3};  // [[0,1,0],[2,0,3]]
    auto t = zt::from_blob(v.data(), {2, 3}, zt::dtype(zt::kInt));
    auto r = t.nonzero();
    ASSERT_EQ(r.dim(), 2);
    ASSERT_EQ(r.size(0), 3);  // (0,1),(1,0),(1,2)
    ASSERT_EQ(r.size(1), 2);
    const auto* p = r.data_ptr<int64_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 1);
    EXPECT_EQ(p[2], 1);
    EXPECT_EQ(p[3], 0);
    EXPECT_EQ(p[4], 1);
    EXPECT_EQ(p[5], 2);
}

TEST(IndexEnh, NonzeroEmpty) {
    auto t = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    auto r = t.nonzero();
    ASSERT_EQ(r.dim(), 2);
    EXPECT_EQ(r.size(0), 0);  // {0, ndim}
    EXPECT_EQ(r.size(1), 2);
}

TEST(IndexEnh, NonzeroBoolInput) {
    std::vector<uint8_t> v{0, 1, 1, 0};
    auto t = zt::from_blob(v.data(), {4}, zt::dtype(zt::kBool));
    auto r = t.nonzero();
    ASSERT_EQ(r.size(0), 2);
    const auto* p = r.data_ptr<int64_t>();
    EXPECT_EQ(p[0], 1);
    EXPECT_EQ(p[1], 2);
}

TEST(IndexEnh, NonzeroArgwhereFreeFunctions) {
    std::vector<int32_t> v{0, 7, 0};
    auto t = zt::from_blob(v.data(), {3}, zt::dtype(zt::kInt));
    auto a = zt::nonzero(t);
    auto b = zt::argwhere(t);
    ASSERT_EQ(a.size(0), 1);
    ASSERT_EQ(b.size(0), 1);
    EXPECT_EQ(a.data_ptr<int64_t>()[0], 1);
    EXPECT_EQ(b.data_ptr<int64_t>()[0], 1);
}

// ===========================================================================
// Edge cases (PyTorch parity)
// ===========================================================================

// Boolean masks must prefix-match the dims they cover (PyTorch: "The shape of
// the mask [..] at index .. does not match the shape of the indexed tensor").
// A mismatched mask used to silently feed NonZero coords (valid offsets into
// the *mask* shape) to the gather kernel as offsets into the *tensor* shape,
// reading/writing out of bounds.
TEST(IndexEnh, BoolMaskShapeMismatchThrows) {
    auto t =
        zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3, 4});

    // Mask spans dims {0,1}; tensor dim 0 is 2, mask dim 0 is 3 -> mismatch.
    auto mask34 = zt::ones({3, 4}, zt::dtype(zt::kBool));
    EXPECT_THROW(t.index({zt::TensorKey::Tensor(mask34)}), std::runtime_error);

    // Mask after a leading index: t[0] leaves dims {3,4}, so a {4} mask at
    // position 1 must match dim 1 (size 3) -> mismatch.
    auto mask4 = zt::ones({4}, zt::dtype(zt::kBool));
    EXPECT_THROW(t.index({zt::Index(0), zt::TensorKey::Tensor(mask4)}),
                 std::runtime_error);

    // index_put_ and index_add_ reject the same way.
    EXPECT_THROW(
        t.index_put_({zt::TensorKey::Tensor(mask34)}, zt::Scalar(0.0F)),
        std::runtime_error);
    auto vals = zt::full({12, 4}, zt::Scalar(1.0F), zt::dtype(zt::kFloat));
    EXPECT_THROW(t.index_add_({zt::TensorKey::Tensor(mask34)}, vals),
                 std::runtime_error);
}

// Valid prefix masks: a {2,3} mask on a {2,3,4} tensor masks the leading
// dims -> {N,4}; a {3} mask after t[0] masks the next leading dim -> {3,4}.
TEST(IndexEnh, BoolMaskPrefixMatch) {
    auto t =
        zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3, 4});

    auto mask23 = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat))
                      .reshape({2, 3})
                      .ge(zt::Scalar(4.0F));  // [[F,F,F],[F,T,T]]
    auto r = t.index({zt::TensorKey::Tensor(mask23)});
    ASSERT_EQ(r.dim(), 2);
    ASSERT_EQ(r.size(0), 2);  // two True elements
    ASSERT_EQ(r.size(1), 4);
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[0], 16.0F);  // t[1,1,0]
    EXPECT_FLOAT_EQ(r.data_ptr<float>()[4], 20.0F);  // t[1,2,0]

    auto mask3 = zt::ones({3}, zt::dtype(zt::kBool));
    auto r2 = t.index({zt::Index(0), zt::TensorKey::Tensor(mask3)});
    ASSERT_EQ(r2.dim(), 2);
    ASSERT_EQ(r2.size(0), 3);
    ASSERT_EQ(r2.size(1), 4);
    EXPECT_FLOAT_EQ(r2.data_ptr<float>()[0], 0.0F);  // t[0,0,0]
    EXPECT_FLOAT_EQ(r2.data_ptr<float>()[4], 4.0F);  // t[0,1,0]
}

// Integer indices outside [-size, size) are rejected (PyTorch parity: an
// out-of-range index is an error; only negative in-range indices wrap).
TEST(IndexEnh, IntegerOutOfBoundsThrows) {
    auto t = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    EXPECT_THROW(t.index({zt::Index(2)}), std::runtime_error);   // 2 >= 2
    EXPECT_THROW(t.index({zt::Index(-3)}), std::runtime_error);  // -3 < -2
    EXPECT_THROW(t.index({zt::Index(0), zt::Index(3)}), std::runtime_error);
    EXPECT_THROW(t.index({zt::Index(1), zt::Index(-4)}), std::runtime_error);
}
