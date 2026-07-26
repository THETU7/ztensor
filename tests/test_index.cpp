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
