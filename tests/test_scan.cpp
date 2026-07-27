// tests/test_scan.cpp
//
// Unit tests for cumulative scan operations:
//   cumsum, cumprod, cummax, cummin

#include <cmath>
#include <cstdint>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ===========================================================================
// Fixture: 1-D tensor [0, 1, 2, 3, 4]
// ===========================================================================
class ScanTest : public ::testing::Test {
protected:
    zt::Tensor a = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kFloat));
};

TEST_F(ScanTest, CumSum1D) {
    auto s = a.cumsum(0);  // [0, 0+1, 0+1+2, ...] = [0, 1, 3, 6, 10]
    ASSERT_EQ(s.dim(), 1);
    ASSERT_EQ(s.size(0), 5);
    const auto* p = s.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0f);
    EXPECT_FLOAT_EQ(p[1], 1.0f);
    EXPECT_FLOAT_EQ(p[2], 3.0f);
    EXPECT_FLOAT_EQ(p[3], 6.0f);
    EXPECT_FLOAT_EQ(p[4], 10.0f);
}

TEST_F(ScanTest, CumProd1D) {
    auto p = a.cumprod(0);  // [0, 0*1, 0*1*2, ...] = [0, 0, 0, 0, 0]
    ASSERT_EQ(p.dim(), 1);
    EXPECT_FLOAT_EQ(p.data_ptr<float>()[0], 0.0f);
    EXPECT_FLOAT_EQ(p.data_ptr<float>()[1], 0.0f);
    EXPECT_FLOAT_EQ(p.data_ptr<float>()[4], 0.0f);

    auto b = zt::ones({4}, zt::dtype(zt::kFloat));
    auto pb = b.cumprod(0);  // [1, 1, 1, 1]
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(pb.data_ptr<float>()[i], 1.0f);
    }
}

TEST_F(ScanTest, CumSum2D) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    // [[0,1,2],[3,4,5]]
    auto s0 = m.cumsum(0);  // [[0,1,2],[3,5,7]]
    EXPECT_EQ(s0.size(0), 2);
    EXPECT_EQ(s0.size(1), 3);
    const auto* p0 = s0.data_ptr<float>();
    EXPECT_FLOAT_EQ(p0[0], 0.0f);
    EXPECT_FLOAT_EQ(p0[1], 1.0f);
    EXPECT_FLOAT_EQ(p0[2], 2.0f);
    EXPECT_FLOAT_EQ(p0[3], 3.0f);
    EXPECT_FLOAT_EQ(p0[4], 5.0f);
    EXPECT_FLOAT_EQ(p0[5], 7.0f);

    auto s1 = m.cumsum(1);  // [[0,1,3],[3,7,12]]
    const auto* p1 = s1.data_ptr<float>();
    EXPECT_FLOAT_EQ(p1[0], 0.0f);
    EXPECT_FLOAT_EQ(p1[1], 1.0f);
    EXPECT_FLOAT_EQ(p1[2], 3.0f);
    EXPECT_FLOAT_EQ(p1[3], 3.0f);
    EXPECT_FLOAT_EQ(p1[4], 7.0f);
    EXPECT_FLOAT_EQ(p1[5], 12.0f);
}

TEST_F(ScanTest, CumSumNegativeDim) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto s = m.cumsum(-1);  // same as dim=1
    const auto* p = s.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[2], 3.0f);   // 0+1+2
    EXPECT_FLOAT_EQ(p[5], 12.0f);  // 3+4+5
}

TEST_F(ScanTest, CumMax1D) {
    auto t = zt::full({5}, zt::Scalar(0.0f), zt::dtype(zt::kFloat));
    t.data_ptr<float>()[0] = 3.0f;
    t.data_ptr<float>()[1] = 1.0f;
    t.data_ptr<float>()[2] = 4.0f;
    t.data_ptr<float>()[3] = 1.0f;
    t.data_ptr<float>()[4] = 5.0f;
    auto [vals, idx] = t.cummax(0);
    // [3, max(3,1)=3, max(3,4)=4, max(4,1)=4, max(4,5)=5]
    const auto* v = vals.data_ptr<float>();
    EXPECT_FLOAT_EQ(v[0], 3.0f);
    EXPECT_FLOAT_EQ(v[1], 3.0f);
    EXPECT_FLOAT_EQ(v[2], 4.0f);
    EXPECT_FLOAT_EQ(v[3], 4.0f);
    EXPECT_FLOAT_EQ(v[4], 5.0f);
    // Indices
    const auto* id = idx.data_ptr<int64_t>();
    EXPECT_EQ(id[0], 0);
    EXPECT_EQ(id[1], 0);
    EXPECT_EQ(id[2], 2);
    EXPECT_EQ(id[3], 2);
    EXPECT_EQ(id[4], 4);
}

TEST_F(ScanTest, CumMin1D) {
    auto t = zt::full({5}, zt::Scalar(0.0f), zt::dtype(zt::kFloat));
    t.data_ptr<float>()[0] = 3.0f;
    t.data_ptr<float>()[1] = 5.0f;
    t.data_ptr<float>()[2] = 2.0f;
    t.data_ptr<float>()[3] = 4.0f;
    t.data_ptr<float>()[4] = 1.0f;
    auto [vals, idx] = t.cummin(0);
    // [3, min(3,5)=3, min(3,2)=2, min(2,4)=2, min(2,1)=1]
    const auto* v = vals.data_ptr<float>();
    EXPECT_FLOAT_EQ(v[0], 3.0f);
    EXPECT_FLOAT_EQ(v[1], 3.0f);
    EXPECT_FLOAT_EQ(v[2], 2.0f);
    EXPECT_FLOAT_EQ(v[3], 2.0f);
    EXPECT_FLOAT_EQ(v[4], 1.0f);
    const auto* id = idx.data_ptr<int64_t>();
    EXPECT_EQ(id[0], 0);
    EXPECT_EQ(id[1], 0);
    EXPECT_EQ(id[2], 2);
    EXPECT_EQ(id[3], 2);
    EXPECT_EQ(id[4], 4);
}

TEST_F(ScanTest, CumMax2D) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    // [[0,1,2],[3,4,5]], cummax(dim=0) → [[0,1,2],[3,4,5]]
    auto [vals, idx] = m.cummax(0);
    const auto* v = vals.data_ptr<float>();
    EXPECT_FLOAT_EQ(v[0], 0.0f);
    EXPECT_FLOAT_EQ(v[1], 1.0f);
    EXPECT_FLOAT_EQ(v[2], 2.0f);
    EXPECT_FLOAT_EQ(v[3], 3.0f);
    EXPECT_FLOAT_EQ(v[4], 4.0f);
    EXPECT_FLOAT_EQ(v[5], 5.0f);
}

// ── Non-contiguous input (regression) ──────────────────────────────────────
// Scan used to walk `dst` (allocated contiguous by empty_like) with
// `src.stride(...)`, so a transposed/sliced view corrupted the result.
TEST_F(ScanTest, CumSumNonContiguousTranspose) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    // m = [[0,1,2],[3,4,5]]; m^T = [[0,3],[1,4],[2,5]] (3x2, non-contiguous).
    auto t = m.transpose(0, 1);
    ASSERT_FALSE(t.is_contiguous());
    auto s = t.cumsum(0);  // column-wise cumsum of m^T
    // col0 [0,1,2]→[0,1,3]; col1 [3,4,5]→[3,7,12]; row-major 3x2 result.
    ASSERT_EQ(s.size(0), 3);
    ASSERT_EQ(s.size(1), 2);
    const auto* p = s.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0f);   // [0,0]
    EXPECT_FLOAT_EQ(p[1], 3.0f);   // [0,1]
    EXPECT_FLOAT_EQ(p[2], 1.0f);   // [1,0]
    EXPECT_FLOAT_EQ(p[3], 7.0f);   // [1,1]
    EXPECT_FLOAT_EQ(p[4], 3.0f);   // [2,0]
    EXPECT_FLOAT_EQ(p[5], 12.0f);  // [2,1]
}

TEST_F(ScanTest, CumSumNonContiguousDim1) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto t = m.transpose(0, 1);  // 3x2 non-contiguous
    // Row-wise cumsum of m^T: row0 [0,3]→[0,3]; row1 [1,4]→[1,5]; row2
    // [2,5]→[2,7].
    auto s = t.cumsum(1);
    const auto* p = s.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0f);
    EXPECT_FLOAT_EQ(p[1], 3.0f);
    EXPECT_FLOAT_EQ(p[2], 1.0f);
    EXPECT_FLOAT_EQ(p[3], 5.0f);
    EXPECT_FLOAT_EQ(p[4], 2.0f);
    EXPECT_FLOAT_EQ(p[5], 7.0f);
}

TEST_F(ScanTest, CumMaxNonContiguous) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto t = m.transpose(0, 1);  // [[0,3],[1,4],[2,5]]
    auto [vals, idx] = t.cummax(0);
    // col0 [0,1,2] → cummax [0,1,2], idx [0,1,2];
    // col1 [3,4,5] → cummax [3,4,5], idx [0,1,2].
    const auto* v = vals.data_ptr<float>();
    EXPECT_FLOAT_EQ(v[0], 0.0f);
    EXPECT_FLOAT_EQ(v[2], 1.0f);
    EXPECT_FLOAT_EQ(v[4], 2.0f);
    EXPECT_FLOAT_EQ(v[1], 3.0f);
    EXPECT_FLOAT_EQ(v[3], 4.0f);
    EXPECT_FLOAT_EQ(v[5], 5.0f);
    const auto* id = idx.data_ptr<int64_t>();
    EXPECT_EQ(id[0], 0);
    EXPECT_EQ(id[2], 1);
    EXPECT_EQ(id[4], 2);
}

// ±0.0 must compare equal under cummax/cummin (typed comparison, not memcmp).
// memcmp would see distinct bytes for +0.0 / -0.0 and could pick the wrong
// index. Here both elements are numerically 0, so cummax picks the first.
TEST_F(ScanTest, CumMaxSignedZero) {
    auto t = zt::full({2}, zt::Scalar(0.0f), zt::dtype(zt::kFloat));
    // Force -0.0 in slot 1 (bit pattern 0x80000000, distinct from +0.0).
    t.data_ptr<float>()[1] = -0.0f;
    auto [vals, idx] = t.cummax(0);
    // cummax([+0, -0]) → [+0, +0]; tie → keep index 0.
    EXPECT_FLOAT_EQ(vals.data_ptr<float>()[1], 0.0f);
    EXPECT_EQ(idx.data_ptr<int64_t>()[1], 0);
}
