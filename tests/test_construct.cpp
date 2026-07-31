// tests/test_construct.cpp
//
// Unit tests for tensor construction & concatenation (DESIGN §8.6.C):
//   cat / stack / hstack / vstack / dstack
//   split / chunk (zero-copy views, blob sharing)
//   repeat / tile (real materialization vs expand)
//   linspace / logspace
//
// CPU coverage; the CUDA backend has its own CudaConstruct.* cases in
// test_cuda.cpp. Expected values are derived inline (no NumPy dependency).

#include <cmath>
#include <cstdint>
#include <vector>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

namespace {

// Flatten a (small) tensor to a host vector of T for elementwise comparison.
template<typename T>
std::vector<T> to_vec(const zt::Tensor& t) {
    const auto* p = t.data_ptr<T>();
    return std::vector<T>(p, p + t.numel());
}

}  // namespace

// ===========================================================================
// cat
// ===========================================================================
TEST(Cat, AlongDim0) {
    auto a = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto b = zt::arange(4.0, 8.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto c = zt::cat({a, b}, 0);
    ASSERT_EQ(c.dim(), 2);
    EXPECT_EQ(c.size(0), 4);
    EXPECT_EQ(c.size(1), 2);
    const auto v = to_vec<float>(c);
    const std::vector<float> expected{0, 1, 2, 3, 4, 5, 6, 7};
    EXPECT_EQ(v, expected);
}

TEST(Cat, AlongDim1) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto b = zt::arange(6.0, 10.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto c = zt::cat({a, b}, 1);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 5);
    const auto v = to_vec<float>(c);
    const std::vector<float> expected{0, 1, 2, 6, 7, 3, 4, 5, 8, 9};
    EXPECT_EQ(v, expected);
}

TEST(Cat, NegativeDim) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto b = zt::arange(6.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto c = zt::cat({a, b}, -1);  // last dim
    EXPECT_EQ(c.size(1), 6);
    EXPECT_EQ(to_vec<float>(c),
              (std::vector<float>{0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11}));
}

TEST(Cat, ThreeDimensional) {
    auto a =
        zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2, 3});
    auto b =
        zt::arange(12.0, 18.0, 1.0, zt::dtype(zt::kFloat)).reshape({1, 2, 3});
    auto c = zt::cat({a, b}, 0);
    EXPECT_EQ(c.size(0), 3);
    EXPECT_EQ(c.size(1), 2);
    EXPECT_EQ(c.size(2), 3);
    EXPECT_EQ(to_vec<float>(c).back(), 17.F);
}

TEST(Cat, NonContiguousInput) {
    // transpose makes the inputs non-contiguous; cat must still produce the
    // correct dense result via copy_.
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto t = a.transpose();  // shape {3,2}, non-contiguous
    auto out = zt::cat({t, t}, 1);
    EXPECT_EQ(out.size(0), 3);
    EXPECT_EQ(out.size(1), 4);
    // t rows: [0,3],[1,4],[2,5]; concatenated with itself.
    const auto v = to_vec<float>(out);
    const std::vector<float> expected{0, 3, 0, 3, 1, 4, 1, 4, 2, 5, 2, 5};
    EXPECT_EQ(v, expected);
}

TEST(Cat, SingleElement) {
    auto a = zt::ones({2, 2}, zt::dtype(zt::kFloat));
    auto c = zt::cat({a});
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 2);
    EXPECT_EQ(to_vec<float>(c), (std::vector<float>{1, 1, 1, 1}));
}

TEST(Cat, DefaultDimIsZero) {
    auto a = zt::full({1}, 1.0, zt::dtype(zt::kFloat));
    auto b = zt::full({1}, 2.0, zt::dtype(zt::kFloat));
    auto c = zt::cat({a, b});
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(to_vec<float>(c), (std::vector<float>{1, 2}));
}

TEST(Cat, Errors) {
    // Empty list.
    EXPECT_THROW(zt::cat({}), std::runtime_error);
    // Dtype mismatch.
    auto a = zt::ones({2}, zt::dtype(zt::kFloat));
    auto b = zt::ones({2}, zt::dtype(zt::kDouble));
    EXPECT_THROW(zt::cat({a, b}), std::runtime_error);
    // Shape mismatch on a non-cat axis.
    auto c = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    auto d = zt::ones({2, 4}, zt::dtype(zt::kFloat));
    EXPECT_THROW(zt::cat({c, d}, 0), std::runtime_error);
    // Rank mismatch.
    auto e = zt::ones({2}, zt::dtype(zt::kFloat));
    EXPECT_THROW(zt::cat({c, e}), std::runtime_error);
}

TEST(Cat, PreservesDtypeAndDevice) {
    auto a = zt::ones({2}, zt::dtype(zt::kInt));
    auto b = zt::ones({3}, zt::dtype(zt::kInt));
    auto c = zt::cat({a, b});
    EXPECT_EQ(c.scalar_type(), zt::kInt);
    EXPECT_TRUE(c.is_cpu());
}

// ===========================================================================
// stack
// ===========================================================================
TEST(Stack, AlongNewDim) {
    auto a = zt::arange(0.0, 3.0, 1.0, zt::dtype(zt::kFloat));
    auto b = zt::arange(3.0, 6.0, 1.0, zt::dtype(zt::kFloat));
    auto c = zt::stack({a, b}, 0);
    ASSERT_EQ(c.dim(), 2);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 3);
    EXPECT_EQ(to_vec<float>(c), (std::vector<float>{0, 1, 2, 3, 4, 5}));
}

TEST(Stack, AlongDim1) {
    auto a = zt::arange(0.0, 3.0, 1.0, zt::dtype(zt::kFloat));
    auto b = zt::arange(3.0, 6.0, 1.0, zt::dtype(zt::kFloat));
    auto c = zt::stack({a, b}, 1);
    EXPECT_EQ(c.size(0), 3);
    EXPECT_EQ(c.size(1), 2);
    EXPECT_EQ(to_vec<float>(c), (std::vector<float>{0, 3, 1, 4, 2, 5}));
}

TEST(Stack, ThreeD) {
    auto a = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto b = zt::arange(4.0, 8.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto c = zt::stack({a, b}, 2);
    EXPECT_EQ(c.dim(), 3);
    EXPECT_EQ(c.size(2), 2);
}

TEST(Stack, ShapeMismatchThrows) {
    auto a = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    auto b = zt::ones({2, 4}, zt::dtype(zt::kFloat));
    EXPECT_THROW(zt::stack({a, b}, 0), std::runtime_error);
}

// ===========================================================================
// hstack / vstack / dstack
// ===========================================================================
TEST(HStack, TwoRows) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto b = zt::full({2, 1}, 9.0, zt::dtype(zt::kFloat));
    auto c = zt::hstack({a, b});
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 4);
    EXPECT_EQ(to_vec<float>(c), (std::vector<float>{0, 1, 2, 9, 3, 4, 5, 9}));
}

TEST(HStack, OneDimIsCatDim0) {
    auto a = zt::arange(0.0, 3.0, 1.0, zt::dtype(zt::kFloat));
    auto b = zt::arange(3.0, 6.0, 1.0, zt::dtype(zt::kFloat));
    auto c = zt::hstack({a, b});
    EXPECT_EQ(c.dim(), 1);
    EXPECT_EQ(c.size(0), 6);
}

TEST(VStack, Two2D) {
    auto a = zt::arange(0.0, 3.0, 1.0, zt::dtype(zt::kFloat));
    auto b = zt::arange(3.0, 6.0, 1.0, zt::dtype(zt::kFloat));
    auto c = zt::vstack({a, b});  // 1-D -> reshape to (1,3) -> cat dim 0
    EXPECT_EQ(c.dim(), 2);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 3);
    EXPECT_EQ(to_vec<float>(c), (std::vector<float>{0, 1, 2, 3, 4, 5}));
}

TEST(VStack, Nested2D) {
    auto a = zt::ones({2, 2}, zt::dtype(zt::kFloat));
    auto b = zt::full({1, 2}, 2.0, zt::dtype(zt::kFloat));
    auto c = zt::vstack({a, b});
    EXPECT_EQ(c.size(0), 3);
    EXPECT_EQ(c.size(1), 2);
}

TEST(DStack, Two1D) {
    // NumPy semantics: 1-D inputs become at-least-3-D (1, N, 1) and are
    // CONCATENATED along dim 2 -> (1, N, 2). (Previously this used stack,
    // which inserted a brand-new axis and produced the wrong (N, 1, 2).)
    auto a = zt::arange(0.0, 3.0, 1.0, zt::dtype(zt::kFloat));
    auto b = zt::arange(3.0, 6.0, 1.0, zt::dtype(zt::kFloat));
    auto c = zt::dstack({a, b});
    EXPECT_EQ(c.dim(), 3);
    EXPECT_EQ(c.size(0), 1);
    EXPECT_EQ(c.size(1), 3);
    EXPECT_EQ(c.size(2), 2);
    // c[0, j, :] = {a[j], b[j]}
    const auto* p = c.data_ptr<float>();
    EXPECT_EQ(to_vec<float>(c), (std::vector<float>{0, 3, 1, 4, 2, 5}));
    (void)p;
}

TEST(DStack, Two2D) {
    // 2-D inputs become (M, N, 1); concatenating two along dim 2 -> (M, N, 2).
    auto a = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto b = zt::arange(4.0, 8.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto c = zt::dstack({a, b});
    EXPECT_EQ(c.dim(), 3);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 2);
    EXPECT_EQ(c.size(2), 2);
    // c[i, j, 0] = a[i, j], c[i, j, 1] = b[i, j] (row-major flat order).
    EXPECT_EQ(to_vec<float>(c), (std::vector<float>{0, 4, 1, 5, 2, 6, 3, 7}));
}

// ===========================================================================
// split
// ===========================================================================
TEST(Split, EqualPieces) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat));
    auto parts = zt::split(a, 2, 0);
    ASSERT_EQ(parts.size(), 3u);
    EXPECT_EQ(to_vec<float>(parts[0]), (std::vector<float>{0, 1}));
    EXPECT_EQ(to_vec<float>(parts[1]), (std::vector<float>{2, 3}));
    EXPECT_EQ(to_vec<float>(parts[2]), (std::vector<float>{4, 5}));
}

TEST(Split, LastPieceSmaller) {
    auto a = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kFloat));
    auto parts = zt::split(a, 2, 0);
    ASSERT_EQ(parts.size(), 3u);
    EXPECT_EQ(parts[2].size(0), 1);
    EXPECT_EQ(to_vec<float>(parts[2]), (std::vector<float>{4}));
}

TEST(Split, SectionsList) {
    auto a = zt::arange(0.0, 10.0, 1.0, zt::dtype(zt::kFloat));
    auto parts = zt::split(a, std::vector<int64_t>{2, 5, 3});
    ASSERT_EQ(parts.size(), 3u);
    EXPECT_EQ(parts[0].size(0), 2);
    EXPECT_EQ(parts[1].size(0), 5);
    EXPECT_EQ(parts[2].size(0), 3);
}

TEST(Split, NegativeDim) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto parts = zt::split(m, 1, -1);
    ASSERT_EQ(parts.size(), 3u);
    EXPECT_EQ(parts[0].size(1), 1);
}

TEST(Split, BlobIsShared) {
    auto a = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat));
    auto parts = zt::split(a, 2, 0);
    // All pieces share the source blob (zero-copy, like slice()).
    EXPECT_EQ(parts[0].GetBlob(), a.GetBlob());
    EXPECT_EQ(parts[1].GetBlob(), a.GetBlob());
    // Mutating through a piece aliases the source.
    parts[0].fill_(zt::Scalar(99.0));
    EXPECT_FLOAT_EQ(a.data_ptr<float>()[0], 99.0f);
    EXPECT_FLOAT_EQ(a.data_ptr<float>()[1], 99.0f);
    // Untouched slice is preserved.
    EXPECT_FLOAT_EQ(a.data_ptr<float>()[2], 2.0f);
}

TEST(Split, Errors) {
    auto a = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat));
    EXPECT_THROW(zt::split(a, std::vector<int64_t>{2, 3}),  // sum > len
                 std::runtime_error);
    EXPECT_THROW(zt::split(a, -1), std::runtime_error);
}

// ===========================================================================
// chunk
// ===========================================================================
TEST(Chunk, Even) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat));
    auto parts = zt::chunk(a, 3, 0);
    ASSERT_EQ(parts.size(), 3u);
    for (const auto& p : parts) EXPECT_EQ(p.size(0), 2);
}

TEST(Chunk, UnevenSmallerTrailing) {
    // len=7, chunks=3 -> ceil(7/3)=3 -> sizes [3,3,1].
    auto a = zt::arange(0.0, 7.0, 1.0, zt::dtype(zt::kFloat));
    auto parts = zt::chunk(a, 3, 0);
    ASSERT_EQ(parts.size(), 3u);
    EXPECT_EQ(parts[0].size(0), 3);
    EXPECT_EQ(parts[1].size(0), 3);
    EXPECT_EQ(parts[2].size(0), 1);
}

TEST(Chunk, MoreChunksThanElements) {
    auto a = zt::arange(0.0, 2.0, 1.0, zt::dtype(zt::kFloat));
    auto parts = zt::chunk(a, 5, 0);
    // ceil(2/5)=1 -> [1,1], then the loop stops at len -> 2 pieces.
    ASSERT_EQ(parts.size(), 2u);
    EXPECT_EQ(parts[0].size(0), 1);
    EXPECT_EQ(parts[1].size(0), 1);
}

TEST(Chunk, BlobShared) {
    auto a = zt::ones({3, 4}, zt::dtype(zt::kFloat));
    auto parts = zt::chunk(a, 2, 0);
    ASSERT_EQ(parts.size(), 2u);
    EXPECT_EQ(parts[0].GetBlob(), a.GetBlob());
}

TEST(Chunk, Errors) {
    auto a = zt::ones({4}, zt::dtype(zt::kFloat));
    EXPECT_THROW(zt::chunk(a, 0), std::runtime_error);
}

// ===========================================================================
// repeat
// ===========================================================================
TEST(Repeat, OneDim) {
    auto a = zt::full({2}, 5.0, zt::dtype(zt::kFloat));
    auto r = a.repeat({3});
    EXPECT_EQ(r.dim(), 1);
    EXPECT_EQ(r.size(0), 6);
    EXPECT_EQ(to_vec<float>(r), (std::vector<float>{5, 5, 5, 5, 5, 5}));
}

TEST(Repeat, TwoDimPerAxis) {
    // [[1,2],[3,4]] repeated [2,3] -> shape {4,3}, each tile copied verbatim.
    auto a = zt::arange(1.0, 5.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto r = a.repeat({2, 3});
    EXPECT_EQ(r.size(0), 4);
    EXPECT_EQ(r.size(1), 6);
    // Row 0 of the source [1,2] is tiled 3 times across the inner axis.
    const auto v = to_vec<float>(r);
    const std::vector<float> expected{1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4,
                                      1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4};
    EXPECT_EQ(v, expected);
}

TEST(Repeat, OneCountAlongFullAxis) {
    // repeat({1,2}) on {2,2} -> doubles only dim 1.
    auto a = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto r = a.repeat({1, 2});
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.size(1), 4);
    EXPECT_EQ(to_vec<float>(r), (std::vector<float>{0, 1, 0, 1, 2, 3, 2, 3}));
}

TEST(Repeat, MaterializesNewBlob) {
    auto a = zt::arange(0.0, 3.0, 1.0, zt::dtype(zt::kFloat));
    auto r = a.repeat({2});
    // Unlike expand (which would share the blob), repeat always copies.
    EXPECT_NE(r.GetBlob(), a.GetBlob());
    // Mutating the copy must not touch the source.
    r.fill_(zt::Scalar(-1.0));
    EXPECT_FLOAT_EQ(a.data_ptr<float>()[0], 0.0f);
}

TEST(Repeat, VsExpand) {
    // On a size-1 dim, expand is zero-copy; repeat is not.
    auto a = zt::full({1, 3}, 7.0, zt::dtype(zt::kFloat));
    auto ex = a.expand({4, 3});
    auto rp = a.repeat({4, 1});
    EXPECT_EQ(ex.GetBlob(), a.GetBlob());  // shared
    EXPECT_NE(rp.GetBlob(), a.GetBlob());  // copied
    EXPECT_EQ(rp.size(0), 4);
    EXPECT_EQ(rp.size(1), 3);
}

// ===========================================================================
// tile
// ===========================================================================
TEST(Tile, AddsLeadingAxis) {
    // reps longer than ndim prepends new axes.
    auto a = zt::arange(0.0, 3.0, 1.0, zt::dtype(zt::kFloat));  // {3}
    auto t = a.tile({2, 1});                                    // -> {2,3}
    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(1), 3);
    EXPECT_EQ(to_vec<float>(t), (std::vector<float>{0, 1, 2, 0, 1, 2}));
}

TEST(Tile, ShorterThanNdim) {
    auto a = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2});
    auto t = a.tile({2});  // missing leading entry treated as 1
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(1), 4);
    EXPECT_EQ(to_vec<float>(t), (std::vector<float>{0, 1, 0, 1, 2, 3, 2, 3}));
}

// ===========================================================================
// linspace / logspace
// ===========================================================================
TEST(Linspace, EndpointDefault) {
    auto v = zt::linspace(0.0, 1.0, 5, zt::dtype(zt::kFloat));
    EXPECT_EQ(v.size(0), 5);
    const auto p = to_vec<float>(v);
    EXPECT_FLOAT_EQ(p[0], 0.0f);
    EXPECT_FLOAT_EQ(p[1], 0.25f);
    EXPECT_FLOAT_EQ(p[2], 0.5f);
    EXPECT_FLOAT_EQ(p[3], 0.75f);
    EXPECT_FLOAT_EQ(p[4], 1.0f);
}

TEST(Linspace, EndpointFalse) {
    auto v =
        zt::linspace(0.0, 1.0, 5, /*endpoint=*/false, zt::dtype(zt::kFloat));
    EXPECT_EQ(v.size(0), 5);
    const auto p = to_vec<float>(v);
    EXPECT_FLOAT_EQ(p[0], 0.0f);
    EXPECT_FLOAT_EQ(p[1], 0.2f);
    EXPECT_FLOAT_EQ(p[2], 0.4f);
    EXPECT_FLOAT_EQ(p[4], 0.8f);
    // Last entry must not be `end`.
    EXPECT_NE(p[4], 1.0f);
}

TEST(Linspace, SingleStep) {
    // steps=1 returns [start] regardless of endpoint.
    auto v = zt::linspace(3.0, 9.0, 1, zt::dtype(zt::kFloat));
    ASSERT_EQ(v.size(0), 1);
    EXPECT_FLOAT_EQ(v.data_ptr<float>()[0], 3.0f);
}

TEST(Linspace, IntDtype) {
    auto v = zt::linspace(0.0, 10.0, 3, zt::dtype(zt::kLong));
    ASSERT_EQ(v.scalar_type(), zt::kLong);
    const auto* p = v.data_ptr<std::int64_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 5);
    EXPECT_EQ(p[2], 10);
}

TEST(Logspace, Base10) {
    auto v = zt::logspace(0.0, 3.0, 4, /*base=*/10.0, zt::dtype(zt::kFloat));
    ASSERT_EQ(v.size(0), 4);
    const auto* p = v.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 1.0f);     // 10**0
    EXPECT_FLOAT_EQ(p[1], 10.0f);    // 10**1
    EXPECT_FLOAT_EQ(p[2], 100.0f);   // 10**2
    EXPECT_FLOAT_EQ(p[3], 1000.0f);  // 10**3
}

TEST(Logspace, Base2) {
    auto v = zt::logspace(1.0, 3.0, 3, /*base=*/2.0, zt::dtype(zt::kFloat));
    const auto* p = v.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 2.0f);  // 2**1
    EXPECT_FLOAT_EQ(p[1], 4.0f);  // 2**2
    EXPECT_FLOAT_EQ(p[2], 8.0f);  // 2**3
}

TEST(Linspace, MovesToRequestedDevice) {
    // device defaults to CPU; the tensor must be addressable on the host.
    auto v = zt::linspace(-1.0, 1.0, 3);
    EXPECT_TRUE(v.is_cpu());
    EXPECT_EQ(v.scalar_type(), zt::kFloat);
}
