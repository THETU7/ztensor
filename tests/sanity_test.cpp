// tests/sanity_test.cpp
//
// GoogleTest-driven sanity tests. Covers core type headers, the Tensor class
// (creation, views, copy, dtype cast), the phase-3 operators/reductions, and
// (under BUILD_CUDA_MODULE) the phase-4 CUDA backend.
//
// We provide our own `main` so that `zt::Logger::Init()` runs once before any
// test case (GoogleTest's default main does not know about the logger).

#include <vector>

#include "ztensor/zt/ArrayRef.h"
#include "ztensor/zt/Device.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/SmallVector.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/TensorOptions.h"
#include "ztensor/zt/utility/Log.h"

#include <gtest/gtest.h>

int main(int argc, char** argv) {
    zt::Logger::Init();
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

// ---------------------------------------------------------------------------
// Phase-1 core type headers (regression coverage).
// ---------------------------------------------------------------------------
TEST(CoreTypes, ScalarTypeSizes) {
    EXPECT_EQ(zt::elementSize(zt::kFloat), 4);
    EXPECT_EQ(zt::elementSize(zt::kLong), 8);
    EXPECT_EQ(zt::CppTypeToScalarType<float>::value, zt::kFloat);
    static_assert(
        std::is_same<zt::ScalarTypeToCppType<zt::kLong>::type, int64_t>::value,
        "scalar<->cpp type mapping");
    EXPECT_EQ(zt::promoteTypes(zt::kInt, zt::kLong), zt::kLong);
}

TEST(CoreTypes, Device) {
    EXPECT_EQ(zt::Device("cuda:1").index(), 1);
    EXPECT_EQ(zt::Device("cpu").string(), "cpu");
}

TEST(CoreTypes, SmallVector) {
    zt::SmallVector<int64_t, 4> sv{1, 2, 3};
    sv.push_back(4);
    EXPECT_EQ(sv.size(), 4u);
    EXPECT_EQ(sv[3], 4);
}

// ---------------------------------------------------------------------------
// Phase-2: Tensor creation.
// ---------------------------------------------------------------------------
TEST(TensorCreation, Factories) {
    auto ones = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    EXPECT_EQ(ones.dim(), 2);
    EXPECT_EQ(ones.size(0), 2);
    EXPECT_EQ(ones.size(1), 3);
    EXPECT_EQ(ones.numel(), 6);
    EXPECT_TRUE(ones.is_contiguous());
    EXPECT_EQ(ones.scalar_type(), zt::kFloat);
    EXPECT_TRUE(ones.device().is_cpu());
    EXPECT_EQ(*ones.data_ptr<float>(), 1.0f);
    EXPECT_EQ(ones.strides()[0], 3);
    EXPECT_EQ(ones.strides()[1], 1);

    auto zeros = zt::zeros({4}, zt::dtype(zt::kInt));
    EXPECT_EQ(zeros.numel(), 4);
    EXPECT_EQ(*zeros.data_ptr<int32_t>(), 0);

    auto full = zt::full({2, 2}, zt::Scalar(7), zt::dtype(zt::kInt));
    EXPECT_EQ(*full.data_ptr<int32_t>(), 7);

    auto eye = zt::eye(3, zt::dtype(zt::kDouble));
    const double* ep = static_cast<const double*>(eye.data_ptr());
    EXPECT_EQ(ep[0], 1.0);
    EXPECT_EQ(ep[1], 0.0);
    EXPECT_EQ(ep[4], 1.0);
    EXPECT_EQ(ep[8], 1.0);

    auto rng = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kInt));
    EXPECT_EQ(rng.numel(), 5);
    for (int i = 0; i < 5; ++i) EXPECT_EQ(rng.data_ptr<int32_t>()[i], i);
}

// ---------------------------------------------------------------------------
// View (zero-copy): shares the Blob.
// ---------------------------------------------------------------------------
TEST(TensorViews, ZeroCopy) {
    auto ones = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    auto v = ones.view({6});
    EXPECT_EQ(v.numel(), 6);
    EXPECT_EQ(v.size(0), 6);
    EXPECT_TRUE(v.is_contiguous());
    // Mutate via the view -> visible in the original (same Blob).
    v.data_ptr<float>()[0] = 42.0f;
    EXPECT_EQ(*ones.data_ptr<float>(), 42.0f);

    // reshape over a contiguous tensor is a view.
    auto rng = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kInt));
    auto r = rng.reshape({5});
    EXPECT_EQ(r.numel(), 5);
    EXPECT_EQ(r.data_ptr<int32_t>(), rng.data_ptr<int32_t>());  // same pointer
}

// ---------------------------------------------------------------------------
// Transpose -> non-contiguous; contiguous() materializes a copy.
// ---------------------------------------------------------------------------
TEST(TensorViews, TransposeAndContiguous) {
    auto base = zt::full({2, 3}, zt::Scalar(0), zt::dtype(zt::kInt));
    for (int i = 0; i < 6; ++i) base.data_ptr<int32_t>()[i] = i;  // 0..5
    auto tr = base.transpose();  // {3,2}, strides {1,3}, non-contiguous
    EXPECT_EQ(tr.size(0), 3);
    EXPECT_EQ(tr.size(1), 2);
    EXPECT_FALSE(tr.is_contiguous());
    // tr[r][c] = base[c][r] = base[c*3 + r]
    EXPECT_EQ(tr.data_ptr<int32_t>()[0 * tr.stride(0) + 0 * tr.stride(1)], 0);
    EXPECT_EQ(tr.data_ptr<int32_t>()[1 * tr.stride(0) + 0 * tr.stride(1)], 1);
    EXPECT_EQ(tr.data_ptr<int32_t>()[0 * tr.stride(0) + 1 * tr.stride(1)], 3);
    auto contig = tr.contiguous();
    EXPECT_TRUE(contig.is_contiguous());
    // contiguous materializes in row-major: row-major of transposed view.
    const int32_t* cp = contig.data_ptr<int32_t>();
    EXPECT_EQ(cp[0], 0);
    EXPECT_EQ(cp[1], 3);
    EXPECT_EQ(cp[2], 1);
    EXPECT_EQ(cp[3], 4);
    EXPECT_EQ(cp[4], 2);
    EXPECT_EQ(cp[5], 5);
}

// ---------------------------------------------------------------------------
// clone: independent copy.
// ---------------------------------------------------------------------------
TEST(TensorCopy, CloneIsIndependent) {
    auto a = zt::full({3}, zt::Scalar(1), zt::dtype(zt::kInt));
    auto b = a.clone();
    b.data_ptr<int32_t>()[0] = 99;
    EXPECT_EQ(a.data_ptr<int32_t>()[0], 1);  // unchanged
}

// ---------------------------------------------------------------------------
// copy_ with dtype cast.
// ---------------------------------------------------------------------------
TEST(TensorCopy, CopyWithCast) {
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt));  // [0,1,2,3]
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat));
    dst.copy_(src);
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(dst.data_ptr<float>()[i], static_cast<float>(i));
}

// ---------------------------------------------------------------------------
// to(): dtype change returns a new tensor; original unchanged.
// ---------------------------------------------------------------------------
TEST(TensorCopy, ToChangesDtype) {
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt));  // [0,1,2,3]
    auto f = src.to(zt::kFloat);
    EXPECT_EQ(f.scalar_type(), zt::kFloat);
    EXPECT_EQ(src.scalar_type(), zt::kInt);
    EXPECT_EQ(f.data_ptr<float>()[2], 2.0f);
}

// ---------------------------------------------------------------------------
// from_blob: does NOT own (no deleter).
// ---------------------------------------------------------------------------
TEST(TensorFactories, FromBlobDoesNotOwn) {
    std::vector<float> ext{10.f, 20.f, 30.f};
    auto wrapped = zt::from_blob(ext.data(), {3}, zt::dtype(zt::kFloat));
    EXPECT_EQ(wrapped.numel(), 3);
    EXPECT_EQ(wrapped.data_ptr<float>()[1], 20.f);
}

// ---------------------------------------------------------------------------
// squeeze / unsqueeze / permute / flatten / slice.
// ---------------------------------------------------------------------------
TEST(TensorViews, ShapeOps) {
    auto base = zt::full({2, 3}, zt::Scalar(0), zt::dtype(zt::kInt));
    for (int i = 0; i < 6; ++i) base.data_ptr<int32_t>()[i] = i;

    auto s = zt::ones({1, 3, 1}, zt::dtype(zt::kInt));
    auto sq = s.squeeze();
    EXPECT_EQ(sq.dim(), 1);
    EXPECT_EQ(sq.size(0), 3);
    auto usq = zt::ones({3}, zt::dtype(zt::kInt)).unsqueeze(0);
    EXPECT_EQ(usq.dim(), 2);
    EXPECT_EQ(usq.size(0), 1);
    EXPECT_EQ(usq.size(1), 3);
    auto p = base.permute({1, 0});  // {3,2}, same as transpose for 2-D
    EXPECT_EQ(p.size(0), 3);
    EXPECT_EQ(p.size(1), 2);
    auto fl = base.flatten();
    EXPECT_EQ(fl.dim(), 1);
    EXPECT_EQ(fl.numel(), 6);
    auto sl = base.slice(0, 1, 2);  // row 1
    EXPECT_EQ(sl.size(0), 1);
    EXPECT_EQ(sl.size(1), 3);
    EXPECT_EQ(sl.data_ptr<int32_t>()[0], 3);
}

// ---------------------------------------------------------------------------
// Assignment semantics: shallow on lvalue.
// ---------------------------------------------------------------------------
TEST(TensorAssignment, ShallowOnLvalue) {
    auto x = zt::ones({2}, zt::dtype(zt::kInt));
    zt::Tensor y;  // default
    y = x;         // shallow: shares Blob
    EXPECT_EQ(y.data_ptr<int32_t>(), x.data_ptr<int32_t>());
}

// ---------------------------------------------------------------------------
// Phase-3: Fill kernel (contiguous fast path + strided Indexer path).
// ---------------------------------------------------------------------------
TEST(KernelFill, ContiguousAndStrided) {
    auto m = zt::zeros({2, 3}, zt::dtype(zt::kFloat));
    m.fill_(7.0);  // contiguous -> std::fill_n fast path
    for (int i = 0; i < 6; ++i) EXPECT_EQ(m.data_ptr<float>()[i], 7.0f);

    // Filling through a transposed (non-contiguous) view must reach every
    // element of the underlying storage via the Indexer's strided decode.
    auto base2 = zt::zeros({2, 3}, zt::dtype(zt::kInt));
    auto tv = base2.transpose();  // {3,2}, strides {1,3}, non-contiguous
    ASSERT_FALSE(tv.is_contiguous());
    tv.fill_(9);
    for (int i = 0; i < 6; ++i) EXPECT_EQ(base2.data_ptr<int32_t>()[i], 9);
    tv.zero_();
    for (int i = 0; i < 6; ++i) EXPECT_EQ(base2.data_ptr<int32_t>()[i], 0);
}

// ---------------------------------------------------------------------------
// Phase-3: element-wise operators (arithmetic + comparisons).
// Each result is bound to a named local BEFORE taking data_ptr(): the
// pointer must outlive the temporary it reads from.
// ---------------------------------------------------------------------------
class ElementWiseTest : public ::testing::Test {
protected:
    // a = [[0,1,2],[3,4,5]] (int), b = all 10 (int).
    zt::Tensor a =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    zt::Tensor b = zt::full({2, 3}, zt::Scalar(10), zt::dtype(zt::kInt));
};

TEST_F(ElementWiseTest, TensorPlusTensorInt) {
    auto r = a + b;  // [[10,11,12],[13,14,15]]
    EXPECT_EQ(r.scalar_type(), zt::kInt);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 10);
    EXPECT_EQ(p[1], 11);
    EXPECT_EQ(p[5], 15);
}

TEST_F(ElementWiseTest, SubMul) {
    {
        auto r = a - b;  // [[-10,-9,-8],[-7,-6,-5]]
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], -10);
        EXPECT_EQ(p[5], -5);
    }
    {
        auto r = a * b;  // [[0,10,20],[30,40,50]]
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[1], 10);
        EXPECT_EQ(p[5], 50);
    }
}

TEST_F(ElementWiseTest, ScalarOperandsAndNeg) {
    {
        auto r = a + 5;  // [[5,6,7],[8,9,10]]
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 5);
        EXPECT_EQ(p[5], 10);
    }
    {
        auto r = 5 + a;
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 5);
        EXPECT_EQ(p[5], 10);
    }
    {
        auto r = 5 - a;  // [[5,4,3],[2,1,0]]
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 5);
        EXPECT_EQ(p[1], 4);
        EXPECT_EQ(p[5], 0);
    }
    {
        auto r = -a;  // [[0,-1,-2],[-3,-4,-5]]
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 0);
        EXPECT_EQ(p[1], -1);
        EXPECT_EQ(p[5], -5);
    }
}

TEST_F(ElementWiseTest, Broadcasting) {
    // Broadcasting: {2,3} + {3}.
    auto row = zt::full({3}, zt::Scalar(100), zt::dtype(zt::kInt));
    auto r = a + row;  // [[100,101,102],[103,104,105]]
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 100);
    EXPECT_EQ(p[2], 102);
    EXPECT_EQ(p[3], 103);
    EXPECT_EQ(p[5], 105);
}

TEST_F(ElementWiseTest, TypePromotion) {
    // Type promotion: int + double scalar -> Double.
    auto af = a + 1.5;
    EXPECT_EQ(af.scalar_type(), zt::kDouble);
    EXPECT_EQ(af.data_ptr<double>()[0], 1.5);
    EXPECT_EQ(af.data_ptr<double>()[5], 6.5);
}

TEST_F(ElementWiseTest, TrueDivision) {
    // div: int / int -> Float (NumPy true division), exact values.
    auto num = zt::full({3}, zt::Scalar(8), zt::dtype(zt::kInt));
    auto den = zt::full({3}, zt::Scalar(0), zt::dtype(zt::kInt));
    den.data_ptr<int32_t>()[0] = 2;
    den.data_ptr<int32_t>()[1] = 4;
    den.data_ptr<int32_t>()[2] = 8;  // [2,4,8]
    {
        auto r = num / den;  // [4,2,1]
        EXPECT_EQ(r.scalar_type(), zt::kFloat);
        const auto* rp = r.data_ptr<float>();
        EXPECT_EQ(rp[0], 4.0f);
        EXPECT_EQ(rp[1], 2.0f);
        EXPECT_EQ(rp[2], 1.0f);
    }
    // Scalar / Tensor (the out-of-line operator).
    {
        auto r = zt::Scalar(8) / den;  // [4,2,1]
        EXPECT_EQ(r.scalar_type(), zt::kFloat);
        EXPECT_EQ(r.data_ptr<float>()[2], 1.0f);
    }
}

TEST_F(ElementWiseTest, ComparisonsToBool) {
    // Comparisons -> Bool tensors.
    auto c = zt::arange(1.0, 7.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    {
        auto msk = c > 3;  // [[F,F,F],[T,T,T]]
        EXPECT_EQ(msk.scalar_type(), zt::kBool);
        const auto* p = msk.data_ptr<bool>();
        EXPECT_FALSE(p[0]);
        EXPECT_FALSE(p[2]);
        EXPECT_TRUE(p[3]);
        EXPECT_TRUE(p[5]);
    }
    {
        auto msk = c == c;  // all true
        const auto* p = msk.data_ptr<bool>();
        EXPECT_TRUE(p[0]);
        EXPECT_TRUE(p[5]);
    }
    {
        auto msk = c != c;  // all false
        const auto* p = msk.data_ptr<bool>();
        EXPECT_FALSE(p[0]);
        EXPECT_FALSE(p[5]);
    }
    {
        auto msk = c < 4;  // [[T,T,T],[F,F,F]]
        const auto* p = msk.data_ptr<bool>();
        EXPECT_TRUE(p[0]);
        EXPECT_TRUE(p[2]);
        EXPECT_FALSE(p[3]);
        EXPECT_FALSE(p[5]);
    }
    {
        // 4 >= c  <=>  c <= 4  -> [[T,T,T],[T,F,F]]
        auto msk = 4 >= c;
        const auto* p = msk.data_ptr<bool>();
        EXPECT_TRUE(p[0]);
        EXPECT_TRUE(p[3]);
        EXPECT_FALSE(p[4]);
        EXPECT_FALSE(p[5]);
    }
}

TEST_F(ElementWiseTest, InplaceAndCompound) {
    // Inplace + compound assignment.
    auto x = zt::ones({3}, zt::dtype(zt::kInt));  // [1,1,1]
    x.add_(2);                                    // [3,3,3]
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 3);
    auto z = zt::full({3}, zt::Scalar(0), zt::dtype(zt::kInt));
    z.data_ptr<int32_t>()[0] = 1;
    z.data_ptr<int32_t>()[1] = 2;
    z.data_ptr<int32_t>()[2] = 3;  // [1,2,3]
    x.mul_(z);                     // [3,6,9]
    EXPECT_EQ(x.data_ptr<int32_t>()[2], 9);
    x += 1;  // [4,7,10]
    EXPECT_EQ(x.data_ptr<int32_t>()[1], 7);
    x -= z;  // [3,5,7]
    EXPECT_EQ(x.data_ptr<int32_t>()[2], 7);
    x.neg_();  // [-3,-5,-7]
    EXPECT_EQ(x.data_ptr<int32_t>()[0], -3);
}

TEST_F(ElementWiseTest, NonContiguousInput) {
    // Non-contiguous (transposed) input: BinaryEW must decode strides.
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto mt = m.transpose();  // {3,2}, strides {1,3}, non-contiguous
    ASSERT_FALSE(mt.is_contiguous());
    auto mt2 = mt + mt;
    // mt = [[0,3],[1,4],[2,5]] -> mt+mt = [[0,6],[2,8],[4,10]]
    const auto* p = mt2.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 6);
    EXPECT_EQ(p[2], 2);
    EXPECT_EQ(p[3], 8);
    EXPECT_EQ(p[4], 4);
    EXPECT_EQ(p[5], 10);
}

TEST_F(ElementWiseTest, AcceptancePrecursor) {
    // Acceptance precursor (full ones+ones+sum lands with reductions).
    auto m44 = zt::ones({4, 4}, zt::dtype(zt::kFloat)) +
               zt::ones({4, 4}, zt::dtype(zt::kFloat));
    EXPECT_EQ(m44.scalar_type(), zt::kFloat);
    const auto* p = m44.data_ptr<float>();
    EXPECT_EQ(p[0], 2.0f);
    EXPECT_EQ(p[15], 2.0f);
}

// ---------------------------------------------------------------------------
// Phase-3: reductions (sum / mean / max / min), full + per-axis.
// Values are cross-checked against NumPy semantics.
// ---------------------------------------------------------------------------
class ReductionTest : public ::testing::Test {
protected:
    // a = [[0,1,2],[3,4,5]] (int).
    zt::Tensor a =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
};

TEST_F(ReductionTest, FullReductions) {
    {
        auto s = a.sum();
        EXPECT_EQ(s.dim(), 0);
        EXPECT_EQ(s.numel(), 1);
        EXPECT_EQ(s.scalar_type(), zt::kInt);  // sum preserves int
        EXPECT_EQ(s.item<int32_t>(), 15);      // 0+1+2+3+4+5
    }
    {
        EXPECT_EQ(a.min().item<int32_t>(), 0);
        EXPECT_EQ(a.max().item<int32_t>(), 5);
    }
    {
        // mean of an integer tensor -> Float (NumPy-friendly).
        auto m = a.mean();
        EXPECT_EQ(m.scalar_type(), zt::kFloat);
        EXPECT_EQ(m.item<float>(), 2.5f);  // 15 / 6
    }
}

TEST_F(ReductionTest, PerAxis) {
    {
        auto s0 = a.sum(0);  // column sums -> [3,5,7]
        EXPECT_EQ(s0.dim(), 1);
        EXPECT_EQ(s0.size(0), 3);
        const auto* p = s0.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 3);
        EXPECT_EQ(p[1], 5);
        EXPECT_EQ(p[2], 7);
    }
    {
        auto s1 = a.sum(1);  // row sums -> [3,12]
        const auto* p = s1.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 3);
        EXPECT_EQ(p[1], 12);
    }
    {
        // keepdim retains the reduced axis as size 1.
        auto s0k = a.sum(0, /*keepdim=*/true);
        EXPECT_EQ(s0k.dim(), 2);
        EXPECT_EQ(s0k.size(0), 1);
        EXPECT_EQ(s0k.size(1), 3);
        EXPECT_EQ(s0k.data_ptr<int32_t>()[1], 5);
    }
    {
        // mean over dim 1, integer input -> Float: [(0+1+2)/3, (3+4+5)/3].
        auto m1 = a.mean(1);
        EXPECT_EQ(m1.scalar_type(), zt::kFloat);
        const auto* p = m1.data_ptr<float>();
        EXPECT_EQ(p[0], 1.0f);
        EXPECT_EQ(p[1], 4.0f);
    }
    {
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
}

TEST_F(ReductionTest, PreservesFloatDtype) {
    // mean of a float tensor preserves dtype.
    auto af = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat));  // [0,1,2,3]
    auto m = af.mean();
    EXPECT_EQ(m.scalar_type(), zt::kFloat);
    EXPECT_EQ(m.item<float>(), 1.5f);  // 6 / 4
}

TEST_F(ReductionTest, NonContiguousInput) {
    // Reduction over a non-contiguous (transposed) input: the Indexer must
    // decode strides. mt = [[0,3],[1,4],[2,5]], sum(1) -> [3,5,7].
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
    auto mt = m.transpose();
    ASSERT_FALSE(mt.is_contiguous());
    auto s = mt.sum(1);
    const auto* p = s.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[1], 5);
    EXPECT_EQ(p[2], 7);
}

TEST_F(ReductionTest, NegativeDim) {
    // Negative dim indexing: sum({-1}) == sum({1}). Bind to a named local
    // before taking data_ptr() (the temporary must outlive the pointer).
    auto s = a.sum({-1});
    const auto* p = s.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[1], 12);
}

// ---------------------------------------------------------------------------
// Phase-3 acceptance: ones({4,4}).add(ones({4,4})).sum() == 32.
// ---------------------------------------------------------------------------
TEST(Acceptance, Phase3OnesAddOnesSum) {
    const auto total = zt::ones({4, 4}, zt::dtype(zt::kFloat))
                           .add(zt::ones({4, 4}, zt::dtype(zt::kFloat)))
                           .sum();
    EXPECT_EQ(total.dim(), 0);
    EXPECT_EQ(total.item<float>(), 32.0f);
}

// ===========================================================================
// Phase-4: CUDA backend (only compiled under BUILD_CUDA_MODULE).
//
// Acceptance (DESIGN.md §11): CPU + CUDA dual-backend, all of
// factories/arithmetic/fill/copy/shape-ops/reductions correct on CUDA and
// numerically equal to NumPy; CPU<->CUDA to()/copy_() correct.
//
// Each result is bound to a named local BEFORE taking data_ptr(): the
// device-resident pointer is only valid while the owning Tensor lives.
// ===========================================================================
#ifdef BUILD_CUDA_MODULE
TEST(CudaBackend, DeviceAndTransfer) {
    // 1) to() moves a CPU tensor onto the GPU.
    auto a = zt::ones({4, 4}, zt::dtype(zt::kFloat));
    ASSERT_TRUE(a.is_cpu());
    auto g = a.cuda();
    ASSERT_TRUE(g.is_cuda());
    // cuda() targets the default device, which stringifies as "cuda".
    EXPECT_EQ(g.device().string(), "cuda");
    EXPECT_EQ(g.numel(), 16);
    EXPECT_TRUE(g.is_contiguous());

    // 2) cuda() -> cpu() round-trips values.
    auto back = g.cpu();
    ASSERT_TRUE(back.is_cpu());
    EXPECT_EQ(back.data_ptr<float>()[0], 1.0f);
    EXPECT_EQ(back.data_ptr<float>()[15], 1.0f);

    // 3) to(device) round-trips a non-trivial value.
    auto rng = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat));  // [0..5]
    auto grng = rng.to(zt::Device("cuda:0"));
    ASSERT_TRUE(grng.is_cuda());
    auto back2 = grng.to(zt::Device(zt::kCPU));
    for (int i = 0; i < 6; ++i) EXPECT_EQ(back2.data_ptr<float>()[i], float(i));
}

TEST(CudaBackend, Factories) {
    const zt::TensorOptions cuda =
        zt::TensorOptions().device(zt::Device("cuda:0"));
    auto ones = zt::ones({2, 3}, cuda);
    EXPECT_TRUE(ones.is_cuda());
    EXPECT_EQ(ones.scalar_type(), zt::kFloat);
    // Verify values via a CPU round-trip.
    auto host = ones.cpu();
    for (int i = 0; i < 6; ++i) EXPECT_EQ(host.data_ptr<float>()[i], 1.0f);

    auto zeros = zt::zeros({4}, cuda);
    EXPECT_TRUE(zeros.is_cuda());
    EXPECT_EQ(zeros.cpu().data_ptr<float>()[0], 0.0f);

    auto full = zt::full({2, 2}, zt::Scalar(7), cuda);
    EXPECT_EQ(full.cpu().data_ptr<float>()[0], 7.0f);
    EXPECT_EQ(full.cpu().data_ptr<float>()[3], 7.0f);

    auto eye = zt::eye(3, cuda);
    auto eh = eye.cpu();
    EXPECT_EQ(eh.data_ptr<float>()[0], 1.0f);
    EXPECT_EQ(eh.data_ptr<float>()[1], 0.0f);
    EXPECT_EQ(eh.data_ptr<float>()[4], 1.0f);
    EXPECT_EQ(eh.data_ptr<float>()[8], 1.0f);
}

TEST(CudaBackend, Arithmetic) {
    // a = [[0,1,2],[3,4,5]] on GPU.
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    auto b = zt::full({2, 3}, zt::Scalar(10), zt::dtype(zt::kInt))
                 .to(zt::Device("cuda:0"));

    {
        auto r = (a + b).cpu();  // [[10,11,12],[13,14,15]]
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 10);
        EXPECT_EQ(p[5], 15);
    }
    {
        auto r = (a * b).cpu();  // [[0,10,20],[30,40,50]]
        EXPECT_EQ(r.data_ptr<int32_t>()[5], 50);
    }
    {
        auto r = (-a).cpu();  // [[0,-1,-2],[-3,-4,-5]]
        EXPECT_EQ(r.data_ptr<int32_t>()[5], -5);
    }
    {
        // Broadcasting: {2,3} + {3} on GPU.
        auto row = zt::full({3}, zt::Scalar(100), zt::dtype(zt::kInt)).cuda();
        auto r = (a + row).cpu();  // [[100,101,102],[103,104,105]]
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 100);
        EXPECT_EQ(p[5], 105);
    }
    {
        // True division int/int -> Float on GPU. Build the divisor on the CPU
        // (direct host writes into a device pointer are illegal), then move.
        std::vector<int32_t> dvals{2, 4, 8};
        auto den_cpu = zt::from_blob(dvals.data(), {3}, zt::dtype(zt::kInt));
        auto num = zt::full({3}, zt::Scalar(8), zt::dtype(zt::kInt)).cuda();
        auto den = den_cpu.cuda();
        auto r = (num / den).cpu();  // [4,2,1]
        EXPECT_EQ(r.scalar_type(), zt::kFloat);
        EXPECT_EQ(r.data_ptr<float>()[0], 4.0f);
        EXPECT_EQ(r.data_ptr<float>()[2], 1.0f);
    }
}

TEST(CudaBackend, Comparisons) {
    auto c = zt::arange(1.0, 7.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    auto msk = (c > 3).cpu();  // [[F,F,F],[T,T,T]]
    EXPECT_EQ(msk.scalar_type(), zt::kBool);
    const auto* p = msk.data_ptr<bool>();
    EXPECT_FALSE(p[2]);
    EXPECT_TRUE(p[3]);
    EXPECT_TRUE(p[5]);
}

TEST(CudaBackend, FillAndZero) {
    auto m = zt::zeros({2, 3}, zt::dtype(zt::kFloat)).cuda();
    m.fill_(7.0);
    auto host = m.cpu();
    for (int i = 0; i < 6; ++i) EXPECT_EQ(host.data_ptr<float>()[i], 7.0f);
    m.zero_();
    auto host2 = m.cpu();
    for (int i = 0; i < 6; ++i) EXPECT_EQ(host2.data_ptr<float>()[i], 0.0f);
}

TEST(CudaBackend, CopyWithCastOnDevice) {
    // dtype cast entirely on the GPU (no host round-trip).
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt)).cuda();
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat)).cuda();
    dst.copy_(src);
    ASSERT_TRUE(dst.is_cuda());
    auto host = dst.cpu();
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(host.data_ptr<float>()[i], static_cast<float>(i));
}

TEST(CudaBackend, CopyCrossDeviceWithCast) {
    // CPU src (int) -> CUDA dst (float): cross-device AND dtype cast in one go.
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt));  // CPU
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat)).cuda();
    dst.copy_(src);
    ASSERT_TRUE(dst.is_cuda());
    auto host = dst.cpu();
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(host.data_ptr<float>()[i], static_cast<float>(i));

    // CUDA src (float) -> CPU dst (int): the reverse direction.
    auto src2 = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat)).cuda();
    auto dst2 = zt::empty({4}, zt::dtype(zt::kInt));  // CPU
    dst2.copy_(src2);
    ASSERT_TRUE(dst2.is_cpu());
    for (int i = 0; i < 4; ++i) EXPECT_EQ(dst2.data_ptr<int32_t>()[i], i);
}

TEST(CudaBackend, NonContiguousArithmetic) {
    // Transposed (non-contiguous) CUDA input: BinaryEWCUDA must decode strides.
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    auto mt = m.transpose();  // {3,2}, strides {1,3}, non-contiguous
    ASSERT_FALSE(mt.is_contiguous());
    auto mt2 = (mt + mt).cpu();
    // mt = [[0,3],[1,4],[2,5]] -> mt+mt = [[0,6],[2,8],[4,10]]
    const auto* p = mt2.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 6);
    EXPECT_EQ(p[2], 2);
    EXPECT_EQ(p[5], 10);
}

TEST(CudaBackend, Reductions) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));  // [[0,1,2],[3,4,5]]

    {
        auto s = a.sum().cpu();
        EXPECT_EQ(s.item<int32_t>(), 15);
    }
    {
        EXPECT_EQ(a.min().cpu().item<int32_t>(), 0);
        EXPECT_EQ(a.max().cpu().item<int32_t>(), 5);
    }
    {
        // mean of integer tensor -> Float.
        auto m = a.mean().cpu();
        EXPECT_EQ(m.scalar_type(), zt::kFloat);
        EXPECT_EQ(m.item<float>(), 2.5f);
    }
    {
        // Per-axis: sum(0) -> column sums [3,5,7].
        auto s0 = a.sum(0).cpu();
        const auto* p = s0.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 3);
        EXPECT_EQ(p[1], 5);
        EXPECT_EQ(p[2], 7);
    }
    {
        // mean(1) over integer input -> Float: [(0+1+2)/3, (3+4+5)/3].
        auto m1 = a.mean(1).cpu();
        EXPECT_EQ(m1.scalar_type(), zt::kFloat);
        const auto* p = m1.data_ptr<float>();
        EXPECT_EQ(p[0], 1.0f);
        EXPECT_EQ(p[1], 4.0f);
    }
}

TEST(CudaBackend, SmallIntReduction) {
    // Exercises the serial-fallback path (8/16-bit ints have no atomic).
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kShort))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    auto s = a.sum().cpu();
    EXPECT_EQ(s.item<int16_t>(), 15);
    EXPECT_EQ(a.max().cpu().item<int16_t>(), 5);
    EXPECT_EQ(a.min().cpu().item<int16_t>(), 0);
}

TEST(CudaBackend, ShapeOpsAreZeroCopyOnGPU) {
    // view/reshape/transpose on a CUDA tensor share the Blob (no data move).
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).cuda();
    auto v = a.view({2, 3});
    EXPECT_TRUE(v.is_cuda());
    EXPECT_EQ(v.data_ptr<float>(), a.data_ptr<float>());  // same device pointer
    auto tr = v.transpose();
    EXPECT_TRUE(tr.is_cuda());
    EXPECT_FALSE(tr.is_contiguous());
    // contiguous() on a CUDA tensor materializes a CUDA copy.
    auto c = tr.contiguous();
    EXPECT_TRUE(c.is_cuda());
    EXPECT_TRUE(c.is_contiguous());
}

// Phase-4 acceptance (DESIGN.md §11): the canonical CPU<->CUDA expression
// ones({4,4}).add(ones({4,4})).sum() on CUDA equals the NumPy result (32).
TEST(CudaAcceptance, Phase4OnesAddOnesSum) {
    const auto total = zt::ones({4, 4}, zt::dtype(zt::kFloat))
                           .to(zt::Device("cuda:0"))
                           .add(zt::ones({4, 4}, zt::dtype(zt::kFloat))
                                    .to(zt::Device("cuda:0")))
                           .sum();
    ASSERT_TRUE(total.is_cuda());
    EXPECT_EQ(total.dim(), 0);
    EXPECT_EQ(total.cpu().item<float>(), 32.0f);
}
#endif  // BUILD_CUDA_MODULE
