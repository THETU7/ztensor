// tests/test_matmul.cpp
//
// Unit tests for matrix multiplication (DESIGN §8.5.A): mm, bmm, matmul
// (batched + batch-broadcast + 1D operands), addmm. CPU coverage; the CUDA
// backend has its own MatMul cases in test_cuda.cpp.
//
// Expected values are computed inline with a naive triple loop (no NumPy
// dependency), with a few hardcoded answers from NumPy for cross-confidence.

#include <cstdint>
#include <vector>

#include "ztensor/zt/Half.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

namespace {

// Naive reference matmul: A {m,k} @ B {k,n} -> C {m,n}, row-major.
template<typename T>
std::vector<T> ref_mm(
    const std::vector<T>& A, const std::vector<T>& B, int m, int k, int n) {
    std::vector<T> C(static_cast<std::size_t>(m * n), T{0});
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            T acc = T{0};
            for (int p = 0; p < k; ++p)
                acc += A[static_cast<std::size_t>(i * k + p)] *
                       B[static_cast<std::size_t>(p * n + j)];
            C[static_cast<std::size_t>(i * n + j)] = acc;
        }
    return C;
}

}  // namespace

// ===========================================================================
// mm: 2D @ 2D
// ===========================================================================
TEST(MatMul, MM) {
    // a = [[0,1,2],[3,4,5]]  (2x3), b = [[0,1,2,3],[4,5,6,7],[8,9,10,11]] (3x4)
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto b = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({3, 4});
    auto c = a.mm(b);
    ASSERT_EQ(c.dim(), 2);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 4);
    EXPECT_EQ(c.scalar_type(), zt::kFloat);

    // NumPy-known answer:
    //   [[ 20,  23,  26,  29],
    //    [ 56,  68,  80,  92]]
    const float* p = c.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 20.F);
    EXPECT_FLOAT_EQ(p[1], 23.F);
    EXPECT_FLOAT_EQ(p[2], 26.F);
    EXPECT_FLOAT_EQ(p[3], 29.F);
    EXPECT_FLOAT_EQ(p[4], 56.F);
    EXPECT_FLOAT_EQ(p[5], 68.F);
    EXPECT_FLOAT_EQ(p[6], 80.F);
    EXPECT_FLOAT_EQ(p[7], 92.F);
}

TEST(MatMul, MMNonContiguous) {
    // transpose of a contiguous matrix is non-contiguous; GEMM must still work.
    auto a = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({3, 4});
    auto at = a.transpose();  // 4x3 non-contiguous
    auto b = zt::ones({3, 5}, zt::dtype(zt::kFloat));
    auto c = at.mm(b);  // 4x5
    EXPECT_EQ(c.size(0), 4);
    EXPECT_EQ(c.size(1), 5);
    // Row i of at = column i of a; sum of column i of a.
    const float* cp = c.data_ptr<float>();
    for (int i = 0; i < 4; ++i) {
        float expected = 0;
        for (int r = 0; r < 3; ++r) expected += static_cast<float>(r * 4 + i);
        EXPECT_FLOAT_EQ(cp[i * 5 + 0], expected);
        EXPECT_FLOAT_EQ(cp[i * 5 + 4], expected);
    }
}

TEST(MatMul, MMIdentity) {
    auto a = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({3, 4});
    auto eye = zt::eye(4, zt::dtype(zt::kFloat));
    auto c = a.mm(eye);
    const float* ap = a.data_ptr<float>();
    const float* cp = c.data_ptr<float>();
    for (int i = 0; i < 12; ++i) EXPECT_FLOAT_EQ(cp[i], ap[i]);
}

TEST(MatMul, MMFloatAndDouble) {
    auto a = zt::full({2, 3}, 2.0, zt::dtype(zt::kFloat));
    auto b = zt::full({3, 4}, 3.0, zt::dtype(zt::kFloat));
    auto c = a.mm(b);  // 2*3 = 6 per element
    EXPECT_EQ(c.scalar_type(), zt::kFloat);
    for (int i = 0; i < 8; ++i) EXPECT_FLOAT_EQ(c.data_ptr<float>()[i], 18.F);

    auto ad = zt::full({2, 3}, 2.0, zt::dtype(zt::kDouble));
    auto bd = zt::full({3, 4}, 3.0, zt::dtype(zt::kDouble));
    auto cd = ad.mm(bd);
    EXPECT_EQ(cd.scalar_type(), zt::kDouble);
    for (int i = 0; i < 8; ++i)
        EXPECT_DOUBLE_EQ(cd.data_ptr<double>()[i], 18.0);
}

TEST(MatMul, MMHalf) {
    // Half inputs: CPU computes in float, writes back Half. Expect 18.0 per
    // cell.
    auto a = zt::full({2, 3}, zt::Scalar(zt::Half(2.0F)), zt::dtype(zt::kHalf));
    auto b = zt::full({3, 4}, zt::Scalar(zt::Half(3.0F)), zt::dtype(zt::kHalf));
    auto c = a.mm(b);
    EXPECT_EQ(c.scalar_type(), zt::kHalf);
    const auto* p = c.data_ptr<zt::Half>();
    for (int i = 0; i < 8; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(p[i]), 18.0F);
    }
}

// ===========================================================================
// mm error paths
// ===========================================================================
TEST(MatMul, MMShapeError) {
    auto a = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    auto b = zt::ones({4, 5}, zt::dtype(zt::kFloat));
    EXPECT_THROW(a.mm(b), std::runtime_error);  // 3 != 4
}

TEST(MatMul, MM1DRejected) {
    auto a = zt::ones({3}, zt::dtype(zt::kFloat));
    auto b = zt::ones({3, 4}, zt::dtype(zt::kFloat));
    EXPECT_THROW(a.mm(b), std::runtime_error);
}

TEST(MatMul, MMDtypeRejected) {
    auto a = zt::ones({2, 3}, zt::dtype(zt::kInt));
    auto b = zt::ones({3, 4}, zt::dtype(zt::kInt));
    EXPECT_THROW(a.mm(b), std::runtime_error);
}

TEST(MatMul, MMBFloat16Rejected) {
    auto a = zt::ones({2, 3}, zt::dtype(zt::kBFloat16));
    auto b = zt::ones({3, 4}, zt::dtype(zt::kBFloat16));
    EXPECT_THROW(a.mm(b), std::runtime_error);
}

// ===========================================================================
// bmm: 3D @ 3D
// ===========================================================================
TEST(MatMul, BMM) {
    auto a =
        zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2, 3});
    auto b =
        zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3, 4});
    auto c = a.bmm(b);
    ASSERT_EQ(c.dim(), 3);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 2);
    EXPECT_EQ(c.size(2), 4);

    // Per-batch reference.
    std::vector<float> aref(6), bref(12), cref;
    for (int bat = 0; bat < 2; ++bat) {
        for (int i = 0; i < 6; ++i) aref[i] = static_cast<float>(bat * 6 + i);
        for (int i = 0; i < 12; ++i) bref[i] = static_cast<float>(bat * 12 + i);
        cref = ref_mm<float>(aref, bref, 2, 3, 4);
        const float* cp = c.data_ptr<float>() + bat * 8;
        for (int i = 0; i < 8; ++i) EXPECT_FLOAT_EQ(cp[i], cref[i]);
    }
}

TEST(MatMul, BMMShapeError) {
    auto a = zt::ones({2, 2, 3}, zt::dtype(zt::kFloat));
    auto b = zt::ones({3, 3, 4}, zt::dtype(zt::kFloat));
    EXPECT_THROW(a.bmm(b), std::runtime_error);  // batch 2 != 3
}

TEST(MatMul, BMM3DOnly) {
    auto a = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    auto b = zt::ones({2, 3, 4}, zt::dtype(zt::kFloat));
    EXPECT_THROW(a.bmm(b), std::runtime_error);
}

// ===========================================================================
// matmul: N-d + batched + broadcast + 1D
// ===========================================================================
TEST(MatMul, MatMul2D) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto b = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({3, 4});
    auto c = a.matmul(b);
    ASSERT_EQ(c.dim(), 2);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 4);
    EXPECT_FLOAT_EQ(c.data_ptr<float>()[0], 20.F);
    EXPECT_FLOAT_EQ(c.data_ptr<float>()[7], 92.F);
}

TEST(MatMul, MatMulBatched) {
    auto a =
        zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2, 3});
    auto b =
        zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3, 4});
    auto c = a.matmul(b);
    ASSERT_EQ(c.dim(), 3);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 2);
    EXPECT_EQ(c.size(2), 4);
    // Same per-batch result as BMM.
    std::vector<float> aref(6), bref(12), cref;
    for (int bat = 0; bat < 2; ++bat) {
        for (int i = 0; i < 6; ++i) aref[i] = static_cast<float>(bat * 6 + i);
        for (int i = 0; i < 12; ++i) bref[i] = static_cast<float>(bat * 12 + i);
        cref = ref_mm<float>(aref, bref, 2, 3, 4);
        const float* cp = c.data_ptr<float>() + bat * 8;
        for (int i = 0; i < 8; ++i) EXPECT_FLOAT_EQ(cp[i], cref[i]);
    }
}

TEST(MatMul, MatMulBroadcast) {
    // A {2,1,2,3}, B {1,3,3,4} -> C {2,3,2,4}
    auto a =
        zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 1, 2, 3});
    auto b =
        zt::arange(0.0, 36.0, 1.0, zt::dtype(zt::kFloat)).reshape({1, 3, 3, 4});
    auto c = a.matmul(b);
    ASSERT_EQ(c.dim(), 4);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 3);
    EXPECT_EQ(c.size(2), 2);
    EXPECT_EQ(c.size(3), 4);

    // Reference: for each (g, h), compute a[g] @ b[h].
    std::vector<float> aslice(6), bslice(12);
    for (int g = 0; g < 2; ++g) {
        for (int h = 0; h < 3; ++h) {
            // a[g] is a[0,0,g,:] and a[1,0,g,:] -> but a is {2,1,2,3}; a[g] =
            // the single 2x3 slice at index [g,0].
            for (int i = 0; i < 6; ++i)
                aslice[i] = static_cast<float>(g * 6 + i);
            // b[h] is the 3x4 slice at [0,h].
            for (int i = 0; i < 12; ++i)
                bslice[i] = static_cast<float>(h * 12 + i);
            const auto cslice = ref_mm<float>(aslice, bslice, 2, 3, 4);
            // c[g,h,:,:] is row-major 2x4 at flat offset (g*3 + h)*8.
            const float* cp = c.data_ptr<float>() + (g * 3 + h) * 8;
            for (int i = 0; i < 8; ++i) EXPECT_FLOAT_EQ(cp[i], cslice[i]);
        }
    }
}

TEST(MatMul, MatMul1DVecVec) {
    // {k} @ {k} -> scalar (0-d).
    auto a = zt::full({4}, 2.0, zt::dtype(zt::kFloat));
    auto b = zt::full({4}, 3.0, zt::dtype(zt::kFloat));
    auto c = a.matmul(b);
    EXPECT_EQ(c.dim(), 0);
    EXPECT_FLOAT_EQ(c.item<float>(), 24.F);  // 4 * 2 * 3
}

TEST(MatMul, MatMul1DVecMat) {
    // {k} @ {k,n} -> {n}
    auto a = zt::full({3}, 2.0, zt::dtype(zt::kFloat));
    auto b = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({3, 4});
    auto c = a.matmul(b);
    ASSERT_EQ(c.dim(), 1);
    EXPECT_EQ(c.size(0), 4);
    // c[j] = 2 * sum_p b[p,j]
    const float* bp = b.data_ptr<float>();
    for (int j = 0; j < 4; ++j) {
        float expected = 0;
        for (int p = 0; p < 3; ++p) expected += 2.F * bp[p * 4 + j];
        EXPECT_FLOAT_EQ(c.data_ptr<float>()[j], expected);
    }
}

TEST(MatMul, MatMul1DMatVec) {
    // {m,k} @ {k} -> {m}
    auto a = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({3, 4});
    auto b = zt::full({4}, 1.0, zt::dtype(zt::kFloat));
    auto c = a.matmul(b);
    ASSERT_EQ(c.dim(), 1);
    EXPECT_EQ(c.size(0), 3);
    const float* ap = a.data_ptr<float>();
    for (int i = 0; i < 3; ++i) {
        float expected = 0;
        for (int p = 0; p < 4; ++p) expected += ap[i * 4 + p];
        EXPECT_FLOAT_EQ(c.data_ptr<float>()[i], expected);
    }
}

// ===========================================================================
// addmm
// ===========================================================================
TEST(MatMul, AddMM) {
    // out = 1*C + 1*(A@B)
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto b = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({3, 4});
    auto c = zt::ones({2, 4}, zt::dtype(zt::kFloat));
    auto out = c.addmm(a, b);
    ASSERT_EQ(out.dim(), 2);
    EXPECT_EQ(out.size(0), 2);
    EXPECT_EQ(out.size(1), 4);
    // C + A@B = 1 + [20,23,26,29, 56,68,80,92].
    const float* p = out.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 21.F);
    EXPECT_FLOAT_EQ(p[3], 30.F);
    EXPECT_FLOAT_EQ(p[4], 57.F);
    EXPECT_FLOAT_EQ(p[7], 93.F);
}

TEST(MatMul, AddMMBetaAlpha) {
    // out = 2*C + 0.5*(A@B), with A@B = full(6) of shape {2,4}.
    auto a = zt::full({2, 3}, 2.0, zt::dtype(zt::kFloat));
    auto b = zt::full({3, 4}, 3.0, zt::dtype(zt::kFloat));  // A@B = 18
    auto c = zt::ones({2, 4}, zt::dtype(zt::kFloat));
    auto out = c.addmm(a, b, /*beta=*/2.0, /*alpha=*/0.5);
    // 2*1 + 0.5*18 = 2 + 9 = 11
    const float* p = out.data_ptr<float>();
    for (int i = 0; i < 8; ++i) EXPECT_FLOAT_EQ(p[i], 11.F);
}

TEST(MatMul, AddMMDtypeError) {
    auto a = zt::ones({2, 3}, zt::dtype(zt::kInt));
    auto b = zt::ones({3, 4}, zt::dtype(zt::kInt));
    auto c = zt::ones({2, 4}, zt::dtype(zt::kFloat));
    EXPECT_THROW(c.addmm(a, b), std::runtime_error);
}

// ===========================================================================
// free functions
// ===========================================================================
TEST(MatMul, FreeFunctions) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto b = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({3, 4});
    auto c_mm = zt::mm(a, b);
    EXPECT_EQ(c_mm.data_ptr<float>()[0], 20.F);

    auto a3 =
        zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 2, 3});
    auto b3 =
        zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3, 4});
    auto c_bmm = zt::bmm(a3, b3);
    EXPECT_EQ(c_bmm.size(0), 2);

    auto c_matmul = zt::matmul(a, b);
    EXPECT_EQ(c_matmul.data_ptr<float>()[7], 92.F);

    auto c_addmm = zt::addmm(zt::ones({2, 4}, zt::dtype(zt::kFloat)), a, b);
    EXPECT_FLOAT_EQ(c_addmm.data_ptr<float>()[0], 21.F);
}
