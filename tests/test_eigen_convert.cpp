// tests/test_eigen_convert.cpp
//
// Eigen <-> ztensor interop (zt::eigen). Covers the opt-in header
// ztensor/zt/eigen/EigenConvert.h: aliases, from_vector (view + owning move),
// to_vector, and the sizeof(Vec)-derived stride behavior that keeps
// over-aligned Eigen types correct.

#include <vector>

#include <Eigen/Core>

#include "ztensor/zt/eigen/EigenConvert.h"

#include <gtest/gtest.h>

// The point-cloud主力 types are NOT over-aligned: sizeof ==
// Rows*sizeof(Scalar), so a std::vector of them is dense and the resulting
// Tensor is contiguous.
static_assert(sizeof(zt::eigen::Vec3f) == 12, "Vec3f expected 12 bytes");
static_assert(sizeof(zt::eigen::Vec3d) == 24, "Vec3d expected 24 bytes");
static_assert(sizeof(zt::eigen::Vec2f) == 8, "Vec2f expected 8 bytes");
static_assert(sizeof(zt::eigen::Matrix3f) == 36, "Matrix3f expected 36 bytes");
static_assert(sizeof(zt::eigen::Matrix3d) == 72, "Matrix3d expected 72 bytes");
static_assert(sizeof(zt::eigen::Matrix4d) == 128,
              "Matrix4d expected 128 bytes");

namespace {
using zt::eigen::Matrix2d;
using zt::eigen::Matrix3d;
using zt::eigen::Matrix3f;
using zt::eigen::Matrix4d;
using zt::eigen::Matrix4f;
using zt::eigen::MatrixXd;
using zt::eigen::MatrixXf;
using zt::eigen::Vec2d;
using zt::eigen::Vec2f;
using zt::eigen::Vec3d;
using zt::eigen::Vec3f;
}  // namespace

// ===========================================================================
// from_vector — non-owning view
// ===========================================================================
TEST(EigenConvert, FromVectorViewVec3f) {
    std::vector<Vec3f> pts{Vec3f(1, 2, 3), Vec3f(4, 5, 6), Vec3f(7, 8, 9)};
    auto t = zt::eigen::from_vector(pts);

    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.size(0), 3);
    EXPECT_EQ(t.size(1), 3);
    EXPECT_EQ(t.scalar_type(), zt::kFloat);
    EXPECT_TRUE(t.is_contiguous());
    // It is a zero-copy view: the Tensor's base pointer is the vector's data.
    EXPECT_EQ(static_cast<const void*>(t.data_ptr<float>()),
              static_cast<const void*>(pts.data()));
    EXPECT_FLOAT_EQ(t.data_ptr<float>()[4], 5.0f);  // pts[1].y()
}

TEST(EigenConvert, FromVectorViewVec3d) {
    std::vector<Vec3d> pts{Vec3d(1.5, 2.5, 3.5)};
    auto t = zt::eigen::from_vector(pts);
    EXPECT_EQ(t.scalar_type(), zt::kDouble);
    EXPECT_EQ(t.size(0), 1);
    EXPECT_EQ(t.size(1), 3);
    EXPECT_DOUBLE_EQ(t.data_ptr<double>()[0], 1.5);
}

TEST(EigenConvert, FromVectorViewVec2f) {
    std::vector<Vec2f> pts{Vec2f(1, 2), Vec2f(3, 4)};
    auto t = zt::eigen::from_vector(pts);
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(1), 2);
    EXPECT_TRUE(t.is_contiguous());
}

// Vec2d is the over-aligned type in the set. Its stride must equal
// sizeof(Vec2d)/sizeof(double) regardless of whether the build targets AVX
// (which can inflate sizeof to 32). The conversion adapts automatically.
TEST(EigenConvert, FromVectorVec2dStrides) {
    std::vector<Vec2d> pts{Vec2d(1, 2), Vec2d(3, 4), Vec2d(5, 6)};
    auto t = zt::eigen::from_vector(pts);
    const int64_t expected_stride = sizeof(Vec2d) / sizeof(double);
    EXPECT_EQ(t.size(0), 3);
    EXPECT_EQ(t.size(1), 2);
    EXPECT_EQ(t.stride(0), expected_stride);
    EXPECT_EQ(t.stride(1), 1);
    EXPECT_EQ(t.is_contiguous(), expected_stride == 2);
    // Values are correct regardless of stride (read via to_vector round-trip).
    auto out = zt::eigen::to_vector<Vec2d>(t);
    ASSERT_EQ(out.size(), 3u);
    EXPECT_DOUBLE_EQ(out[0].x(), 1.0);
    EXPECT_DOUBLE_EQ(out[2].y(), 6.0);
}

TEST(EigenConvert, FromVectorEmpty) {
    std::vector<Vec3f> pts;
    auto t = zt::eigen::from_vector(pts);
    EXPECT_EQ(t.numel(), 0);
    EXPECT_EQ(t.size(0), 0);
}

// ===========================================================================
// from_vector — owning move
// ===========================================================================
TEST(EigenConvert, FromVectorOwningMove) {
    zt::Tensor t;
    {
        std::vector<Vec3d> pts{Vec3d(1, 2, 3), Vec3d(4, 5, 6)};
        t = zt::eigen::from_vector(std::move(pts));
    }  // original vector destroyed here; the Tensor owns the memory
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.scalar_type(), zt::kDouble);
    EXPECT_DOUBLE_EQ(t.data_ptr<double>()[3], 4.0);  // pts[1].x()
    auto out = zt::eigen::to_vector<Vec3d>(t);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_DOUBLE_EQ(out[1].z(), 6.0);
}

// ===========================================================================
// to_vector — deep copy out
// ===========================================================================
TEST(EigenConvert, ToVectorRoundTripVec3f) {
    std::vector<Vec3f> pts{Vec3f(10, 20, 30), Vec3f(40, 50, 60)};
    auto t = zt::eigen::from_vector(pts);
    auto out = zt::eigen::to_vector<Vec3f>(t);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_FLOAT_EQ(out[0].x(), 10.0f);
    EXPECT_FLOAT_EQ(out[0].z(), 30.0f);
    EXPECT_FLOAT_EQ(out[1].y(), 50.0f);
    // out is an independent copy: mutate it, the Tensor is unaffected.
    out[0] = Vec3f(0, 0, 0);
    EXPECT_FLOAT_EQ(t.data_ptr<float>()[0], 10.0f);
}

// A non-contiguous {N,3} Tensor exercises the contiguous() path in to_vector.
TEST(EigenConvert, ToVectorFromNonContiguous) {
    // {3,4} row-major, then transpose -> {4,3} non-contiguous.
    float raw[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    auto base = zt::from_blob(raw, {3, 4}, {4, 1}, zt::dtype(zt::kFloat));
    auto t = base.transpose();  // shape {4,3}, strides {1,4}
    ASSERT_FALSE(t.is_contiguous());

    auto out = zt::eigen::to_vector<Vec3f>(t);
    ASSERT_EQ(out.size(), 4u);
    // t row i == base column i == {raw[i], raw[i+4], raw[i+8]}.
    EXPECT_FLOAT_EQ(out[0].x(), 0.0f);
    EXPECT_FLOAT_EQ(out[0].y(), 4.0f);
    EXPECT_FLOAT_EQ(out[0].z(), 8.0f);
    EXPECT_FLOAT_EQ(out[3].x(), 3.0f);
    EXPECT_FLOAT_EQ(out[3].z(), 11.0f);
}

TEST(EigenConvert, ToVectorRejectsDtypeMismatch) {
    auto t = zt::zeros({2, 3}, zt::dtype(zt::kFloat));
    EXPECT_THROW(zt::eigen::to_vector<Vec3d>(t), std::runtime_error);
}

TEST(EigenConvert, ToVectorRejectsShapeMismatch) {
    auto t = zt::zeros({2, 4},
                       zt::dtype(zt::kFloat));  // 4 != Vec3f::RowsAtCompileTime
    EXPECT_THROW(zt::eigen::to_vector<Vec3f>(t), std::runtime_error);
}

// ===========================================================================
// from_matrix / to_matrix — single Eigen matrix <-> 2-D Tensor
// ===========================================================================
TEST(EigenConvert, FromMatrixFixedColMajor) {
    Matrix3d m;
    m << 1, 2, 3, 4, 5, 6, 7, 8, 9;
    auto t = zt::eigen::from_matrix(m);
    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.size(0), 3);
    EXPECT_EQ(t.size(1), 3);
    EXPECT_EQ(t.scalar_type(), zt::kDouble);
    // Eigen default storage is column-major: {rows,cols} strides {1,rows}.
    EXPECT_FALSE(t.is_contiguous());
    EXPECT_EQ(t.stride(0), 1);
    EXPECT_EQ(t.stride(1), 3);
    // Element [i,j] indexes the same value as m(i,j); t.data_ptr == m.data.
    EXPECT_EQ(static_cast<const void*>(t.data_ptr<double>()),
              static_cast<const void*>(m.data()));
    const double* d = t.data_ptr<double>();
    EXPECT_DOUBLE_EQ(d[0], m(0, 0));  // offset i + j*rows = 0
    EXPECT_DOUBLE_EQ(d[1], m(1, 0));  // offset 1
    EXPECT_DOUBLE_EQ(d[3], m(0, 1));  // offset 3
}

TEST(EigenConvert, FromMatrixRowMajorIsContiguous) {
    Eigen::Matrix<double, 3, 3, Eigen::RowMajor> m;
    m << 1, 2, 3, 4, 5, 6, 7, 8, 9;
    auto t = zt::eigen::from_matrix(m);
    EXPECT_EQ(t.size(0), 3);
    EXPECT_EQ(t.size(1), 3);
    EXPECT_TRUE(t.is_contiguous());
    EXPECT_EQ(t.stride(0), 3);
    EXPECT_EQ(t.stride(1), 1);
}

TEST(EigenConvert, FromMatrixDynamic) {
    MatrixXd m(2, 3);
    m << 1, 2, 3, 4, 5, 6;
    auto t = zt::eigen::from_matrix(m);
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(1), 3);
    EXPECT_EQ(t.scalar_type(), zt::kDouble);
    EXPECT_FALSE(t.is_contiguous());  // ColMajor
    EXPECT_EQ(static_cast<const void*>(t.data_ptr<double>()),
              static_cast<const void*>(m.data()));
}

TEST(EigenConvert, FromMatrixTranspose) {
    Matrix3d a;
    a << 1, 2, 3, 4, 5, 6, 7, 8, 9;
    auto t =
        zt::eigen::from_matrix(a.transpose());  // zero-copy of the transpose
    auto r = zt::eigen::to_matrix<Matrix3d>(t);
    EXPECT_TRUE(r.isApprox(a.transpose()));
}

TEST(EigenConvert, ToMatrixRoundTrip) {
    Matrix4f m;
    m << 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16;
    auto t = zt::eigen::from_matrix(m);
    auto r = zt::eigen::to_matrix<Matrix4f>(t);
    EXPECT_TRUE(r.isApprox(m));
}

TEST(EigenConvert, ToMatrixDynamicTarget) {
    auto t = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    auto m = zt::eigen::to_matrix<MatrixXf>(t);
    EXPECT_EQ(m.rows(), 2);
    EXPECT_EQ(m.cols(), 3);
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j) EXPECT_FLOAT_EQ(m(i, j), 1.0f);
}

TEST(EigenConvert, ToMatrixRejectsSizeMismatch) {
    auto t = zt::zeros({3, 3}, zt::dtype(zt::kDouble));
    EXPECT_THROW(zt::eigen::to_matrix<Matrix4d>(t), std::runtime_error);
}

TEST(EigenConvert, ToMatrixRejectsNonMatrix) {
    auto t = zt::zeros({2, 3, 4}, zt::dtype(zt::kFloat));  // 3-D, not 2-D
    EXPECT_THROW(zt::eigen::to_matrix<Matrix3f>(t), std::runtime_error);
}

// ===========================================================================
// from_vector / to_vector — std::vector<Matrix> batch <-> 3-D Tensor
// ===========================================================================
TEST(EigenConvert, FromVectorMatrixBatch) {
    std::vector<Matrix3d> ms(2);
    ms[0] << 1, 2, 3, 4, 5, 6, 7, 8, 9;
    ms[1] << 10, 11, 12, 13, 14, 15, 16, 17, 18;
    auto t = zt::eigen::from_vector(ms);
    EXPECT_EQ(t.dim(), 3);
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(1), 3);
    EXPECT_EQ(t.size(2), 3);
    EXPECT_EQ(t.scalar_type(), zt::kDouble);
    // ColMajor elements: {N,3,3} strides {9,1,3} -> non-contiguous.
    EXPECT_FALSE(t.is_contiguous());
    EXPECT_EQ(t.stride(0), 9);
    EXPECT_EQ(t.stride(1), 1);
    EXPECT_EQ(t.stride(2), 3);
    EXPECT_EQ(static_cast<const void*>(t.data_ptr<double>()),
              static_cast<const void*>(ms.data()));
    const double* d = t.data_ptr<double>();
    EXPECT_DOUBLE_EQ(d[0], 1.0);    // ms[0](0,0)
    EXPECT_DOUBLE_EQ(d[8], 9.0);    // ms[0](2,2)
    EXPECT_DOUBLE_EQ(d[9], 10.0);   // ms[1](0,0)
    EXPECT_DOUBLE_EQ(d[17], 18.0);  // ms[1](2,2)
}

TEST(EigenConvert, ToVectorMatrixBatchRoundTrip) {
    std::vector<Matrix3d> ms(2);
    ms[0] << 1, 2, 3, 4, 5, 6, 7, 8, 9;
    ms[1] << 9, 8, 7, 6, 5, 4, 3, 2, 1;
    auto t = zt::eigen::from_vector(ms);
    auto out = zt::eigen::to_vector<Matrix3d>(t);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_TRUE(out[0].isApprox(ms[0]));
    EXPECT_TRUE(out[1].isApprox(ms[1]));
}

TEST(EigenConvert, FromVectorMatrixBatch4f) {
    std::vector<Matrix4f> ms(1);
    ms[0] << 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16;
    auto t = zt::eigen::from_vector(ms);
    EXPECT_EQ(t.size(0), 1);
    EXPECT_EQ(t.size(1), 4);
    EXPECT_EQ(t.size(2), 4);
    EXPECT_EQ(t.scalar_type(), zt::kFloat);
    EXPECT_EQ(t.stride(0), 16);  // sizeof(Matrix4f)/sizeof(float)
}

TEST(EigenConvert, ToVectorMatrixRejectsShape) {
    // A 2-D tensor cannot hold matrix elements (to_vector<Matrix> expects 3-D).
    auto t = zt::zeros({4, 3}, zt::dtype(zt::kDouble));
    EXPECT_THROW(zt::eigen::to_vector<Matrix3d>(t), std::runtime_error);
}

// ===========================================================================
// Direct-access views: Block / strided Map / RowMajor batch element
// (the layouts where stride-mapping bugs are easiest to hide)
// ===========================================================================
TEST(EigenConvert, FromMatrixBlock) {
    // A fixed 2x2 block of a 4x4 ColMajor matrix: outerStride inherits the
    // parent's leading dimension (4), innerStride is 1 -> non-contiguous {2,2}
    // strides {1,4}.
    Matrix4d m;
    m << 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16;
    auto t = zt::eigen::from_matrix(m.block<2, 2>(1, 1));
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(1), 2);
    EXPECT_FALSE(t.is_contiguous());
    EXPECT_EQ(t.stride(0), 1);  // consecutive rows within a column
    EXPECT_EQ(t.stride(1), 4);  // column jump == parent leading dimension
    EXPECT_EQ(static_cast<const void*>(t.data_ptr<double>()),
              static_cast<const void*>(&m(1, 1)));
    // Block spans m rows {1,2}, cols {1,2}: values 6, 10, 7, 11.
    const double* d = t.data_ptr<double>();
    EXPECT_DOUBLE_EQ(d[0], 6.0);   // m(1,1)
    EXPECT_DOUBLE_EQ(d[1], 10.0);  // m(2,1)
    EXPECT_DOUBLE_EQ(d[4], 7.0);   // m(1,2)
    EXPECT_DOUBLE_EQ(d[5], 11.0);  // m(2,2)
}

TEST(EigenConvert, FromMatrixStridedMap) {
    // A Map with explicit non-unit strides (innerStride=2, outerStride=8):
    // element (i,j) lives at buffer[i*2 + j*8]. Exercises innerStride != 1.
    double raw[24] = {};
    raw[0] = 0;
    raw[2] = 1;
    raw[8] = 2;
    raw[10] = 3;
    Eigen::Map<Matrix2d, Eigen::Unaligned, Eigen::Stride<8, 2>> view(raw);
    auto t = zt::eigen::from_matrix(view);
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(1), 2);
    EXPECT_FALSE(t.is_contiguous());
    // ColMajor map: rowStride = innerStride = 2, colStride = outerStride = 8.
    EXPECT_EQ(t.stride(0), 2);
    EXPECT_EQ(t.stride(1), 8);
    EXPECT_EQ(static_cast<const void*>(t.data_ptr<double>()),
              static_cast<const void*>(raw));
    const double* d = t.data_ptr<double>();
    EXPECT_DOUBLE_EQ(d[0], 0.0);   // (0,0) = raw[0]
    EXPECT_DOUBLE_EQ(d[2], 1.0);   // (1,0) = raw[2]
    EXPECT_DOUBLE_EQ(d[8], 2.0);   // (0,1) = raw[8]
    EXPECT_DOUBLE_EQ(d[10], 3.0);  // (1,1) = raw[10]
    // to_matrix densifies the strided view into a plain Matrix2d.
    auto out = zt::eigen::to_matrix<Matrix2d>(t);
    EXPECT_DOUBLE_EQ(out(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(out(1, 0), 1.0);
    EXPECT_DOUBLE_EQ(out(0, 1), 2.0);
    EXPECT_DOUBLE_EQ(out(1, 1), 3.0);
}

TEST(EigenConvert, FromVectorRowMajorMatrixBatch) {
    // Row-major matrix elements pack densely: {N,3,3} strides {9,3,1} (row
    // stride == cols), unlike the default ColMajor batch {9,1,3}.
    using RowMajor3f = ::Eigen::Matrix<float, 3, 3, ::Eigen::RowMajor>;
    std::vector<RowMajor3f> ms(2);
    ms[0] << 1, 2, 3, 4, 5, 6, 7, 8, 9;
    ms[1] << 9, 8, 7, 6, 5, 4, 3, 2, 1;
    auto t = zt::eigen::from_vector(ms);
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(1), 3);
    EXPECT_EQ(t.size(2), 3);
    EXPECT_EQ(t.scalar_type(), zt::kFloat);
    EXPECT_TRUE(t.is_contiguous());  // row-major element, no padding
    EXPECT_EQ(t.stride(0), 9);
    EXPECT_EQ(t.stride(1), 3);  // RowMajor: row stride == cols
    EXPECT_EQ(t.stride(2), 1);
    const float* f = t.data_ptr<float>();
    EXPECT_FLOAT_EQ(f[0], 1.0F);  // ms[0](0,0)
    EXPECT_FLOAT_EQ(f[4], 5.0F);  // ms[0](1,1)
    EXPECT_FLOAT_EQ(f[9], 9.0F);  // ms[1](0,0)
    // Round-trips back into the same RowMajor element type.
    auto out = zt::eigen::to_vector<RowMajor3f>(t);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_TRUE(out[0].isApprox(ms[0]));
    EXPECT_TRUE(out[1].isApprox(ms[1]));
}

// ===========================================================================
// Device handling
// ===========================================================================
// to_vector / to_matrix read data_ptr() into host memory (memcpy / Eigen::Map);
// a device pointer would crash. They reject a CUDA tensor up front. from_blob
// tags the view's device without touching the GPU, so this runs GPU-less and
// in CPU-only builds alike.
TEST(EigenConvert, RejectsCudaTensor) {
    float buf[6] = {1, 2, 3, 4, 5, 6};
    auto cuda_t = zt::from_blob(
        buf, {2, 3}, zt::dtype(zt::kFloat).device(zt::Device(zt::kCUDA)));
    ASSERT_FALSE(cuda_t.is_cpu());
    EXPECT_THROW(zt::eigen::to_vector<Vec3f>(cuda_t), std::runtime_error);
    EXPECT_THROW(zt::eigen::to_matrix<Matrix3f>(cuda_t), std::runtime_error);
    // Sanity: the same data on CPU still converts fine.
    auto cpu_t = zt::from_blob(buf, {2, 3}, zt::dtype(zt::kFloat));
    EXPECT_NO_THROW(zt::eigen::to_vector<Vec3f>(cpu_t));
}
