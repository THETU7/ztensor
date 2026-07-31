// tests/test_tensor_creation.cpp
//
// Unit tests for tensor factories:
//   empty, zeros, ones, full, eye, arange, from_blob, *_like
//
// All factories return a contiguous CPU tensor by default.

#include <cstdint>
#include <vector>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/TensorOptions.h"

#include <gtest/gtest.h>

// ===========================================================================
// empty — uninitialized allocation
// ===========================================================================
TEST(TensorCreation, EmptyAllocatesCorrectShape) {
    auto t = zt::empty({3, 4}, zt::dtype(zt::kFloat));
    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.size(0), 3);
    EXPECT_EQ(t.size(1), 4);
    EXPECT_EQ(t.numel(), 12);
    EXPECT_EQ(t.scalar_type(), zt::kFloat);
    EXPECT_TRUE(t.is_contiguous());
    EXPECT_TRUE(t.device().is_cpu());
}

TEST(TensorCreation, EmptyWithOptions) {
    auto opts = zt::TensorOptions().dtype(zt::kInt);
    auto t = zt::empty({5}, opts);
    EXPECT_EQ(t.scalar_type(), zt::kInt);
    EXPECT_EQ(t.numel(), 5);
}

// ===========================================================================
// zeros
// ===========================================================================
TEST(TensorCreation, Zeros) {
    auto t = zt::zeros({4}, zt::dtype(zt::kInt));
    EXPECT_EQ(t.numel(), 4);
    EXPECT_EQ(t.scalar_type(), zt::kInt);
    for (int i = 0; i < 4; ++i) EXPECT_EQ(t.data_ptr<int32_t>()[i], 0);

    auto d = zt::zeros({2, 2}, zt::dtype(zt::kDouble));
    EXPECT_EQ(d.data_ptr<double>()[0], 0.0);
    EXPECT_EQ(d.data_ptr<double>()[3], 0.0);
}

TEST(TensorCreation, ZerosDefaultDtype) {
    auto t = zt::zeros({3});  // default dtype = Float
    EXPECT_EQ(t.scalar_type(), zt::kFloat);
    EXPECT_EQ(t.numel(), 3);
}

// ===========================================================================
// ones
// ===========================================================================
TEST(TensorCreation, Ones) {
    auto t = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(1), 3);
    EXPECT_EQ(t.numel(), 6);
    EXPECT_EQ(t.scalar_type(), zt::kFloat);
    EXPECT_TRUE(t.is_contiguous());
    EXPECT_TRUE(t.device().is_cpu());

    // Strides are row-major: {3, 1}.
    EXPECT_EQ(t.strides()[0], 3);
    EXPECT_EQ(t.strides()[1], 1);

    // All elements are 1.0f.
    for (int i = 0; i < 6; ++i) EXPECT_EQ(t.data_ptr<float>()[i], 1.0f);
}

TEST(TensorCreation, OnesVariousDtypes) {
    auto i32 = zt::ones({3}, zt::dtype(zt::kInt));
    EXPECT_EQ(i32.data_ptr<int32_t>()[0], 1);

    auto i64 = zt::ones({3}, zt::dtype(zt::kLong));
    EXPECT_EQ(i64.data_ptr<int64_t>()[0], 1);

    auto d = zt::ones({3}, zt::dtype(zt::kDouble));
    EXPECT_EQ(d.data_ptr<double>()[0], 1.0);
}

// ===========================================================================
// full
// ===========================================================================
TEST(TensorCreation, Full) {
    auto t = zt::full({2, 2}, zt::Scalar(7), zt::dtype(zt::kInt));
    EXPECT_EQ(t.numel(), 4);
    EXPECT_EQ(t.scalar_type(), zt::kInt);
    for (int i = 0; i < 4; ++i) EXPECT_EQ(t.data_ptr<int32_t>()[i], 7);
}

TEST(TensorCreation, FullFloat) {
    auto t = zt::full({3}, zt::Scalar(3.14), zt::dtype(zt::kFloat));
    EXPECT_EQ(t.scalar_type(), zt::kFloat);
    for (int i = 0; i < 3; ++i) EXPECT_FLOAT_EQ(t.data_ptr<float>()[i], 3.14f);
}

TEST(TensorCreation, FullScalarTypeMismatch) {
    // full with a double Scalar but Float dtype: value is cast.
    auto t = zt::full({2}, zt::Scalar(3.9), zt::dtype(zt::kInt));
    EXPECT_EQ(t.scalar_type(), zt::kInt);
    EXPECT_EQ(t.data_ptr<int32_t>()[0], 3);  // truncated
}

// ===========================================================================
// eye — identity matrix
// ===========================================================================
TEST(TensorCreation, Eye) {
    auto t = zt::eye(3, zt::dtype(zt::kDouble));
    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.size(0), 3);
    EXPECT_EQ(t.size(1), 3);
    const double* p = t.data_ptr<double>();
    EXPECT_EQ(p[0], 1.0);  // (0,0)
    EXPECT_EQ(p[1], 0.0);  // (0,1)
    EXPECT_EQ(p[4], 1.0);  // (1,1)
    EXPECT_EQ(p[8], 1.0);  // (2,2)
}

TEST(TensorCreation, EyeFloat) {
    auto t = zt::eye(4, zt::dtype(zt::kFloat));
    EXPECT_EQ(t.numel(), 16);
    const float* p = t.data_ptr<float>();
    int ones = 0;
    for (int i = 0; i < 16; ++i) {
        if (p[i] == 1.0f) ++ones;
    }
    EXPECT_EQ(ones, 4);  // exactly 4 ones on the diagonal
}

TEST(TensorCreation, EyeSize1) {
    auto t = zt::eye(1, zt::dtype(zt::kInt));
    EXPECT_EQ(t.numel(), 1);
    EXPECT_EQ(t.data_ptr<int32_t>()[0], 1);
}

// ===========================================================================
// arange
// ===========================================================================
TEST(TensorCreation, ArangeSingleArg) {
    auto t = zt::arange(5.0, zt::dtype(zt::kInt));  // single-arg = end
    EXPECT_EQ(t.numel(), 5);
    for (int i = 0; i < 5; ++i) EXPECT_EQ(t.data_ptr<int32_t>()[i], i);
}

TEST(TensorCreation, ArangeStartEnd) {
    auto t = zt::arange(2.0, 7.0, 1.0, zt::dtype(zt::kInt));
    EXPECT_EQ(t.numel(), 5);
    const auto* p = t.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 2);
    EXPECT_EQ(p[4], 6);
}

TEST(TensorCreation, ArangeStartEndStep) {
    auto t = zt::arange(0.0, 10.0, 2.0, zt::dtype(zt::kInt));
    EXPECT_EQ(t.numel(), 5);
    const auto* p = t.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 2);
    EXPECT_EQ(p[4], 8);
}

TEST(TensorCreation, ArangeFloat) {
    auto t = zt::arange(0.0, 1.0, 0.25, zt::dtype(zt::kFloat));
    EXPECT_EQ(t.numel(), 4);
    const auto* p = t.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0f);
    EXPECT_FLOAT_EQ(p[1], 0.25f);
    EXPECT_FLOAT_EQ(p[3], 0.75f);
}

TEST(TensorCreation, ArangeNegativeStep) {
    auto t = zt::arange(5.0, 0.0, -1.0, zt::dtype(zt::kInt));
    EXPECT_EQ(t.numel(), 5);
    const auto* p = t.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 5);
    EXPECT_EQ(p[4], 1);
}

TEST(TensorCreation, ArangeEmpty) {
    auto t = zt::arange(0.0, 0.0, 1.0, zt::dtype(zt::kInt));
    EXPECT_EQ(t.numel(), 0);
}

// ===========================================================================
// from_blob — wrap external memory
// ===========================================================================
TEST(TensorCreation, FromBlobDoesNotOwn) {
    std::vector<float> ext{10.f, 20.f, 30.f};
    auto t = zt::from_blob(ext.data(), {3}, zt::dtype(zt::kFloat));
    EXPECT_EQ(t.numel(), 3);
    EXPECT_EQ(t.data_ptr<float>()[1], 20.f);
}

TEST(TensorCreation, FromBlobWithStrides) {
    std::vector<int32_t> ext{0, 1, 2, 3, 4, 5};
    // Row-major 2x3 with strides {3, 1}.
    auto t = zt::from_blob(ext.data(), {2, 3}, {3, 1}, zt::dtype(zt::kInt));
    EXPECT_EQ(t.numel(), 6);
    EXPECT_EQ(t.data_ptr<int32_t>()[5], 5);
}

TEST(TensorCreation, FromBlobInt) {
    std::vector<int32_t> ext{100, 200, 300};
    auto t = zt::from_blob(ext.data(), {3}, zt::dtype(zt::kInt));
    EXPECT_EQ(t.numel(), 3);
    EXPECT_EQ(t.data_ptr<int32_t>()[0], 100);
    EXPECT_EQ(t.data_ptr<int32_t>()[2], 300);
}

TEST(TensorCreation, FromBlobDouble) {
    std::vector<double> ext{1.5, 2.5, 3.5};
    auto t = zt::from_blob(ext.data(), {3}, zt::dtype(zt::kDouble));
    EXPECT_EQ(t.data_ptr<double>()[0], 1.5);
}

// ===========================================================================
// *_like factories
// ===========================================================================
TEST(TensorCreation, EmptyLike) {
    auto ref = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    auto t = zt::empty_like(ref);
    EXPECT_EQ(t.dim(), ref.dim());
    EXPECT_EQ(t.sizes()[0], ref.sizes()[0]);
    EXPECT_EQ(t.sizes()[1], ref.sizes()[1]);
    EXPECT_EQ(t.scalar_type(), ref.scalar_type());
    EXPECT_EQ(t.device(), ref.device());
}

TEST(TensorCreation, ZerosLike) {
    auto ref = zt::full({3, 2}, zt::Scalar(5), zt::dtype(zt::kInt));
    auto t = zt::zeros_like(ref);
    EXPECT_EQ(t.numel(), 6);
    EXPECT_EQ(t.scalar_type(), zt::kInt);
    for (int i = 0; i < 6; ++i) EXPECT_EQ(t.data_ptr<int32_t>()[i], 0);
}

TEST(TensorCreation, OnesLike) {
    auto ref = zt::zeros({2}, zt::dtype(zt::kDouble));
    auto t = zt::ones_like(ref);
    EXPECT_EQ(t.numel(), 2);
    EXPECT_EQ(t.scalar_type(), zt::kDouble);
    for (int i = 0; i < 2; ++i) EXPECT_EQ(t.data_ptr<double>()[i], 1.0);
}

TEST(TensorCreation, FullLike) {
    auto ref = zt::zeros({2, 2}, zt::dtype(zt::kFloat));
    auto t = zt::full_like(ref, zt::Scalar(3.0));
    EXPECT_EQ(t.numel(), 4);
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(t.data_ptr<float>()[i], 3.0f);
}

TEST(TensorCreation, LikeWithDtypeOverride) {
    auto ref = zt::ones({3}, zt::dtype(zt::kFloat));
    auto t = zt::zeros_like(ref, zt::TensorOptions().dtype(zt::kInt));
    EXPECT_EQ(t.scalar_type(), zt::kInt);
    EXPECT_EQ(t.numel(), 3);
}

// ===========================================================================
// dtype() shorthand
// ===========================================================================
TEST(TensorCreation, DtypeShorthand) {
    auto t = zt::ones({3}, zt::dtype(zt::kDouble));
    EXPECT_EQ(t.scalar_type(), zt::kDouble);

    auto t2 = zt::zeros({3}, zt::dtype(zt::kByte));
    EXPECT_EQ(t2.scalar_type(), zt::kByte);
}

// ===========================================================================
// 0-D and 1-D edge cases
// ===========================================================================
TEST(TensorCreation, ZeroDimTensor) {
    auto t = zt::empty({}, zt::dtype(zt::kFloat));
    EXPECT_EQ(t.dim(), 0);
    EXPECT_EQ(t.numel(), 1);  // scalar tensor has 1 element
    EXPECT_TRUE(t.is_contiguous());
}

TEST(TensorCreation, ScalarTensorFromFull) {
    auto t = zt::full({}, zt::Scalar(42), zt::dtype(zt::kInt));
    EXPECT_EQ(t.dim(), 0);
    EXPECT_EQ(t.numel(), 1);
    EXPECT_EQ(t.item<int32_t>(), 42);
}

TEST(TensorCreation, OneDimTensor) {
    auto t = zt::ones({1}, zt::dtype(zt::kFloat));
    EXPECT_EQ(t.dim(), 1);
    EXPECT_EQ(t.size(0), 1);
    EXPECT_EQ(t.numel(), 1);
}

TEST(TensorCreation, HighDimTensor) {
    auto t = zt::zeros({2, 3, 4, 5}, zt::dtype(zt::kFloat));
    EXPECT_EQ(t.dim(), 4);
    EXPECT_EQ(t.size(0), 2);
    EXPECT_EQ(t.size(3), 5);
    EXPECT_EQ(t.numel(), 120);
}

// ── arange edge cases (PyTorch parity) ────────────────────────────────────
TEST(TensorCreation, ArangeStepZeroThrows) {
    EXPECT_THROW(zt::arange(0.0, 5.0, 0.0, zt::dtype(zt::kInt)),
                 std::runtime_error);
    EXPECT_THROW(zt::arange(0, 5, 0), std::runtime_error);
}

TEST(TensorCreation, ArangeNegativeValues) {
    // Descending ranges with a negative step; stop is exclusive.
    auto t1 = zt::arange(1.0, -1.0, -1.0, zt::dtype(zt::kInt));  // [1, 0]
    ASSERT_EQ(t1.numel(), 2);
    EXPECT_EQ(t1.data_ptr<int32_t>()[0], 1);
    EXPECT_EQ(t1.data_ptr<int32_t>()[1], 0);

    auto t2 = zt::arange(1.0, 0.0, -1.0, zt::dtype(zt::kInt));  // [1]
    ASSERT_EQ(t2.numel(), 1);
    EXPECT_EQ(t2.data_ptr<int32_t>()[0], 1);

    auto t3 = zt::arange(0.0, -5.0, -2.0, zt::dtype(zt::kInt));  // [0,-2,-4]
    ASSERT_EQ(t3.numel(), 3);
    EXPECT_EQ(t3.data_ptr<int32_t>()[0], 0);
    EXPECT_EQ(t3.data_ptr<int32_t>()[1], -2);
    EXPECT_EQ(t3.data_ptr<int32_t>()[2], -4);

    // Equal bounds -> empty.
    auto t4 = zt::arange(2.0, 2.0, 1.0, zt::dtype(zt::kInt));
    EXPECT_EQ(t4.numel(), 0);
}
