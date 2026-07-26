// tests/test_tensor_copy.cpp
//
// Unit tests for tensor copy / conversion operations:
//   clone  — independent deep copy
//   copy_  — deep copy into existing tensor (dtype + device cast support)
//   to()   — dtype / device conversion returning a new tensor

#include <cstdint>
#include <vector>

#include "ztensor/zt/Device.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ===========================================================================
// clone — independent deep copy
// ===========================================================================
TEST(TensorCopy, CloneIsIndependent) {
    auto a = zt::full({3}, zt::Scalar(1), zt::dtype(zt::kInt));
    auto b = a.clone();
    EXPECT_EQ(b.scalar_type(), a.scalar_type());
    EXPECT_EQ(b.numel(), a.numel());
    EXPECT_NE(b.data_ptr<int32_t>(), a.data_ptr<int32_t>());  // different buffers

    b.data_ptr<int32_t>()[0] = 99;
    EXPECT_EQ(a.data_ptr<int32_t>()[0], 1);   // a unchanged
    EXPECT_EQ(b.data_ptr<int32_t>()[0], 99);  // b mutated
}

TEST(TensorCopy, ClonePreservesContiguity) {
    auto a = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    auto b = a.clone();
    EXPECT_TRUE(b.is_contiguous());

    // Clone of a non-contiguous tensor produces a contiguous result.
    auto tr = a.transpose();
    ASSERT_FALSE(tr.is_contiguous());
    auto c = tr.clone();
    EXPECT_TRUE(c.is_contiguous());
    // Data is correct.
    const float* cp = c.data_ptr<float>();
    EXPECT_EQ(cp[0], 1.0f);  // tr(0,0) = a(0,0)
    EXPECT_EQ(cp[1], 1.0f);  // tr(1,0) = a(0,1)
}

TEST(TensorCopy, ClonePreservesDtype) {
    auto a = zt::ones({3}, zt::dtype(zt::kDouble));
    auto b = a.clone();
    EXPECT_EQ(b.scalar_type(), zt::kDouble);

    auto c = zt::ones({3}, zt::dtype(zt::kLong));
    auto d = c.clone();
    EXPECT_EQ(d.scalar_type(), zt::kLong);
}

// ===========================================================================
// copy_ — deep copy into existing tensor (in-place copy)
// ===========================================================================
TEST(TensorCopy, CopySameDtypeSameShape) {
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt));  // [0,1,2,3]
    auto dst = zt::empty({4}, zt::dtype(zt::kInt));
    dst.copy_(src);
    for (int i = 0; i < 4; ++i) EXPECT_EQ(dst.data_ptr<int32_t>()[i], i);
}

TEST(TensorCopy, CopyWithCastIntToFloat) {
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt));
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat));
    dst.copy_(src);
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(dst.data_ptr<float>()[i], static_cast<float>(i));
}

TEST(TensorCopy, CopyWithCastFloatToInt) {
    auto src = zt::full({3}, zt::Scalar(3.7), zt::dtype(zt::kFloat));
    auto dst = zt::empty({3}, zt::dtype(zt::kInt));
    dst.copy_(src);
    // Float-to-int truncates.
    EXPECT_EQ(dst.data_ptr<int32_t>()[0], 3);
}

TEST(TensorCopy, CopyWithCastLongToInt) {
    auto src = zt::full({2}, zt::Scalar(static_cast<int64_t>(42)),
                        zt::dtype(zt::kLong));
    auto dst = zt::empty({2}, zt::dtype(zt::kInt));
    dst.copy_(src);
    EXPECT_EQ(dst.data_ptr<int32_t>()[0], 42);
}

TEST(TensorCopy, CopyWithCastDoubleToFloat) {
    auto src = zt::full({2}, zt::Scalar(1.23456789), zt::dtype(zt::kDouble));
    auto dst = zt::empty({2}, zt::dtype(zt::kFloat));
    dst.copy_(src);
    EXPECT_NEAR(dst.data_ptr<float>()[0], 1.23456789f, 1e-7f);
}

// ===========================================================================
// to() — dtype/device conversion returning a new tensor
// ===========================================================================
TEST(TensorCopy, ToChangesDtype) {
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt));
    auto f = src.to(zt::kFloat);
    EXPECT_EQ(f.scalar_type(), zt::kFloat);
    EXPECT_EQ(src.scalar_type(), zt::kInt);  // original unchanged
    EXPECT_EQ(f.data_ptr<float>()[2], 2.0f);
}

TEST(TensorCopy, ToSameDtypeReturnsViewWhenCopyFalse) {
    auto src = zt::ones({3, 4}, zt::dtype(zt::kFloat));
    auto same = src.to(zt::kFloat);
    EXPECT_EQ(same.data_ptr<float>(), src.data_ptr<float>());  // same pointer
}

TEST(TensorCopy, ToSameDtypeWithCopyTrue) {
    auto src = zt::ones({3}, zt::dtype(zt::kFloat));
    auto same = src.to(zt::kFloat, /*copy=*/true);
    EXPECT_EQ(same.scalar_type(), zt::kFloat);
    EXPECT_NE(same.data_ptr<float>(), src.data_ptr<float>());  // forced copy
}

TEST(TensorCopy, ToFloatToDouble) {
    // float -> double: float precision is preserved (not exact double).
    auto src = zt::full({2}, zt::Scalar(3.14f), zt::dtype(zt::kFloat));
    auto d = src.to(zt::kDouble);
    EXPECT_EQ(d.scalar_type(), zt::kDouble);
    EXPECT_NEAR(d.data_ptr<double>()[0], 3.14, 1e-6);
}

TEST(TensorCopy, ToIntToBool) {
    auto src = zt::full({3}, zt::Scalar(0), zt::dtype(zt::kInt));
    src.data_ptr<int32_t>()[1] = 1;
    auto b = src.to(zt::kBool);
    EXPECT_EQ(b.scalar_type(), zt::kBool);
    EXPECT_FALSE(b.data_ptr<bool>()[0]);
    EXPECT_TRUE(b.data_ptr<bool>()[1]);
    EXPECT_FALSE(b.data_ptr<bool>()[2]);
}

// ===========================================================================
// to() — device move (cpu is the only non-CUDA device)
// ===========================================================================
TEST(TensorCopy, ToCpuNoOp) {
    auto src = zt::ones({4}, zt::dtype(zt::kFloat));
    ASSERT_TRUE(src.is_cpu());
    auto same = src.to(zt::Device(zt::kCPU));
    EXPECT_TRUE(same.is_cpu());
    EXPECT_EQ(same.data_ptr<float>(), src.data_ptr<float>());
}

// ===========================================================================
// nbytes / element_size consistency
// ===========================================================================
TEST(TensorCopy, NbytesConsistent) {
    auto f = zt::ones({3, 4}, zt::dtype(zt::kFloat));
    EXPECT_EQ(f.element_size(), 4u);
    EXPECT_EQ(f.nbytes(), 12u * 4u);

    auto d = zt::ones({3, 4}, zt::dtype(zt::kDouble));
    EXPECT_EQ(d.nbytes(), 12u * 8u);
}
