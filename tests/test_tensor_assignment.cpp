// tests/test_tensor_assignment.cpp
//
// Unit tests for tensor assignment semantics:
//   - Shallow lvalue assignment (a = b shares Blob, matches PyTorch/NumPy)
//   - Move assignment
//   - Rvalue assignment (deep copy) via ref-qualified operator=

#include <cstdint>

#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ===========================================================================
// Lvalue assignment — shallow copy (shares Blob)
// ===========================================================================
TEST(TensorAssignment, ShallowOnLvalue) {
    auto x = zt::ones({2}, zt::dtype(zt::kInt));
    zt::Tensor y;
    y = x;  // shallow: shares Blob
    EXPECT_EQ(y.data_ptr<int32_t>(), x.data_ptr<int32_t>());
    EXPECT_EQ(y.scalar_type(), x.scalar_type());

    // Mutate y -> visible in x.
    y.data_ptr<int32_t>()[0] = 99;
    EXPECT_EQ(x.data_ptr<int32_t>()[0], 99);
}

TEST(TensorAssignment, ShallowChained) {
    auto a = zt::ones({3}, zt::dtype(zt::kFloat));
    zt::Tensor b;
    zt::Tensor c;
    b = a;
    c = b;
    EXPECT_EQ(c.data_ptr<float>(), a.data_ptr<float>());
    c.data_ptr<float>()[0] = 7.0f;
    EXPECT_EQ(a.data_ptr<float>()[0], 7.0f);
}

// ===========================================================================
// Move assignment
// ===========================================================================
TEST(TensorAssignment, MoveAssignment) {
    auto a = zt::full({3}, zt::Scalar(5), zt::dtype(zt::kInt));
    const void* orig_ptr = a.data_ptr<int32_t>();
    zt::Tensor b;
    b = std::move(a);
    EXPECT_EQ(b.data_ptr<int32_t>(), orig_ptr);
    EXPECT_EQ(b.scalar_type(), zt::kInt);
    EXPECT_EQ(b.data_ptr<int32_t>()[0], 5);
}

// ===========================================================================
// Rvalue assignment — deep copy (ref-qualified operator=(Tensor)&&)
// ===========================================================================
TEST(TensorAssignment, RvalueDeepCopy) {
    auto a = zt::zeros({3}, zt::dtype(zt::kInt));
    auto b = zt::full({3}, zt::Scalar(7), zt::dtype(zt::kInt));
    // a = std::move(b) invokes operator=(Tensor)&& -> deep copy of b's data
    // into a's buffer.
    a = std::move(b);
    EXPECT_EQ(a.data_ptr<int32_t>()[0], 7);
}

// ===========================================================================
// Copy constructor — shallow
// ===========================================================================
TEST(TensorAssignment, CopyConstructorIsShallow) {
    auto a = zt::ones({4}, zt::dtype(zt::kFloat));
    zt::Tensor b(a);  // copy ctor -> shallow
    EXPECT_EQ(b.data_ptr<float>(), a.data_ptr<float>());
}

TEST(TensorAssignment, MoveConstructor) {
    auto a = zt::ones({4}, zt::dtype(zt::kFloat));
    const void* ptr = a.data_ptr<float>();
    zt::Tensor b(std::move(a));
    EXPECT_EQ(b.data_ptr<float>(), ptr);
}

// ===========================================================================
// Default-constructed tensor
// ===========================================================================
TEST(TensorAssignment, DefaultTensorProperties) {
    zt::Tensor t;
    EXPECT_FALSE(t.defined());
    EXPECT_EQ(t.dim(), 1);         // shape_ = {0}
    EXPECT_EQ(t.size(0), 0);
    EXPECT_EQ(t.numel(), 0);
    EXPECT_EQ(t.scalar_type(), zt::kUndefined);
}
