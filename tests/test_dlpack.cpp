// tests/test_dlpack.cpp
//
// Unit tests for DLPack interop (DESIGN §8.5.D):
//   ToDLPack / FromDLPack round-trip, dtype/device/shape preservation,
//   strided (transpose) views, deleter callback counting

#include <cstdint>
#include <cstring>

#include "ztensor/zt/dlpack.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"

#include <gtest/gtest.h>

// ── Round-trip: contiguous tensor ────────────────────────────────────────

TEST(DLPackTest, RoundTripContiguous) {
    auto orig = zt::arange(24, zt::TensorOptions().dtype(zt::kFloat));
    orig = orig.reshape({2, 3, 4});

    auto* dlmt = orig.ToDLPack();
    ASSERT_NE(dlmt, nullptr);
    EXPECT_EQ(dlmt->version.major, 1U);
    EXPECT_EQ(dlmt->dl_tensor.ndim, 3);

    auto back = zt::Tensor::FromDLPack(dlmt);

    EXPECT_EQ(back.dim(), orig.dim());
    EXPECT_EQ(back.size(0), orig.size(0));
    EXPECT_EQ(back.size(1), orig.size(1));
    EXPECT_EQ(back.size(2), orig.size(2));
    EXPECT_EQ(back.scalar_type(), orig.scalar_type());
    EXPECT_EQ(back.is_contiguous(), orig.is_contiguous());

    // Check data equality.
    auto diff = orig - back;
    auto abs_diff = diff.mul(diff).sum();
    EXPECT_FLOAT_EQ(abs_diff.item<float>(), 0.0F);
}

// ── dtype preservation ───────────────────────────────────────────────────

TEST(DLPackTest, DtypePreservation) {
    auto types = {zt::kFloat,
                  zt::kDouble,
                  zt::kLong,
                  zt::kInt,
                  zt::kByte,
                  zt::kChar,
                  zt::kBool,
                  zt::kHalf,
                  zt::kBFloat16};
    for (auto dt : types) {
        auto orig = zt::ones({3}, zt::TensorOptions().dtype(dt));
        auto* dlmt = orig.ToDLPack();
        auto back = zt::Tensor::FromDLPack(dlmt);
        EXPECT_EQ(back.scalar_type(), dt)
            << "dtype mismatch for " << zt::toString(dt);
    }
}

// ── shape preservation ───────────────────────────────────────────────────

TEST(DLPackTest, ShapePreservation) {
    auto orig = zt::ones({2, 4, 6, 8});
    auto* dlmt = orig.ToDLPack();
    auto back = zt::Tensor::FromDLPack(dlmt);

    EXPECT_EQ(back.dim(), 4);
    EXPECT_EQ(back.size(0), 2);
    EXPECT_EQ(back.size(1), 4);
    EXPECT_EQ(back.size(2), 6);
    EXPECT_EQ(back.size(3), 8);
}

// ── strided (transpose) view round-trip ──────────────────────────────────
// This is the key test: strides in DLPack are bytes, ztensor uses elements.

TEST(DLPackTest, StridedRoundTrip) {
    auto orig = zt::arange(12, zt::TensorOptions().dtype(zt::kFloat));
    orig = orig.reshape({3, 4});
    auto transposed = orig.transpose(0, 1);  // shape {4,3}, strides {1,4}
    EXPECT_FALSE(transposed.is_contiguous());

    auto* dlmt = transposed.ToDLPack();
    auto back = zt::Tensor::FromDLPack(dlmt);

    EXPECT_EQ(back.dim(), 2);
    EXPECT_EQ(back.size(0), 4);
    EXPECT_EQ(back.size(1), 3);
    EXPECT_FALSE(back.is_contiguous());

    // Strides should match (in elements).
    EXPECT_EQ(back.stride(0), transposed.stride(0));
    EXPECT_EQ(back.stride(1), transposed.stride(1));

    // Data should match.
    auto diff = transposed - back;
    auto abs_sum = diff.mul(diff).sum();
    EXPECT_FLOAT_EQ(abs_sum.item<float>(), 0.0F);
}

// ── deleter called exactly once ──────────────────────────────────────────

TEST(DLPackTest, DeleterCalledOnce) {
    auto orig = zt::ones({5});
    auto* dlmt = orig.ToDLPack();

    // Consume it: wrap in a Tensor which calls the DLPack deleter on Blob
    // destruction.
    {
        auto t = zt::Tensor::FromDLPack(dlmt);
        // t goes out of scope, Blob destroyed, DLPack deleter called.
    }
    // If we reach here without double-free, the test passes.
    SUCCEED();
}

// Stronger variant: install a COUNTING deleter on a foreign DLManagedTensor
// and assert it fires exactly once when the consuming zt::Tensor is destroyed.
// The deleter is invoked via the Blob wrapper ztensor builds in FromDLPack
// (Tensor.cpp:1575). This is the LichtFeld-style counted-deleter pattern.
TEST(DLPackTest, ForeignDeleterInvokedExactlyOnce) {
    static int deleter_calls;
    deleter_calls = 0;
    auto data = std::vector<float>(4, 1.0f);

    DLManagedTensorVersioned dlmt{};
    dlmt.version.major = 1;
    dlmt.version.minor = 0;
    dlmt.dl_tensor.data = data.data();
    dlmt.dl_tensor.device.device_type = kDLCPU;
    dlmt.dl_tensor.device.device_id = 0;
    dlmt.dl_tensor.ndim = 1;
    dlmt.dl_tensor.dtype.code = kDLFloat;
    dlmt.dl_tensor.dtype.bits = 32;
    dlmt.dl_tensor.dtype.lanes = 1;
    static int64_t shape[1] = {4};
    static int64_t strides[1] = {1};
    dlmt.dl_tensor.shape = shape;
    dlmt.dl_tensor.strides = strides;
    dlmt.dl_tensor.byte_offset = 0;
    dlmt.manager_ctx = nullptr;
    dlmt.deleter = [](DLManagedTensorVersioned* self) {
        ++deleter_calls;
        (void)self;
    };

    EXPECT_EQ(deleter_calls, 0);
    {
        auto t = zt::Tensor::FromDLPack(&dlmt);
        EXPECT_EQ(t.numel(), 4);
        EXPECT_EQ(deleter_calls, 0);  // still alive
    }
    // The consuming Tensor dropped -> the Blob deleter fired the DLPack deleter
    // exactly once.
    EXPECT_EQ(deleter_calls, 1);
}

// ── v0 compat round-trip ─────────────────────────────────────────────────

TEST(DLPackTest, V0Compat) {
    auto orig = zt::ones({3, 3});
    auto* dlmt_v1 = orig.ToDLPack();
    ASSERT_NE(dlmt_v1, nullptr);

    // Pretend it's v0 by casting the DLTensor portion.
    DLManagedTensor v0;
    v0.dl_tensor = dlmt_v1->dl_tensor;
    v0.manager_ctx = dlmt_v1->manager_ctx;
    v0.deleter = nullptr;  // We'll manage cleanup manually.

    auto back = zt::Tensor::FromDLPack(&v0);

    EXPECT_EQ(back.dim(), 2);
    EXPECT_EQ(back.size(0), 3);
    EXPECT_EQ(back.size(1), 3);
    EXPECT_EQ(back.scalar_type(), zt::kFloat);

    // Clean up the v1 wrapper manually.
    dlmt_v1->deleter(dlmt_v1);
}

// ── zero-dim tensor ──────────────────────────────────────────────────────

TEST(DLPackTest, ZeroDimTensor) {
    auto orig = zt::full({}, zt::Scalar(3.14), zt::TensorOptions());
    auto* dlmt = orig.ToDLPack();
    ASSERT_NE(dlmt, nullptr);
    EXPECT_EQ(dlmt->dl_tensor.ndim, 0);

    auto back = zt::Tensor::FromDLPack(dlmt);
    EXPECT_EQ(back.dim(), 0);
    EXPECT_EQ(back.numel(), 1);
    EXPECT_FLOAT_EQ(back.item<float>(), 3.14F);
}

// ── empty tensor ─────────────────────────────────────────────────────────

TEST(DLPackTest, EmptyTensor) {
    auto orig = zt::empty({0, 5});
    auto* dlmt = orig.ToDLPack();
    auto back = zt::Tensor::FromDLPack(dlmt);
    EXPECT_EQ(back.dim(), 2);
    EXPECT_EQ(back.size(0), 0);
    EXPECT_EQ(back.size(1), 5);
    EXPECT_EQ(back.numel(), 0);
}

// ── Double dtype round-trip ──────────────────────────────────────────────

TEST(DLPackTest, DoubleRoundTrip) {
    auto orig = zt::arange(5, zt::TensorOptions().dtype(zt::kDouble));
    auto* dlmt = orig.ToDLPack();
    auto back = zt::Tensor::FromDLPack(dlmt);
    EXPECT_EQ(back.scalar_type(), zt::kDouble);
    auto diff = orig - back;
    EXPECT_DOUBLE_EQ(diff.mul(diff).sum().item<double>(), 0.0);
}

// ── spec-level dtype codes (external ABI is load-bearing) ───────────────
// Consumers (NumPy/PyTorch/JAX) map code+bits to their own dtypes, so the
// emitted codes must match upstream dlpack.h exactly: kDLBfloat == 4U,
// kDLBool == 6U (NOT 4U — 4 is bfloat16, and kDLFloat/16 is float16).
TEST(DLPackTest, DtypeCodesMatchSpec) {
    auto bf16 = zt::ones({3}, zt::TensorOptions().dtype(zt::kBFloat16));
    auto* dlmt_bf16 = bf16.ToDLPack();
    EXPECT_EQ(dlmt_bf16->dl_tensor.dtype.code, kDLBfloat)
        << "BFloat16 must be exported as kDLBfloat (4), not kDLFloat/16";
    EXPECT_EQ(dlmt_bf16->dl_tensor.dtype.bits, 16);
    dlmt_bf16->deleter(dlmt_bf16);

    auto b = zt::ones({3}, zt::TensorOptions().dtype(zt::kBool));
    auto* dlmt_b = b.ToDLPack();
    EXPECT_EQ(dlmt_b->dl_tensor.dtype.code, kDLBool)
        << "Bool must be exported as kDLBool (6), not kDLBfloat (4)";
    EXPECT_EQ(dlmt_b->dl_tensor.dtype.bits, 8);
    dlmt_b->deleter(dlmt_b);

    // kDLBool/kDLBfloat are distinct codes from upstream.
    EXPECT_NE(kDLBool, kDLBfloat);
    EXPECT_EQ(kDLBfloat, 4U);
    EXPECT_EQ(kDLBool, 6U);
}

// ── import foreign structs using the spec dtype codes ───────────────────
TEST(DLPackTest, ImportSpecDtypeCodes) {
    auto check_import = [](uint8_t code, uint8_t bits, zt::ScalarType want) {
        int64_t shape[1] = {2};
        int64_t strides[1] = {1};
        float data[2] = {1.0F, 2.0F};
        DLManagedTensorVersioned dlmt{};
        dlmt.version.major = 1;
        dlmt.dl_tensor.data = data;
        dlmt.dl_tensor.device.device_type = kDLCPU;
        dlmt.dl_tensor.device.device_id = 0;
        dlmt.dl_tensor.ndim = 1;
        dlmt.dl_tensor.dtype.code = code;
        dlmt.dl_tensor.dtype.bits = bits;
        dlmt.dl_tensor.dtype.lanes = 1;
        dlmt.dl_tensor.shape = shape;
        dlmt.dl_tensor.strides = strides;
        dlmt.dl_tensor.byte_offset = 0;
        dlmt.deleter = [](DLManagedTensorVersioned* self) { (void)self; };
        auto t = zt::Tensor::FromDLPack(&dlmt);
        EXPECT_EQ(t.scalar_type(), want) << "code=" << static_cast<int>(code)
                                         << " bits=" << static_cast<int>(bits);
    };

    // A PyTorch/NumPy BF16 tensor (code 4 = kDLBfloat) must import as BFloat16,
    // and a bool tensor (code 6 = kDLBool) as Bool.
    check_import(4, 16, zt::kBFloat16);
    check_import(6, 8, zt::kBool);
}

// ── BFloat16/Half round-trip is not confused ────────────────────────────
TEST(DLPackTest, HalfVsBFloat16RoundTrip) {
    auto h = zt::ones({4}, zt::TensorOptions().dtype(zt::kHalf));
    auto* dlmt_h = h.ToDLPack();
    EXPECT_EQ(dlmt_h->dl_tensor.dtype.code, kDLFloat);
    EXPECT_EQ(dlmt_h->dl_tensor.dtype.bits, 16);
    auto back_h = zt::Tensor::FromDLPack(dlmt_h);
    EXPECT_EQ(back_h.scalar_type(), zt::kHalf);

    auto b = zt::ones({4}, zt::TensorOptions().dtype(zt::kBFloat16));
    auto* dlmt_b = b.ToDLPack();
    EXPECT_EQ(dlmt_b->dl_tensor.dtype.code, kDLBfloat);
    auto back_b = zt::Tensor::FromDLPack(dlmt_b);
    EXPECT_EQ(back_b.scalar_type(), zt::kBFloat16);
}

// ── Int64 dtype round-trip ───────────────────────────────────────────────

TEST(DLPackTest, Int64RoundTrip) {
    auto orig = zt::arange(7, zt::TensorOptions().dtype(zt::kLong));
    auto* dlmt = orig.ToDLPack();
    auto back = zt::Tensor::FromDLPack(dlmt);
    EXPECT_EQ(back.scalar_type(), zt::kLong);
    auto eq = orig.eq(back);
    int64_t count = 0;
    auto* d = eq.data_ptr<bool>();
    for (int64_t i = 0; i < eq.numel(); ++i) {
        if (d[i]) ++count;
    }
    EXPECT_EQ(count, orig.numel());
}
