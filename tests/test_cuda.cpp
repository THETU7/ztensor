// tests/test_cuda.cpp
//
// Unit tests for the CUDA backend (phase 4 + phase 5). All tests are wrapped in
// #ifdef BUILD_CUDA_MODULE and are compiled into the same executable.
//
// Coverage:
//   Device transfer (to/from CUDA), factories on CUDA, arithmetic on CUDA,
//   comparisons, fill/zero, copy with cast (on-device + cross-device),
//   non-contiguous arithmetic, reductions (full + per-axis, small int fallback),
//   shape ops zero-copy, acceptance test,
//   CUDA indexing (basic int+slice, advanced tensor, broadcast, boolean mask,
//     index_put_ tensor + bool),
//   CUDA Half/BFloat16 (arithmetic, fill+sum, reduction, copy with cast).

#ifdef BUILD_CUDA_MODULE

#include <cstdint>
#include <vector>

#include "ztensor/zt/BFloat16.h"
#include "ztensor/zt/Device.h"
#include "ztensor/zt/Half.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/TensorKey.h"

#include <gtest/gtest.h>

// ===========================================================================
// Device transfer: to() / cuda() / cpu() round-trip
// ===========================================================================
TEST(CudaBackend, DeviceAndTransfer) {
    auto a = zt::ones({4, 4}, zt::dtype(zt::kFloat));
    ASSERT_TRUE(a.is_cpu());

    auto g = a.cuda();
    ASSERT_TRUE(g.is_cuda());
    EXPECT_EQ(g.device().string(), "cuda");
    EXPECT_EQ(g.numel(), 16);
    EXPECT_TRUE(g.is_contiguous());

    // Round-trip through cpu().
    auto back = g.cpu();
    ASSERT_TRUE(back.is_cpu());
    EXPECT_EQ(back.data_ptr<float>()[0], 1.0f);
    EXPECT_EQ(back.data_ptr<float>()[15], 1.0f);

    // to(device) round-trip with non-trivial values.
    auto rng = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat));
    auto grng = rng.to(zt::Device("cuda:0"));
    ASSERT_TRUE(grng.is_cuda());
    auto back2 = grng.to(zt::Device(zt::kCPU));
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(back2.data_ptr<float>()[i], static_cast<float>(i));
    }
}

// ===========================================================================
// Factories on CUDA
// ===========================================================================
TEST(CudaBackend, Factories) {
    const auto cuda_opts =
        zt::TensorOptions().device(zt::Device("cuda:0"));

    auto ones = zt::ones({2, 3}, cuda_opts);
    EXPECT_TRUE(ones.is_cuda());
    EXPECT_EQ(ones.scalar_type(), zt::kFloat);
    auto host = ones.cpu();
    for (int i = 0; i < 6; ++i) EXPECT_EQ(host.data_ptr<float>()[i], 1.0f);

    auto zeros = zt::zeros({4}, cuda_opts);
    EXPECT_TRUE(zeros.is_cuda());
    EXPECT_EQ(zeros.cpu().data_ptr<float>()[0], 0.0f);

    auto full = zt::full({2, 2}, zt::Scalar(7), cuda_opts);
    EXPECT_EQ(full.cpu().data_ptr<float>()[0], 7.0f);
    EXPECT_EQ(full.cpu().data_ptr<float>()[3], 7.0f);

    auto eye = zt::eye(3, cuda_opts);
    auto eh = eye.cpu();
    EXPECT_EQ(eh.data_ptr<float>()[0], 1.0f);
    EXPECT_EQ(eh.data_ptr<float>()[1], 0.0f);
    EXPECT_EQ(eh.data_ptr<float>()[4], 1.0f);
    EXPECT_EQ(eh.data_ptr<float>()[8], 1.0f);
}

// ===========================================================================
// Arithmetic on CUDA
// ===========================================================================
TEST(CudaBackend, Arithmetic) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    auto b = zt::full({2, 3}, zt::Scalar(10), zt::dtype(zt::kInt))
                 .to(zt::Device("cuda:0"));

    // Add.
    {
        auto r = (a + b).cpu();
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 10);
        EXPECT_EQ(p[5], 15);
    }
    // Mul.
    {
        auto r = (a * b).cpu();
        EXPECT_EQ(r.data_ptr<int32_t>()[5], 50);
    }
    // Neg.
    {
        auto r = (-a).cpu();
        EXPECT_EQ(r.data_ptr<int32_t>()[5], -5);
    }
    // Broadcasting.
    {
        auto row = zt::full({3}, zt::Scalar(100), zt::dtype(zt::kInt)).cuda();
        auto r = (a + row).cpu();
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 100);
        EXPECT_EQ(p[5], 105);
    }
    // True division int/int -> Float.
    {
        std::vector<int32_t> dvals{2, 4, 8};
        auto den_cpu = zt::from_blob(dvals.data(), {3}, zt::dtype(zt::kInt));
        auto num = zt::full({3}, zt::Scalar(8), zt::dtype(zt::kInt)).cuda();
        auto den = den_cpu.cuda();
        auto r = (num / den).cpu();
        EXPECT_EQ(r.scalar_type(), zt::kFloat);
        EXPECT_EQ(r.data_ptr<float>()[0], 4.0f);
        EXPECT_EQ(r.data_ptr<float>()[2], 1.0f);
    }
}

// ===========================================================================
// Comparisons on CUDA
// ===========================================================================
TEST(CudaBackend, Comparisons) {
    auto c = zt::arange(1.0, 7.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    auto msk = (c > 3).cpu();
    EXPECT_EQ(msk.scalar_type(), zt::kBool);
    const auto* p = msk.data_ptr<bool>();
    EXPECT_FALSE(p[2]);
    EXPECT_TRUE(p[3]);
    EXPECT_TRUE(p[5]);
}

// ===========================================================================
// Fill and zero on CUDA
// ===========================================================================
TEST(CudaBackend, FillAndZero) {
    auto m = zt::zeros({2, 3}, zt::dtype(zt::kFloat)).cuda();
    m.fill_(7.0);
    auto host = m.cpu();
    for (int i = 0; i < 6; ++i) EXPECT_EQ(host.data_ptr<float>()[i], 7.0f);

    m.zero_();
    auto host2 = m.cpu();
    for (int i = 0; i < 6; ++i) EXPECT_EQ(host2.data_ptr<float>()[i], 0.0f);
}

// ===========================================================================
// Copy with cast on CUDA
// ===========================================================================
TEST(CudaBackend, CopyWithCastOnDevice) {
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt)).cuda();
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat)).cuda();
    dst.copy_(src);
    ASSERT_TRUE(dst.is_cuda());
    auto host = dst.cpu();
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(host.data_ptr<float>()[i], static_cast<float>(i));
    }
}

TEST(CudaBackend, CopyCrossDeviceWithCast) {
    // CPU src (int) -> CUDA dst (float).
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt));
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat)).cuda();
    dst.copy_(src);
    ASSERT_TRUE(dst.is_cuda());
    auto host = dst.cpu();
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(host.data_ptr<float>()[i], static_cast<float>(i));
    }

    // CUDA src (float) -> CPU dst (int).
    auto src2 = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat)).cuda();
    auto dst2 = zt::empty({4}, zt::dtype(zt::kInt));
    dst2.copy_(src2);
    ASSERT_TRUE(dst2.is_cpu());
    for (int i = 0; i < 4; ++i) EXPECT_EQ(dst2.data_ptr<int32_t>()[i], i);
}

// ===========================================================================
// Non-contiguous arithmetic on CUDA
// ===========================================================================
TEST(CudaBackend, NonContiguousArithmetic) {
    auto m = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    auto mt = m.transpose();
    ASSERT_FALSE(mt.is_contiguous());
    auto mt2 = (mt + mt).cpu();
    const auto* p = mt2.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[1], 6);
    EXPECT_EQ(p[2], 2);
    EXPECT_EQ(p[5], 10);
}

// ===========================================================================
// Reductions on CUDA
// ===========================================================================
TEST(CudaBackend, Reductions) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));

    EXPECT_EQ(a.sum().cpu().item<int32_t>(), 15);
    EXPECT_EQ(a.min().cpu().item<int32_t>(), 0);
    EXPECT_EQ(a.max().cpu().item<int32_t>(), 5);

    {
        auto m = a.mean().cpu();
        EXPECT_EQ(m.scalar_type(), zt::kFloat);
        EXPECT_FLOAT_EQ(m.item<float>(), 2.5f);
    }
    {
        auto s0 = a.sum(0).cpu();
        const auto* p = s0.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 3);
        EXPECT_EQ(p[1], 5);
        EXPECT_EQ(p[2], 7);
    }
    {
        auto m1 = a.mean(1).cpu();
        EXPECT_EQ(m1.scalar_type(), zt::kFloat);
        const auto* p = m1.data_ptr<float>();
        EXPECT_FLOAT_EQ(p[0], 1.0f);
        EXPECT_FLOAT_EQ(p[1], 4.0f);
    }
}

TEST(CudaBackend, SmallIntReduction) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kShort))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    EXPECT_EQ(a.sum().cpu().item<int16_t>(), 15);
    EXPECT_EQ(a.max().cpu().item<int16_t>(), 5);
    EXPECT_EQ(a.min().cpu().item<int16_t>(), 0);
}

// ===========================================================================
// Shape ops on CUDA (zero-copy)
// ===========================================================================
TEST(CudaBackend, ShapeOpsAreZeroCopyOnGPU) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).cuda();
    auto v = a.view({2, 3});
    EXPECT_TRUE(v.is_cuda());
    EXPECT_EQ(v.data_ptr<float>(), a.data_ptr<float>());

    auto tr = v.transpose();
    EXPECT_TRUE(tr.is_cuda());
    EXPECT_FALSE(tr.is_contiguous());

    auto c = tr.contiguous();
    EXPECT_TRUE(c.is_cuda());
    EXPECT_TRUE(c.is_contiguous());
}

// ===========================================================================
// Phase-4 acceptance
// ===========================================================================
TEST(CudaAcceptance, Phase4OnesAddOnesSum) {
    const auto total = zt::ones({4, 4}, zt::dtype(zt::kFloat))
                           .to(zt::Device("cuda:0"))
                           .add(zt::ones({4, 4}, zt::dtype(zt::kFloat))
                                    .to(zt::Device("cuda:0")))
                           .sum();
    ASSERT_TRUE(total.is_cuda());
    EXPECT_EQ(total.dim(), 0);
    EXPECT_FLOAT_EQ(total.cpu().item<float>(), 32.0f);
}

// ===========================================================================
// Phase-5: CUDA indexing
// ===========================================================================
TEST(CudaIndex, BasicIntSlice) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));

    {
        auto r = a[1].cpu();
        EXPECT_EQ(r.dim(), 1);
        const auto* p = r.data_ptr<int32_t>();
        EXPECT_EQ(p[0], 3);
        EXPECT_EQ(p[2], 5);
    }
    {
        auto r = a[-1].cpu();
        EXPECT_EQ(r.data_ptr<int32_t>()[0], 3);
    }
    {
        auto r = a.index({zt::Index(1), zt::Slice(0, 2)}).contiguous().cpu();
        EXPECT_EQ(r.size(0), 2);
        EXPECT_EQ(r.data_ptr<int32_t>()[0], 3);
        EXPECT_EQ(r.data_ptr<int32_t>()[1], 4);
    }
}

TEST(CudaIndex, AdvancedInt64Tensor) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    std::vector<int64_t> vals{1, 0, 1};
    auto idx = zt::from_blob(vals.data(), {3}, zt::dtype(zt::kLong)).cuda();
    auto r = a.index({zt::TensorKey::Tensor(idx)}).cpu();
    EXPECT_EQ(r.size(0), 3);
    EXPECT_EQ(r.size(1), 3);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 3);
    EXPECT_EQ(p[5], 2);
}

TEST(CudaIndex, AdvancedBroadcastTwoTensors) {
    auto m = zt::arange(0.0, 9.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({3, 3})
                 .to(zt::Device("cuda:0"));
    std::vector<int64_t> rows{0, 1};
    std::vector<int64_t> cols{0, 1, 2};
    auto ridx = zt::from_blob(rows.data(), {2, 1}, zt::dtype(zt::kLong)).cuda();
    auto cidx = zt::from_blob(cols.data(), {1, 3}, zt::dtype(zt::kLong)).cuda();
    auto r = m.index({zt::TensorKey::Tensor(ridx), zt::TensorKey::Tensor(cidx)})
                 .cpu();
    EXPECT_EQ(r.size(0), 2);
    EXPECT_EQ(r.size(1), 3);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[2], 2);
    EXPECT_EQ(p[3], 3);
    EXPECT_EQ(p[5], 5);
}

TEST(CudaIndex, BooleanMask) {
    auto v = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .to(zt::Device("cuda:0"));
    auto mask = (v > 2).cpu();
    auto mask_d = mask.to(zt::Device("cuda:0"));
    auto r = v.index({zt::TensorKey::Tensor(mask_d)}).cpu();
    EXPECT_EQ(r.numel(), 3);
    EXPECT_EQ(r.data_ptr<int32_t>()[0], 3);
    EXPECT_EQ(r.data_ptr<int32_t>()[1], 4);
    EXPECT_EQ(r.data_ptr<int32_t>()[2], 5);
}

TEST(CudaIndex, PutTensorAdvanced) {
    auto b = zt::zeros({4}, zt::dtype(zt::kInt)).to(zt::Device("cuda:0"));
    std::vector<int64_t> sel{0, 2};
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong)).cuda();
    auto vals = zt::full({2}, zt::Scalar(9), zt::dtype(zt::kInt))
                    .to(zt::Device("cuda:0"));
    b.index_put_({zt::TensorKey::Tensor(idx)}, vals);
    auto h = b.cpu();
    const auto* p = h.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 9);
    EXPECT_EQ(p[2], 9);
    EXPECT_EQ(p[1], 0);
    EXPECT_EQ(p[3], 0);
}

TEST(CudaIndex, PutBoolMask) {
    auto b = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).to(zt::Device("cuda:0"));
    auto mask = (b > 3).cpu();
    auto mask_d = mask.to(zt::Device("cuda:0"));
    b.index_put_({zt::TensorKey::Tensor(mask_d)}, zt::Scalar(0));
    auto h = b.cpu();
    const auto* p = h.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 0);
    EXPECT_EQ(p[3], 3);
    EXPECT_EQ(p[4], 0);
    EXPECT_EQ(p[5], 0);
}

// ===========================================================================
// Phase-5: CUDA Half and BFloat16
// ===========================================================================
TEST(CudaHalf, Arithmetic) {
    auto a = zt::ones({4}, zt::dtype(zt::kHalf)).cuda();
    auto b = zt::ones({4}, zt::dtype(zt::kHalf)).cuda();
    auto c = (a + b).cpu();
    EXPECT_EQ(c.scalar_type(), zt::kHalf);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(c.data_ptr<zt::Half>()[i]), 2.0F);
    }
}

TEST(CudaHalf, FillAndSum) {
    auto t = zt::full({2, 3}, zt::Scalar(zt::Half(2.0F)), zt::dtype(zt::kHalf))
                 .cuda();
    auto s = t.sum().cpu();
    EXPECT_EQ(s.scalar_type(), zt::kHalf);
    EXPECT_FLOAT_EQ(static_cast<float>(s.item<zt::Half>()), 12.0F);
}

TEST(CudaHalf, Reduction) {
    auto a = zt::full({3, 4}, zt::Scalar(zt::Half(1.5F)), zt::dtype(zt::kHalf))
                 .cuda();
    EXPECT_FLOAT_EQ(static_cast<float>(a.min().cpu().item<zt::Half>()), 1.5F);
    EXPECT_FLOAT_EQ(static_cast<float>(a.max().cpu().item<zt::Half>()), 1.5F);
}

TEST(CudaHalf, CopyWithCast) {
    auto src = zt::full({4}, zt::Scalar(zt::Half(3.5F)), zt::dtype(zt::kHalf))
                   .cuda();
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat));
    dst.copy_(src);
    ASSERT_TRUE(dst.is_cpu());
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dst.data_ptr<float>()[i], 3.5F);
    }
}

TEST(CudaBFloat16, Arithmetic) {
    auto a = zt::ones({4}, zt::dtype(zt::kBFloat16)).cuda();
    auto b = zt::ones({4}, zt::dtype(zt::kBFloat16)).cuda();
    auto c = (a + b).cpu();
    EXPECT_EQ(c.scalar_type(), zt::kBFloat16);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(static_cast<float>(c.data_ptr<zt::BFloat16>()[i]), 2.0F);
    }
}

TEST(CudaBFloat16, FillAndSum) {
    auto t = zt::full({2, 3}, zt::Scalar(zt::BFloat16(3.0F)),
                      zt::dtype(zt::kBFloat16))
                 .cuda();
    auto s = t.sum().cpu();
    EXPECT_EQ(s.scalar_type(), zt::kBFloat16);
    EXPECT_FLOAT_EQ(static_cast<float>(s.item<zt::BFloat16>()), 18.0F);
}

#endif  // BUILD_CUDA_MODULE
