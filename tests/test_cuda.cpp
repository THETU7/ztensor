// tests/test_cuda.cpp
//
// Unit tests for the CUDA backend (phase 4 + phase 5). All tests are wrapped in
// #ifdef BUILD_CUDA_MODULE and are compiled into the same executable.
//
// Coverage:
//   Device transfer (to/from CUDA), factories on CUDA, arithmetic on CUDA,
//   comparisons, fill/zero, copy with cast (on-device + cross-device),
//   non-contiguous arithmetic, reductions (full + per-axis, small int
//   fallback), shape ops zero-copy, acceptance test, CUDA indexing (basic
//   int+slice, advanced tensor, broadcast, boolean mask,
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

TEST(CudaBackend, ItemFromScalarAndView) {
    const auto input = zt::arange(0, 8, 1, zt::dtype(zt::kInt)).cuda();
    EXPECT_EQ(input.narrow(0, 5, 1).item<int32_t>(), 5);
    EXPECT_EQ(input.narrow(0, 6, 1).squeeze(0).item<int32_t>(), 6);
    EXPECT_THROW(input.item<int32_t>(), std::runtime_error);
    EXPECT_THROW(input.narrow(0, 0, 1).item<float>(), std::runtime_error);
}

// ===========================================================================
// Factories on CUDA
// ===========================================================================
TEST(CudaBackend, Factories) {
    const auto cuda_opts = zt::TensorOptions().device(zt::Device("cuda:0"));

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
    auto v =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).to(zt::Device("cuda:0"));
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
    auto b =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).to(zt::Device("cuda:0"));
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
    auto src =
        zt::full({4}, zt::Scalar(zt::Half(3.5F)), zt::dtype(zt::kHalf)).cuda();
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
    auto t =
        zt::full(
            {2, 3}, zt::Scalar(zt::BFloat16(3.0F)), zt::dtype(zt::kBFloat16))
            .cuda();
    auto s = t.sum().cpu();
    EXPECT_EQ(s.scalar_type(), zt::kBFloat16);
    EXPECT_FLOAT_EQ(static_cast<float>(s.item<zt::BFloat16>()), 18.0F);
}

// ===========================================================================
// CUDA matmul (DESIGN §8.5.A): cuBLAS-backed mm/bmm/matmul/addmm.
// ===========================================================================

TEST(CudaMatMul, MM) {
    // a = [[0,1,2],[3,4,5]] (2x3), b = arange(12).reshape(3,4) ->
    // [[20,23,26,29],
    //   [56,68,80,92]]
    auto a =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3}).cuda();
    auto b = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({3, 4})
                 .cuda();
    auto c = a.mm(b).cpu();
    ASSERT_EQ(c.dim(), 2);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 4);
    const float* p = c.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 20.F);
    EXPECT_FLOAT_EQ(p[1], 23.F);
    EXPECT_FLOAT_EQ(p[6], 80.F);
    EXPECT_FLOAT_EQ(p[7], 92.F);
}

TEST(CudaMatMul, MMNonContiguous) {
    auto a = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({3, 4})
                 .cuda();
    auto at = a.transpose().cuda();  // 4x3 non-contiguous
    auto b = zt::ones({3, 5}, zt::dtype(zt::kFloat)).cuda();
    auto c = at.mm(b).cpu();  // 4x5
    EXPECT_EQ(c.size(0), 4);
    EXPECT_EQ(c.size(1), 5);
    const float* cp = c.data_ptr<float>();
    for (int i = 0; i < 4; ++i) {
        float expected = 0;
        for (int r = 0; r < 3; ++r) expected += static_cast<float>(r * 4 + i);
        EXPECT_FLOAT_EQ(cp[i * 5 + 0], expected);
        EXPECT_FLOAT_EQ(cp[i * 5 + 4], expected);
    }
}

TEST(CudaMatMul, MMFloatDouble) {
    auto af = zt::full({2, 3}, 2.0, zt::dtype(zt::kFloat)).cuda();
    auto bf = zt::full({3, 4}, 3.0, zt::dtype(zt::kFloat)).cuda();
    auto cf = af.mm(bf).cpu();
    EXPECT_EQ(cf.scalar_type(), zt::kFloat);
    for (int i = 0; i < 8; ++i) EXPECT_FLOAT_EQ(cf.data_ptr<float>()[i], 18.F);

    auto ad = zt::full({2, 3}, 2.0, zt::dtype(zt::kDouble)).cuda();
    auto bd = zt::full({3, 4}, 3.0, zt::dtype(zt::kDouble)).cuda();
    auto cd = ad.mm(bd).cpu();
    EXPECT_EQ(cd.scalar_type(), zt::kDouble);
    for (int i = 0; i < 8; ++i)
        EXPECT_DOUBLE_EQ(cd.data_ptr<double>()[i], 18.0);
}

TEST(CudaMatMul, MMHalf) {
    // Half inputs, float-accumulate GEMM (CUBLAS_COMPUTE_32F_FAST_16F).
    // A@B[i,j] = sum_{p=0..2} 2*3 = 18 per element.
    auto a = zt::full({2, 3}, zt::Scalar(zt::Half(2.0F)), zt::dtype(zt::kHalf))
                 .cuda();
    auto b = zt::full({3, 4}, zt::Scalar(zt::Half(3.0F)), zt::dtype(zt::kHalf))
                 .cuda();
    auto c = a.mm(b).cpu();
    EXPECT_EQ(c.scalar_type(), zt::kHalf);
    const auto* p = c.data_ptr<zt::Half>();
    for (int i = 0; i < 8; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(p[i]), 18.0F);  // 3 * (2*3)
    }
}

TEST(CudaMatMul, BFloat16) {
    // BFloat16 inputs, float-accumulate GEMM
    // (CUBLAS_COMPUTE_32F_FAST_16BF). A@B[i,j] = sum_{p=0..2} 2*3 = 18.
    // BF16 has ~2 decimal digits of precision.
    auto a =
        zt::full(
            {2, 3}, zt::Scalar(zt::BFloat16(2.0F)), zt::dtype(zt::kBFloat16))
            .cuda();
    auto b =
        zt::full(
            {3, 4}, zt::Scalar(zt::BFloat16(3.0F)), zt::dtype(zt::kBFloat16))
            .cuda();
    auto c = a.mm(b).cpu();
    EXPECT_EQ(c.scalar_type(), zt::kBFloat16);
    const auto* p = c.data_ptr<zt::BFloat16>();
    for (int i = 0; i < 8; ++i) {
        EXPECT_NEAR(static_cast<float>(p[i]), 18.0F, 0.1F);
    }
}

TEST(CudaMatMul, BMM) {
    auto a = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({2, 2, 3})
                 .cuda();
    auto b = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({2, 3, 4})
                 .cuda();
    auto c = a.bmm(b).cpu();
    ASSERT_EQ(c.dim(), 3);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 2);
    EXPECT_EQ(c.size(2), 4);
    // Reference per-batch (matches the CPU test).
    for (int bat = 0; bat < 2; ++bat) {
        // a[bat] = arange(bat*6, bat*6+6).reshape(2,3); b[bat] = arange(bat*12,
        // bat*12+12).reshape(3,4). c[bat][i][j] = sum_p a[i][p]*b[p][j].
        const float* cp = c.data_ptr<float>() + bat * 8;
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j) {
                float expected = 0;
                for (int p = 0; p < 3; ++p) {
                    const float av = static_cast<float>(bat * 6 + i * 3 + p);
                    const float bv = static_cast<float>(bat * 12 + p * 4 + j);
                    expected += av * bv;
                }
                EXPECT_FLOAT_EQ(cp[i * 4 + j], expected);
            }
    }
}

TEST(CudaMatMul, MatMulBatched) {
    auto a = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({2, 2, 3})
                 .cuda();
    auto b = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({2, 3, 4})
                 .cuda();
    auto c = a.matmul(b).cpu();
    ASSERT_EQ(c.dim(), 3);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 2);
    EXPECT_EQ(c.size(2), 4);
}

TEST(CudaMatMul, MatMulBroadcast) {
    // A {2,1,2,3}, B {1,3,3,4} -> C {2,3,2,4}
    auto a = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({2, 1, 2, 3})
                 .cuda();
    auto b = zt::arange(0.0, 36.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({1, 3, 3, 4})
                 .cuda();
    auto c = a.matmul(b).cpu();
    ASSERT_EQ(c.dim(), 4);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 3);
    EXPECT_EQ(c.size(2), 2);
    EXPECT_EQ(c.size(3), 4);
    // Reference: c[g,h] = a[g,0] @ b[0,h].
    for (int g = 0; g < 2; ++g)
        for (int h = 0; h < 3; ++h)
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j) {
                    float expected = 0;
                    for (int p = 0; p < 3; ++p) {
                        const float av = static_cast<float>(g * 6 + i * 3 + p);
                        const float bv = static_cast<float>(h * 12 + p * 4 + j);
                        expected += av * bv;
                    }
                    const float* cp =
                        c.data_ptr<float>() + ((g * 3 + h) * 2 + i) * 4 + j;
                    EXPECT_FLOAT_EQ(*cp, expected);
                }
}

TEST(CudaMatMul, MatMul1D) {
    // {k} @ {k,n} -> {n}
    auto a = zt::full({3}, 2.0, zt::dtype(zt::kFloat)).cuda();
    auto b = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({3, 4})
                 .cuda();
    auto c = a.matmul(b).cpu();
    ASSERT_EQ(c.dim(), 1);
    EXPECT_EQ(c.size(0), 4);
    for (int j = 0; j < 4; ++j) {
        float expected = 0;
        for (int p = 0; p < 3; ++p)
            expected += 2.F * static_cast<float>(p * 4 + j);
        EXPECT_FLOAT_EQ(c.data_ptr<float>()[j], expected);
    }
}

TEST(CudaMatMul, AddMM) {
    auto a =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3}).cuda();
    auto b = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({3, 4})
                 .cuda();
    auto c = zt::ones({2, 4}, zt::dtype(zt::kFloat)).cuda();
    auto out = c.addmm(a, b).cpu();
    const float* p = out.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 21.F);  // 1 + 20
    EXPECT_FLOAT_EQ(p[7], 93.F);  // 1 + 92
}

TEST(CudaMatMul, AddMMBetaAlpha) {
    auto a = zt::full({2, 3}, 2.0, zt::dtype(zt::kFloat)).cuda();
    auto b = zt::full({3, 4}, 3.0, zt::dtype(zt::kFloat)).cuda();
    auto c = zt::ones({2, 4}, zt::dtype(zt::kFloat)).cuda();
    auto out = c.addmm(a, b, /*beta=*/2.0, /*alpha=*/0.5).cpu();
    // 2*1 + 0.5*18 = 11
    const float* p = out.data_ptr<float>();
    for (int i = 0; i < 8; ++i) EXPECT_FLOAT_EQ(p[i], 11.F);
}

TEST(CudaMatMul, DeviceMismatch) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3});
    auto b = zt::arange(0.0, 12.0, 1.0, zt::dtype(zt::kFloat))
                 .reshape({3, 4})
                 .cuda();
    EXPECT_THROW(a.mm(b), std::runtime_error);
}

// ===========================================================================
// CUDA mirrors of the new CPU edge-case tests. Each runs the op on GPU, copies
// the result to host, and asserts against the same reference as the CPU test.
// ===========================================================================

// ── Empty contraction (k=0) on CUDA: was a segfault source bug, fixed by the
// k==0 guard in do_mm/do_matmul. Verifies the fix holds on the cuBLAS path.
TEST(CudaMatMul, EmptyContraction) {
    auto a = zt::zeros({2, 0}, zt::dtype(zt::kFloat)).cuda();
    auto b = zt::zeros({0, 3}, zt::dtype(zt::kFloat)).cuda();
    auto c = a.matmul(b).cpu();
    ASSERT_EQ(c.dim(), 2);
    ASSERT_EQ(c.size(0), 2);
    ASSERT_EQ(c.size(1), 3);
    for (int i = 0; i < 6; ++i) EXPECT_FLOAT_EQ(c.data_ptr<float>()[i], 0.F);
}

TEST(CudaMatMul, BatchedEmptyContraction) {
    auto a = zt::zeros({2, 2, 0}, zt::dtype(zt::kFloat)).cuda();
    auto b = zt::zeros({0, 3}, zt::dtype(zt::kFloat)).cuda();
    auto c = a.matmul(b).cpu();
    ASSERT_EQ(c.dim(), 3);
    ASSERT_EQ(c.size(0), 2);
    ASSERT_EQ(c.size(1), 2);
    ASSERT_EQ(c.size(2), 3);
    for (int i = 0; i < 12; ++i) EXPECT_FLOAT_EQ(c.data_ptr<float>()[i], 0.F);
}

TEST(CudaMatMul, MatVec) {
    // (M,N) @ (N,) -> (M,) on GPU.
    const int M = 4, N = 3;
    auto a = zt::arange(0.0, M * N, 1.0, zt::dtype(zt::kFloat))
                 .reshape({M, N})
                 .cuda();
    auto b = zt::arange(0.0, N, 1.0, zt::dtype(zt::kFloat)).cuda();
    auto c = a.matmul(b).cpu();
    ASSERT_EQ(c.dim(), 1);
    ASSERT_EQ(c.size(0), M);
    for (int i = 0; i < M; ++i) {
        float expected = 0;
        for (int p = 0; p < N; ++p)
            expected += static_cast<float>(i * N + p) * p;
        EXPECT_FLOAT_EQ(c.data_ptr<float>()[i], expected);
    }
}

// ── Reductions with keepdim and empty reduction set on CUDA ───────────────
TEST(CudaReduction, KeepDim) {
    auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    auto mx = a.max({1}, /*keepdim=*/true).cpu();  // {2,1}
    ASSERT_EQ(mx.dim(), 2);
    EXPECT_EQ(mx.size(0), 2);
    EXPECT_EQ(mx.size(1), 1);
    EXPECT_EQ(mx.data_ptr<int32_t>()[0], 2);
    EXPECT_EQ(mx.data_ptr<int32_t>()[1], 5);

    auto mn = a.min({0}, /*keepdim=*/true).cpu();  // {1,3}
    ASSERT_EQ(mn.dim(), 2);
    EXPECT_EQ(mn.size(0), 1);
    EXPECT_EQ(mn.size(1), 3);
    EXPECT_EQ(mn.data_ptr<int32_t>()[0], 0);
    EXPECT_EQ(mn.data_ptr<int32_t>()[2], 2);
}

TEST(CudaReduction, EmptySumDim) {
    auto t = zt::zeros({3, 0}, zt::dtype(zt::kFloat)).cuda();
    auto s = t.sum(1).cpu();  // {3} all zero
    ASSERT_EQ(s.dim(), 1);
    ASSERT_EQ(s.size(0), 3);
    for (int i = 0; i < 3; ++i) EXPECT_FLOAT_EQ(s.data_ptr<float>()[i], 0.F);
}

// ── Duplicate-index non-accumulation on CUDA (parity with CPU test) ───────
TEST(CudaIndex, DuplicateIndicesNonAccumulating) {
    std::vector<int64_t> sel{0, 0, 1};
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong)).cuda();
    auto vals = zt::full({3, 3}, zt::Scalar(0), zt::dtype(zt::kInt)).cuda();
    // vals[0,0]=10, vals[1,0]=20, vals[2,0]=30 (host-visible via cpu() write).
    auto vals_h = vals.cpu();
    vals_h.data_ptr<int32_t>()[0 * 3 + 0] = 10;
    vals_h.data_ptr<int32_t>()[1 * 3 + 0] = 20;
    vals_h.data_ptr<int32_t>()[2 * 3 + 0] = 30;
    vals.copy_(vals_h);

    auto b = zt::zeros({2, 3}, zt::dtype(zt::kInt)).cuda();
    b.index_put_({zt::TensorKey::Tensor(idx)}, vals);
    auto bh = b.cpu();
    const auto* p = bh.data_ptr<int32_t>();

    // Duplicate row 0: one of the writes, never the accumulated 30.
    const int32_t row0 = p[0 * 3 + 0];
    EXPECT_TRUE(row0 == 10 || row0 == 20)
        << "duplicate index must hold one written value (got " << row0 << ")";
    EXPECT_NE(row0, 30);
    EXPECT_EQ(p[1 * 3 + 0], 30);  // single write -> 30
}

// ── §8.6.D index enhancements on CUDA (parity with the CPU suite) ──────────
TEST(CudaIndex, EllipsisAndNewAxis) {
    auto t = zt::arange(0.0, 24.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3, 4})
                 .to(zt::Device("cuda:0"));
    // t[0, ..., 1] -> {3} = [1,5,9] (strided view; materialize before flat
    // read).
    auto r =
        t.index({zt::Index(0), zt::Ellipsis, zt::Index(1)}).contiguous().cpu();
    ASSERT_EQ(r.size(0), 3);
    const auto* p = r.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 1);
    EXPECT_EQ(p[1], 5);
    EXPECT_EQ(p[2], 9);

    // t[..., None] -> {2,3,4,1}, still a view sharing storage.
    auto e = t.index({zt::Ellipsis, zt::NewAxis});
    ASSERT_EQ(e.dim(), 4);
    EXPECT_EQ(e.size(3), 1);
    EXPECT_TRUE(e.is_cuda());
}

TEST(CudaIndex, IndexAddAccumulates) {
    std::vector<int64_t> sel{0, 0, 1};
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong)).cuda();
    std::vector<int32_t> v{10, 20, 30};
    auto vals = zt::from_blob(v.data(), {3}, zt::dtype(zt::kInt)).cuda();
    auto b = zt::zeros({2}, zt::dtype(zt::kInt)).cuda();
    b.index_add_({zt::TensorKey::Tensor(idx)}, vals);
    auto bh = b.cpu();
    const auto* p = bh.data_ptr<int32_t>();
    EXPECT_EQ(p[0], 30);  // 10 + 20 accumulated via atomicAdd
    EXPECT_EQ(p[1], 30);
}

TEST(CudaIndex, ScatterAddAtomic) {
    auto dst = zt::zeros({3}, zt::dtype(zt::kFloat)).cuda();
    std::vector<int64_t> sel{0, 0, 1};
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong)).cuda();
    std::vector<float> v{1.F, 2.F, 4.F};
    auto src = zt::from_blob(v.data(), {3}, zt::dtype(zt::kFloat)).cuda();
    dst.scatter_add_(0, idx, src);
    auto d = dst.cpu();
    const auto* p = d.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 3.F);  // atomic accumulation of duplicate index 0
    EXPECT_FLOAT_EQ(p[1], 4.F);
    EXPECT_FLOAT_EQ(p[2], 0.F);
}

TEST(CudaIndex, ScatterAndGather) {
    auto dst = zt::zeros({4}, zt::dtype(zt::kInt)).cuda();
    std::vector<int64_t> sel{3, 1, 0};
    auto idx = zt::from_blob(sel.data(), {3}, zt::dtype(zt::kLong)).cuda();
    std::vector<int32_t> v{10, 20, 30};
    auto src = zt::from_blob(v.data(), {3}, zt::dtype(zt::kInt)).cuda();
    dst.scatter_(0, idx, src);
    auto dh = dst.cpu();
    const auto* dp = dh.data_ptr<int32_t>();
    EXPECT_EQ(dp[0], 30);
    EXPECT_EQ(dp[1], 20);
    EXPECT_EQ(dp[3], 10);

    // gather round-trip recovers src order
    auto g = dst.gather(0, idx).cpu();
    const auto* gp = g.data_ptr<int32_t>();
    EXPECT_EQ(gp[0], 10);
    EXPECT_EQ(gp[1], 20);
    EXPECT_EQ(gp[2], 30);
}

TEST(CudaIndex, MaskedSelect2D) {
    std::vector<uint8_t> m{1, 0, 1, 0, 1, 0};  // true at even positions
    auto mask = zt::from_blob(m.data(), {2, 3}, zt::dtype(zt::kBool)).cuda();
    auto orig = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                    .reshape({2, 3})
                    .to(zt::Device("cuda:0"));
    auto sel = orig.masked_select(mask).cpu();
    ASSERT_EQ(sel.numel(), 3);
    const auto* sp = sel.data_ptr<int32_t>();
    EXPECT_EQ(sp[0], 0);
    EXPECT_EQ(sp[1], 2);
    EXPECT_EQ(sp[2], 4);
}

TEST(CudaIndex, MaskedFill) {
    std::vector<uint8_t> m{1, 0, 1, 0, 1, 0};
    auto mask = zt::from_blob(m.data(), {2, 3}, zt::dtype(zt::kBool)).cuda();
    auto b = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt))
                 .reshape({2, 3})
                 .to(zt::Device("cuda:0"));
    b.masked_fill_(mask, zt::Scalar(-1));
    auto bh = b.cpu();
    const auto* p = bh.data_ptr<int32_t>();
    EXPECT_EQ(p[0], -1);
    EXPECT_EQ(p[1], 1);
    EXPECT_EQ(p[4], -1);
    EXPECT_EQ(p[5], 5);
}

TEST(CudaIndex, Nonzero) {
    std::vector<int32_t> v{0, 3, 0, 5, 0};
    auto t = zt::from_blob(v.data(), {5}, zt::dtype(zt::kInt)).cuda();
    auto r = t.nonzero().cpu();
    ASSERT_EQ(r.dim(), 2);
    ASSERT_EQ(r.size(0), 2);
    ASSERT_EQ(r.size(1), 1);
    const auto* p = r.data_ptr<int64_t>();
    EXPECT_EQ(p[0], 1);
    EXPECT_EQ(p[1], 3);
}

// Regression: nonzero() on a 0-d CUDA tensor must not dereference a device
// pointer on the host. The 0-d shortcut path materializes a CPU scalar before
// reading the element; without it, *mask.data_ptr<bool>() reads CUDA memory.
TEST(CudaIndex, NonzeroZeroDim) {
    // 0-d set (true): nonzero -> {1, 0}.
    auto t_true = zt::full({}, zt::Scalar(7), zt::dtype(zt::kInt)).cuda();
    auto r_true = t_true.nonzero().cpu();
    ASSERT_EQ(r_true.dim(), 2);
    ASSERT_EQ(r_true.size(0), 1);
    ASSERT_EQ(r_true.size(1), 0);
    // 0-d unset (zero): nonzero -> {0, 0}.
    auto t_false = zt::full({}, zt::Scalar(0), zt::dtype(zt::kInt)).cuda();
    auto r_false = t_false.nonzero().cpu();
    ASSERT_EQ(r_false.size(0), 0);
    ASSERT_EQ(r_false.size(1), 0);
    // 0-d bool mask directly.
    auto b = zt::full({}, zt::Scalar(true), zt::dtype(zt::kBool)).cuda();
    auto rb = b.nonzero().cpu();
    ASSERT_EQ(rb.size(0), 1);
    ASSERT_EQ(rb.size(1), 0);
}

// Bounds-checking mirrors of the CPU tests: out-of-range values must throw
// even when the operand lives on the GPU. The check is debug-only (NDEBUG),
// so these throw-expecting cases are too.
#ifndef NDEBUG
TEST(CudaIndex, ScatterGatherRejectOutOfBounds) {
    auto dst = zt::zeros({4}, zt::dtype(zt::kInt)).cuda();
    std::vector<int64_t> sel{0, 4};  // 4 == size, off-by-one
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong)).cuda();
    std::vector<int32_t> v{1, 2};
    auto src = zt::from_blob(v.data(), {2}, zt::dtype(zt::kInt)).cuda();
    EXPECT_THROW(dst.scatter_(0, idx, src), std::runtime_error);

    auto src2 = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt)).cuda();
    std::vector<int64_t> sel2{0, -5};  // -5 < -size(4) = -4
    auto idx2 = zt::from_blob(sel2.data(), {2}, zt::dtype(zt::kLong)).cuda();
    EXPECT_THROW(src2.gather(0, idx2), std::runtime_error);
}
#endif  // NDEBUG

TEST(CudaIndex, ScatterValidNegativeAndEmptyDim) {
    // In-range negatives still wrap on CUDA.
    auto dst = zt::zeros({4}, zt::dtype(zt::kInt)).cuda();
    std::vector<int64_t> sel{-1, -4};  // last and first element
    auto idx = zt::from_blob(sel.data(), {2}, zt::dtype(zt::kLong)).cuda();
    std::vector<int32_t> v{7, 9};
    auto src = zt::from_blob(v.data(), {2}, zt::dtype(zt::kInt)).cuda();
    dst.scatter_(0, idx, src);
    auto h = dst.cpu();
    EXPECT_EQ(h.data_ptr<int32_t>()[3], 7);  // -1 -> index 3
    EXPECT_EQ(h.data_ptr<int32_t>()[0], 9);  // -4 -> index 0

    // Zero-size dim rejects every index (PyTorch parity). Debug-only, like
    // the bounds check itself.
#ifndef NDEBUG
    auto dst0 = zt::zeros({0, 3}, zt::dtype(zt::kInt)).cuda();
    std::vector<int64_t> sel0{0, 0, 0};
    auto idx0 = zt::from_blob(sel0.data(), {1, 3}, zt::dtype(zt::kLong)).cuda();
    std::vector<int32_t> v0{1, 2, 3};
    auto src0 = zt::from_blob(v0.data(), {1, 3}, zt::dtype(zt::kInt)).cuda();
    EXPECT_THROW(dst0.scatter_(0, idx0, src0), std::runtime_error);
    EXPECT_THROW(dst0.gather(0, idx0), std::runtime_error);
#endif  // NDEBUG
}

// ── BFloat16 parity on CUDA: neg + min/max + copy-cast ────────────────────
TEST(CudaBFloat16, Parity) {
    auto a =
        zt::full({4}, zt::Scalar(zt::BFloat16(1.5f)), zt::dtype(zt::kBFloat16))
            .cuda();
    auto neg = a.neg().cpu();
    EXPECT_EQ(neg.scalar_type(), zt::kBFloat16);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(neg.data_ptr<zt::BFloat16>()[i]),
                        -1.5f);
    }

    auto m =
        zt::full(
            {2, 3}, zt::Scalar(zt::BFloat16(2.0f)), zt::dtype(zt::kBFloat16))
            .cuda();
    EXPECT_FLOAT_EQ(static_cast<float>(m.min().cpu().item<zt::BFloat16>()),
                    2.0f);
    EXPECT_FLOAT_EQ(static_cast<float>(m.max().cpu().item<zt::BFloat16>()),
                    2.0f);

    // Copy-cast BF16 -> Float on GPU.
    auto src =
        zt::full({4}, zt::Scalar(zt::BFloat16(2.5f)), zt::dtype(zt::kBFloat16))
            .cuda();
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat)).cuda();
    dst.copy_(src);
    auto dst_h = dst.cpu();
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dst_h.data_ptr<float>()[i], 2.5f);
    }
}

// ===========================================================================
// CUDA unary math (§8.6.A) — smoke that common ops run on device.
// ===========================================================================

TEST(CudaUnary, Abs) {
    auto a = zt::full({4}, zt::Scalar(-3.0F), zt::dtype(zt::kFloat)).cuda();
    auto r = a.abs().cpu();
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 3.0F);
}

TEST(CudaUnary, Sqrt) {
    auto a = zt::full({4}, zt::Scalar(4.0F), zt::dtype(zt::kFloat)).cuda();
    auto r = a.sqrt().cpu();
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 2.0F);
}

TEST(CudaUnary, Exp) {
    auto a = zt::full({4}, zt::Scalar(1.0F), zt::dtype(zt::kFloat)).cuda();
    auto r = a.exp().cpu();
    EXPECT_NEAR(r.data_ptr<float>()[0], std::exp(1.0F), 1e-4F);
}

TEST(CudaUnary, Floor) {
    auto a = zt::full({4}, zt::Scalar(1.7F), zt::dtype(zt::kFloat)).cuda();
    auto r = a.floor().cpu();
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 1.0F);
}

TEST(CudaUnary, Sigmoid) {
    auto a = zt::full({4}, zt::Scalar(0.0F), zt::dtype(zt::kFloat)).cuda();
    auto r = a.sigmoid().cpu();
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 0.5F);
}

TEST(CudaUnary, LogicalNot) {
    auto a = zt::full({4}, zt::Scalar(true), zt::dtype(zt::kBool)).cuda();
    auto r = a.logical_not().cpu();
    for (int i = 0; i < 4; ++i) EXPECT_FALSE(r.data_ptr<bool>()[i]);
}

// PyTorch semantics: ~True == False on the device too.
TEST(CudaUnary, BitwiseNotBool) {
    auto host = zt::full({4}, zt::Scalar(true), zt::dtype(zt::kBool));
    host.data_ptr<bool>()[2] = false;
    auto r = host.cuda().bitwise_not().cpu();
    EXPECT_FALSE(r.data_ptr<bool>()[0]);
    EXPECT_TRUE(r.data_ptr<bool>()[2]);
}

// Double precision must survive the device path (no float round-trip).
TEST(CudaUnary, DoublePrecision) {
    auto a = zt::full({1}, zt::Scalar(2.0), zt::dtype(zt::kDouble)).cuda();
    EXPECT_DOUBLE_EQ(a.sqrt().cpu().data_ptr<double>()[0], std::sqrt(2.0));
}

// ===========================================================================
// CUDA ternary / where (§8.6.A)
// ===========================================================================

TEST(CudaTernary, Where) {
    auto cond = zt::full({4}, zt::Scalar(true), zt::dtype(zt::kBool)).cuda();
    auto a_val = zt::full({4}, zt::Scalar(7.0F), zt::dtype(zt::kFloat)).cuda();
    auto b_val = zt::full({4}, zt::Scalar(8.0F), zt::dtype(zt::kFloat)).cuda();
    auto r = zt::Tensor::where(cond, a_val, b_val).cpu();
    for (int i = 0; i < 4; ++i) EXPECT_FLOAT_EQ(r.data_ptr<float>()[i], 7.0F);
}

TEST(CudaTernary, WhereBroadcast) {
    auto cond = zt::full({1}, zt::Scalar(false), zt::dtype(zt::kBool)).cuda();
    auto a_val = zt::full({4}, zt::Scalar(1), zt::dtype(zt::kInt)).cuda();
    auto b_val = zt::full({4}, zt::Scalar(2), zt::dtype(zt::kInt)).cuda();
    auto r = zt::Tensor::where(cond, a_val, b_val).cpu();
    for (int i = 0; i < 4; ++i) EXPECT_EQ(r.data_ptr<int32_t>()[i], 2);
}

// ── §8.6.B: extended reductions on CUDA ──────────────────────────────────
TEST(CudaReduction, Prod) {
    auto a =
        zt::arange(1.0, 4.0, 1.0, zt::dtype(zt::kFloat)).cuda();  // [1,2,3]
    EXPECT_FLOAT_EQ(a.prod().cpu().item<float>(), 6.0f);
}

TEST(CudaReduction, ArgMinMax) {
    auto a =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3}).cuda();
    auto argmin0 = a.argmin(0).cpu();
    const auto* amin = argmin0.data_ptr<int64_t>();
    EXPECT_EQ(amin[0], 0);
    EXPECT_EQ(amin[1], 0);
    EXPECT_EQ(amin[2], 0);

    auto argmax1 = a.argmax(1).cpu();
    const auto* amax = argmax1.data_ptr<int64_t>();
    EXPECT_EQ(amax[0], 2);
    EXPECT_EQ(amax[1], 2);
}

TEST(CudaReduction, NanMinMax) {
    float nan = std::numeric_limits<float>::quiet_NaN();
    auto t = zt::full({4}, zt::Scalar(0.0f), zt::dtype(zt::kFloat));
    t.data_ptr<float>()[0] = nan;
    t.data_ptr<float>()[1] = 3.0f;
    t.data_ptr<float>()[2] = 1.0f;
    t.data_ptr<float>()[3] = nan;
    auto tc = t.cuda();
    EXPECT_FLOAT_EQ(tc.nanmin().cpu().item<float>(), 1.0f);
    EXPECT_FLOAT_EQ(tc.nanmax().cpu().item<float>(), 3.0f);
}

TEST(CudaReduction, AllAny) {
    auto t = zt::full({3}, zt::Scalar(true), zt::dtype(zt::kBool)).cuda();
    EXPECT_TRUE(t.all().cpu().item<bool>());
    EXPECT_TRUE(t.any().cpu().item<bool>());  // all true → any = true
}

// ── §8.6.B: scan on CUDA ────────────────────────────────────────────────
TEST(CudaScan, CumSum) {
    auto a = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kFloat)).cuda();
    auto s = a.cumsum(0).cpu();
    const auto* p = s.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0f);
    EXPECT_FLOAT_EQ(p[1], 1.0f);
    EXPECT_FLOAT_EQ(p[2], 3.0f);
    EXPECT_FLOAT_EQ(p[3], 6.0f);
    EXPECT_FLOAT_EQ(p[4], 10.0f);
}

TEST(CudaScan, LongCumSumEmptyAndStrided) {
    const auto input = zt::arange(0, 8, 1, zt::dtype(zt::kLong)).cuda();
    EXPECT_EQ(input.narrow(0, 0, 0).cumsum(0).numel(), 0);
    const auto prefix = input.slice(0, 1, 8, 2).cumsum(0).cpu();
    const int64_t expected[] = {1, 4, 9, 16};
    ASSERT_EQ(prefix.numel(), 4);
    for (int64_t i = 0; i < prefix.numel(); ++i) {
        EXPECT_EQ(prefix.data_ptr<int64_t>()[i], expected[i]);
    }
}

TEST(CudaScan, CumSum2D) {
    auto m =
        zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kFloat)).reshape({2, 3}).cuda();
    auto s0 = m.cumsum(0).cpu();
    const auto* p0 = s0.data_ptr<float>();
    EXPECT_FLOAT_EQ(p0[3], 3.0f);
    EXPECT_FLOAT_EQ(p0[4], 5.0f);
    EXPECT_FLOAT_EQ(p0[5], 7.0f);
}

// ===========================================================================
// §8.6.C — construction / concatenation on CUDA
//
// Tensor sizes here are >= 65536 floats (above the slab allocator's 256 KiB
// ceiling), so allocations route through the bucketed/async tiers. These
// cases read the result back via `auto x_cpu = x.cpu(); const auto* p =
// x_cpu.data_ptr<float>();` — `.cpu()` returns a NEW tensor (a D2H copy), so
// the copy must outlive the `data_ptr` reads (binding it to a named local),
// else the pointer dangles. The H2D/D2H copies complete before returning
// (MemoryManagerCUDA.cpp sync contract), so the read-back is fully populated.
// The cross-device mismatch check is at the end of the block.
// ===========================================================================
namespace {
// 70000 floats = 280000 B > 256 KiB slab ceiling.
constexpr int64_t kCudaN = 70000;
}  // namespace

TEST(CudaConstruct, Cat) {
    auto a =
        zt::arange(0.0, static_cast<double>(kCudaN), 1.0, zt::dtype(zt::kFloat))
            .cuda();
    auto b = zt::arange(static_cast<double>(kCudaN),
                        static_cast<double>(2 * kCudaN),
                        1.0,
                        zt::dtype(zt::kFloat))
                 .cuda();
    auto c = zt::cat({a, b}, 0);
    EXPECT_TRUE(c.is_cuda());
    ASSERT_EQ(c.size(0), 2 * kCudaN);
    auto c_cpu = c.cpu();  // keep the CPU copy alive across the reads below
    const auto* p = c_cpu.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0f);
    EXPECT_FLOAT_EQ(p[kCudaN - 1], static_cast<float>(kCudaN - 1));
    EXPECT_FLOAT_EQ(p[kCudaN], static_cast<float>(kCudaN));
    EXPECT_FLOAT_EQ(p[2 * kCudaN - 1], static_cast<float>(2 * kCudaN - 1));
}

TEST(CudaConstruct, Stack) {
    auto a =
        zt::arange(0.0, static_cast<double>(kCudaN), 1.0, zt::dtype(zt::kFloat))
            .cuda();
    auto b = zt::full({kCudaN}, 7.0, zt::dtype(zt::kFloat)).cuda();
    auto c = zt::stack({a, b}, 0);
    EXPECT_TRUE(c.is_cuda());
    ASSERT_EQ(c.dim(), 2);
    ASSERT_EQ(c.size(0), 2);
    ASSERT_EQ(c.size(1), kCudaN);
    auto c_cpu = c.cpu();  // keep the CPU copy alive across the reads below
    const auto* p = c_cpu.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0f);       // a[0]
    EXPECT_FLOAT_EQ(p[kCudaN], 7.0f);  // b[0]
    EXPECT_FLOAT_EQ(p[2 * kCudaN - 1], 7.0f);
}

TEST(CudaConstruct, CatNonContiguous) {
    // Non-contiguous CUDA inputs (a transpose) must still concatenate.
    auto a =
        zt::arange(
            0.0, static_cast<double>(2 * kCudaN), 1.0, zt::dtype(zt::kFloat))
            .reshape({kCudaN, 2})
            .cuda();
    auto t = a.transpose();  // {2, kCudaN} non-contiguous
    auto out = zt::cat({t, t}, 1).cpu();
    ASSERT_EQ(out.size(0), 2);
    ASSERT_EQ(out.size(1), 2 * kCudaN);
    const auto* p = out.data_ptr<float>();
    // t row 0: [a[0,0], a[1,0], ...]; cat'd with itself along dim 1.
    EXPECT_FLOAT_EQ(p[0], 0.0f);       // t[0,0]
    EXPECT_FLOAT_EQ(p[kCudaN], 0.0f);  // t[0,0] again
}

TEST(CudaConstruct, CrossDeviceMismatch) {
    // A device mismatch must surface as a runtime error before any work.
    auto a = zt::full({kCudaN}, 1.0, zt::dtype(zt::kFloat)).cuda();
    auto b = zt::full({kCudaN}, 1.0, zt::dtype(zt::kFloat));  // CPU
    EXPECT_THROW(zt::cat({a, b}), std::runtime_error);
}

TEST(CudaConstruct, Linspace) {
    auto v = zt::linspace(
        0.0, 1.0, kCudaN, zt::TensorOptions().device(zt::Device("cuda:0")));
    EXPECT_TRUE(v.is_cuda());
    ASSERT_EQ(v.size(0), kCudaN);
    auto v_cpu = v.cpu();  // keep the CPU copy alive across the reads below
    const auto* p = v_cpu.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 0.0f);
    EXPECT_FLOAT_EQ(p[kCudaN - 1], 1.0f);
    // midpoint sanity (exact value is (kCudaN/2)/(kCudaN-1)).
    EXPECT_NEAR(p[kCudaN / 2], 0.5f, 1e-3f);
}

TEST(CudaConstruct, Repeat) {
    auto a = zt::full({kCudaN}, 3.0, zt::dtype(zt::kFloat)).cuda();
    auto r = a.repeat({2});
    EXPECT_TRUE(r.is_cuda());
    ASSERT_EQ(r.size(0), 2 * kCudaN);
    auto r_cpu = r.cpu();  // keep the CPU copy alive across the reads below
    const auto* p = r_cpu.data_ptr<float>();
    EXPECT_FLOAT_EQ(p[0], 3.0f);
    EXPECT_FLOAT_EQ(p[2 * kCudaN - 1], 3.0f);
}

TEST(CudaConstruct, SplitSharesBlob) {
    // split on CUDA returns CUDA views sharing the source blob (zero-copy,
    // same lifetime model as slice()). No data movement -> safe at any size.
    auto m =
        zt::arange(0.0, static_cast<double>(kCudaN), 1.0, zt::dtype(zt::kFloat))
            .cuda();
    auto parts = zt::split(m, kCudaN / 2, 0);
    ASSERT_EQ(parts.size(), 2u);
    EXPECT_TRUE(parts[0].is_cuda());
    EXPECT_EQ(parts[0].GetBlob(), m.GetBlob());
    EXPECT_EQ(parts[1].GetBlob(), m.GetBlob());
}

#endif  // BUILD_CUDA_MODULE
