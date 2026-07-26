// tests/sanity_test.cpp
//
// Phase-2 sanity test. Minimal (no GoogleTest yet): uses simple assertions
// and returns non-zero on failure. Covers core type headers AND the Tensor
// class (creation, views, copy, dtype cast).

#include <cassert>
#include <cstdio>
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

#define ZT_TEST(expr)                                                    \
    do {                                                                 \
        if (!(expr)) {                                                   \
            std::fprintf(                                                \
                stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            return 1;                                                    \
        }                                                                \
    } while (0)

int main() {
    zt::Logger::Init();

    // ===================================================================
    // Phase-1 core type headers (kept for regression coverage).
    // ===================================================================
    ZT_TEST(zt::elementSize(zt::kFloat) == 4);
    ZT_TEST(zt::elementSize(zt::kLong) == 8);
    ZT_TEST(zt::CppTypeToScalarType<float>::value == zt::kFloat);
    static_assert(
        std::is_same<zt::ScalarTypeToCppType<zt::kLong>::type, int64_t>::value,
        "scalar<->cpp type mapping");
    ZT_TEST(zt::promoteTypes(zt::kInt, zt::kLong) == zt::kLong);
    ZT_TEST(zt::Device("cuda:1").index() == 1);
    ZT_TEST(zt::Device("cpu").string() == "cpu");
    zt::SmallVector<int64_t, 4> sv{1, 2, 3};
    sv.push_back(4);
    ZT_TEST(sv.size() == 4 && sv[3] == 4);

    // ===================================================================
    // Phase-2: Tensor creation.
    // ===================================================================
    auto ones = zt::ones({2, 3}, zt::dtype(zt::kFloat));
    ZT_TEST(ones.dim() == 2);
    ZT_TEST(ones.size(0) == 2 && ones.size(1) == 3);
    ZT_TEST(ones.numel() == 6);
    ZT_TEST(ones.is_contiguous());
    ZT_TEST(ones.scalar_type() == zt::kFloat);
    ZT_TEST(ones.device().is_cpu());
    ZT_TEST(*ones.data_ptr<float>() == 1.0f);
    ZT_TEST(ones.strides()[0] == 3 && ones.strides()[1] == 1);

    auto zeros = zt::zeros({4}, zt::dtype(zt::kInt));
    ZT_TEST(zeros.numel() == 4);
    ZT_TEST(*zeros.data_ptr<int32_t>() == 0);

    auto full = zt::full({2, 2}, zt::Scalar(7), zt::dtype(zt::kInt));
    ZT_TEST(*full.data_ptr<int32_t>() == 7);

    auto eye = zt::eye(3, zt::dtype(zt::kDouble));
    const double* ep = static_cast<const double*>(eye.data_ptr());
    ZT_TEST(ep[0] == 1.0 && ep[1] == 0.0 && ep[4] == 1.0 && ep[8] == 1.0);

    auto rng = zt::arange(0.0, 5.0, 1.0, zt::dtype(zt::kInt));
    ZT_TEST(rng.numel() == 5);
    for (int i = 0; i < 5; ++i) ZT_TEST(rng.data_ptr<int32_t>()[i] == i);

    // ===================================================================
    // View (zero-copy): shares the Blob.
    // ===================================================================
    auto v = ones.view({6});
    ZT_TEST(v.numel() == 6);
    ZT_TEST(v.size(0) == 6);
    ZT_TEST(v.is_contiguous());
    // Mutate via the view -> visible in the original (same Blob).
    v.data_ptr<float>()[0] = 42.0f;
    ZT_TEST(*ones.data_ptr<float>() == 42.0f);

    // reshape over a contiguous tensor is a view.
    auto r = rng.reshape({5});
    ZT_TEST(r.numel() == 5);
    ZT_TEST(r.data_ptr<int32_t>() == rng.data_ptr<int32_t>());  // same pointer

    // ===================================================================
    // Transpose -> non-contiguous; contiguous() materializes a copy.
    // ===================================================================
    auto base = zt::full({2, 3}, zt::Scalar(0), zt::dtype(zt::kInt));
    for (int i = 0; i < 6; ++i) base.data_ptr<int32_t>()[i] = i;  // 0..5
    auto tr = base.transpose();  // {3,2}, strides {1,3}, non-contiguous
    ZT_TEST(tr.size(0) == 3 && tr.size(1) == 2);
    ZT_TEST(!tr.is_contiguous());
    // tr[r][c] = base[c][r] = base[c*3 + r]
    ZT_TEST(tr.data_ptr<int32_t>()[0 * tr.stride(0) + 0 * tr.stride(1)] == 0);
    ZT_TEST(tr.data_ptr<int32_t>()[1 * tr.stride(0) + 0 * tr.stride(1)] == 1);
    ZT_TEST(tr.data_ptr<int32_t>()[0 * tr.stride(0) + 1 * tr.stride(1)] == 3);
    auto contig = tr.contiguous();
    ZT_TEST(contig.is_contiguous());
    // contiguous materializes in row-major: row-major of transposed view.
    const int32_t* cp = contig.data_ptr<int32_t>();
    ZT_TEST(cp[0] == 0 && cp[1] == 3);
    ZT_TEST(cp[2] == 1 && cp[3] == 4);
    ZT_TEST(cp[4] == 2 && cp[5] == 5);

    // ===================================================================
    // clone: independent copy.
    // ===================================================================
    auto a = zt::full({3}, zt::Scalar(1), zt::dtype(zt::kInt));
    auto b = a.clone();
    b.data_ptr<int32_t>()[0] = 99;
    ZT_TEST(a.data_ptr<int32_t>()[0] == 1);  // unchanged

    // ===================================================================
    // copy_ with dtype cast.
    // ===================================================================
    auto src = zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kInt));  // [0,1,2,3]
    auto dst = zt::empty({4}, zt::dtype(zt::kFloat));
    dst.copy_(src);
    for (int i = 0; i < 4; ++i)
        ZT_TEST(dst.data_ptr<float>()[i] == static_cast<float>(i));

    // ===================================================================
    // to(): dtype change returns a new tensor; original unchanged.
    // ===================================================================
    auto f = src.to(zt::kFloat);
    ZT_TEST(f.scalar_type() == zt::kFloat);
    ZT_TEST(src.scalar_type() == zt::kInt);
    ZT_TEST(f.data_ptr<float>()[2] == 2.0f);

    // ===================================================================
    // from_blob: does NOT own (no deleter).
    // ===================================================================
    std::vector<float> ext{10.f, 20.f, 30.f};
    auto wrapped = zt::from_blob(ext.data(), {3}, zt::dtype(zt::kFloat));
    ZT_TEST(wrapped.numel() == 3);
    ZT_TEST(wrapped.data_ptr<float>()[1] == 20.f);

    // ===================================================================
    // squeeze / unsqueeze / permute / flatten / slice.
    // ===================================================================
    auto s = zt::ones({1, 3, 1}, zt::dtype(zt::kInt));
    auto sq = s.squeeze();
    ZT_TEST(sq.dim() == 1 && sq.size(0) == 3);
    auto usq = zt::ones({3}, zt::dtype(zt::kInt)).unsqueeze(0);
    ZT_TEST(usq.dim() == 2 && usq.size(0) == 1 && usq.size(1) == 3);
    auto p = base.permute({1, 0});  // {3,2}, same as transpose for 2-D
    ZT_TEST(p.size(0) == 3 && p.size(1) == 2);
    auto fl = base.flatten();
    ZT_TEST(fl.dim() == 1 && fl.numel() == 6);
    auto sl = base.slice(0, 1, 2);  // row 1
    ZT_TEST(sl.size(0) == 1 && sl.size(1) == 3);
    ZT_TEST(sl.data_ptr<int32_t>()[0] == 3);

    // ===================================================================
    // Assignment semantics: shallow on lvalue.
    // ===================================================================
    auto x = zt::ones({2}, zt::dtype(zt::kInt));
    zt::Tensor y;  // default
    y = x;         // shallow: shares Blob
    ZT_TEST(y.data_ptr<int32_t>() == x.data_ptr<int32_t>());

    // ===================================================================
    // Phase-3: Fill kernel (contiguous fast path + strided Indexer path).
    // ===================================================================
    {
        auto m = zt::zeros({2, 3}, zt::dtype(zt::kFloat));
        m.fill_(7.0);  // contiguous -> std::fill_n fast path
        for (int i = 0; i < 6; ++i) ZT_TEST(m.data_ptr<float>()[i] == 7.0f);

        // Filling through a transposed (non-contiguous) view must reach every
        // element of the underlying storage via the Indexer's strided decode.
        auto base2 = zt::zeros({2, 3}, zt::dtype(zt::kInt));
        auto tv = base2.transpose();  // {3,2}, strides {1,3}, non-contiguous
        ZT_TEST(!tv.is_contiguous());
        tv.fill_(9);
        for (int i = 0; i < 6; ++i) ZT_TEST(base2.data_ptr<int32_t>()[i] == 9);
        tv.zero_();
        for (int i = 0; i < 6; ++i) ZT_TEST(base2.data_ptr<int32_t>()[i] == 0);
    }

    // ===================================================================
    // Phase-3: element-wise operators (arithmetic + comparisons).
    // Each result is bound to a named local BEFORE taking data_ptr(): the
    // pointer must outlive the temporary it reads from.
    // ===================================================================
    {
        // a = [[0,1,2],[3,4,5]] (int), b = all 10 (int).
        auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
        auto b = zt::full({2, 3}, zt::Scalar(10), zt::dtype(zt::kInt));

        // Tensor + Tensor (int) -> int.
        {
            auto r = a + b;  // [[10,11,12],[13,14,15]]
            ZT_TEST(r.scalar_type() == zt::kInt);
            const auto* p = r.data_ptr<int32_t>();
            ZT_TEST(p[0] == 10 && p[1] == 11 && p[5] == 15);
        }
        // Sub / mul.
        {
            auto r = a - b;  // [[-10,-9,-8],[-7,-6,-5]]
            const auto* p = r.data_ptr<int32_t>();
            ZT_TEST(p[0] == -10 && p[5] == -5);
        }
        {
            auto r = a * b;  // [[0,10,20],[30,40,50]]
            const auto* p = r.data_ptr<int32_t>();
            ZT_TEST(p[1] == 10 && p[5] == 50);
        }

        // Scalar operands (both orders) + unary neg.
        {
            auto r = a + 5;  // [[5,6,7],[8,9,10]]
            const auto* p = r.data_ptr<int32_t>();
            ZT_TEST(p[0] == 5 && p[5] == 10);
        }
        {
            auto r = 5 + a;
            const auto* p = r.data_ptr<int32_t>();
            ZT_TEST(p[0] == 5 && p[5] == 10);
        }
        {
            auto r = 5 - a;  // [[5,4,3],[2,1,0]]
            const auto* p = r.data_ptr<int32_t>();
            ZT_TEST(p[0] == 5 && p[1] == 4 && p[5] == 0);
        }
        {
            auto r = -a;  // [[0,-1,-2],[-3,-4,-5]]
            const auto* p = r.data_ptr<int32_t>();
            ZT_TEST(p[0] == 0 && p[1] == -1 && p[5] == -5);
        }

        // Broadcasting: {2,3} + {3}.
        {
            auto row = zt::full({3}, zt::Scalar(100), zt::dtype(zt::kInt));
            auto r = a + row;  // [[100,101,102],[103,104,105]]
            const auto* p = r.data_ptr<int32_t>();
            ZT_TEST(p[0] == 100 && p[2] == 102 && p[3] == 103 && p[5] == 105);
        }

        // Type promotion: int + double scalar -> Double.
        {
            auto af = a + 1.5;
            ZT_TEST(af.scalar_type() == zt::kDouble);
            ZT_TEST(af.data_ptr<double>()[0] == 1.5 &&
                    af.data_ptr<double>()[5] == 6.5);
        }

        // div: int / int -> Float (NumPy true division), exact values.
        {
            auto num = zt::full({3}, zt::Scalar(8), zt::dtype(zt::kInt));
            auto den = zt::full({3}, zt::Scalar(0), zt::dtype(zt::kInt));
            den.data_ptr<int32_t>()[0] = 2;
            den.data_ptr<int32_t>()[1] = 4;
            den.data_ptr<int32_t>()[2] = 8;  // [2,4,8]
            {
                auto r = num / den;  // [4,2,1]
                ZT_TEST(r.scalar_type() == zt::kFloat);
                const auto* rp = r.data_ptr<float>();
                ZT_TEST(rp[0] == 4.0f && rp[1] == 2.0f && rp[2] == 1.0f);
            }
            // Scalar / Tensor (the out-of-line operator).
            {
                auto r = zt::Scalar(8) / den;  // [4,2,1]
                ZT_TEST(r.scalar_type() == zt::kFloat);
                ZT_TEST(r.data_ptr<float>()[2] == 1.0f);
            }
        }

        // Comparisons -> Bool tensors.
        {
            auto c =
                zt::arange(1.0, 7.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
            {
                auto m = c > 3;  // [[F,F,F],[T,T,T]]
                ZT_TEST(m.scalar_type() == zt::kBool);
                const auto* mp = m.data_ptr<bool>();
                ZT_TEST(!mp[0] && !mp[2] && mp[3] && mp[5]);
            }
            {
                auto m = c == c;  // all true
                const auto* p = m.data_ptr<bool>();
                ZT_TEST(p[0] && p[5]);
            }
            {
                auto m = c != c;  // all false
                const auto* p = m.data_ptr<bool>();
                ZT_TEST(!p[0] && !p[5]);
            }
            {
                auto m = c < 4;  // [[T,T,T],[F,F,F]]
                const auto* p = m.data_ptr<bool>();
                ZT_TEST(p[0] && p[2] && !p[3] && !p[5]);
            }
            {
                // 4 >= c  <=>  c <= 4  -> [[T,T,T],[T,F,F]]
                auto m = 4 >= c;
                const auto* p = m.data_ptr<bool>();
                ZT_TEST(p[0] && p[3] && !p[4] && !p[5]);
            }
        }

        // Inplace + compound assignment.
        {
            auto x = zt::ones({3}, zt::dtype(zt::kInt));  // [1,1,1]
            x.add_(2);                                    // [3,3,3]
            ZT_TEST(x.data_ptr<int32_t>()[0] == 3);
            auto z = zt::full({3}, zt::Scalar(0), zt::dtype(zt::kInt));
            z.data_ptr<int32_t>()[0] = 1;
            z.data_ptr<int32_t>()[1] = 2;
            z.data_ptr<int32_t>()[2] = 3;  // [1,2,3]
            x.mul_(z);                     // [3,6,9]
            ZT_TEST(x.data_ptr<int32_t>()[2] == 9);
            x += 1;  // [4,7,10]
            ZT_TEST(x.data_ptr<int32_t>()[1] == 7);
            x -= z;  // [3,5,7]
            ZT_TEST(x.data_ptr<int32_t>()[2] == 7);
            x.neg_();  // [-3,-5,-7]
            ZT_TEST(x.data_ptr<int32_t>()[0] == -3);
        }

        // Non-contiguous (transposed) input: BinaryEW must decode strides.
        {
            auto m =
                zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
            auto mt = m.transpose();  // {3,2}, strides {1,3}, non-contiguous
            ZT_TEST(!mt.is_contiguous());
            auto mt2 = mt + mt;
            // mt = [[0,3],[1,4],[2,5]] -> mt+mt = [[0,6],[2,8],[4,10]]
            const auto* p = mt2.data_ptr<int32_t>();
            ZT_TEST(p[0] == 0 && p[1] == 6 && p[2] == 2 && p[3] == 8 &&
                    p[4] == 4 && p[5] == 10);
        }

        // Acceptance precursor (full ones+ones+sum lands with reductions).
        {
            auto m44 = zt::ones({4, 4}, zt::dtype(zt::kFloat)) +
                       zt::ones({4, 4}, zt::dtype(zt::kFloat));
            ZT_TEST(m44.scalar_type() == zt::kFloat);
            const auto* p = m44.data_ptr<float>();
            ZT_TEST(p[0] == 2.0f && p[15] == 2.0f);
        }
    }

    // ===================================================================
    // Phase-3: reductions (sum / mean / max / min), full + per-axis.
    // Values are cross-checked against NumPy semantics.
    // ===================================================================
    {
        // a = [[0,1,2],[3,4,5]] (int).
        auto a = zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});

        // Full reductions collapse every axis to a 0-d scalar.
        {
            auto s = a.sum();
            ZT_TEST(s.dim() == 0 && s.numel() == 1);
            ZT_TEST(s.scalar_type() == zt::kInt);  // sum preserves int
            ZT_TEST(s.item<int32_t>() == 15);      // 0+1+2+3+4+5
        }
        {
            ZT_TEST(a.min().item<int32_t>() == 0);
            ZT_TEST(a.max().item<int32_t>() == 5);
        }
        {
            // mean of an integer tensor -> Float (NumPy-friendly).
            auto m = a.mean();
            ZT_TEST(m.scalar_type() == zt::kFloat);
            ZT_TEST(m.item<float>() == 2.5f);  // 15 / 6
        }

        // Per-axis reductions.
        {
            auto s0 = a.sum(0);  // column sums -> [3,5,7]
            ZT_TEST(s0.dim() == 1 && s0.size(0) == 3);
            const auto* p = s0.data_ptr<int32_t>();
            ZT_TEST(p[0] == 3 && p[1] == 5 && p[2] == 7);
        }
        {
            auto s1 = a.sum(1);  // row sums -> [3,12]
            const auto* p = s1.data_ptr<int32_t>();
            ZT_TEST(p[0] == 3 && p[1] == 12);
        }
        {
            // keepdim retains the reduced axis as size 1.
            auto s0k = a.sum(0, /*keepdim=*/true);
            ZT_TEST(s0k.dim() == 2 && s0k.size(0) == 1 && s0k.size(1) == 3);
            ZT_TEST(s0k.data_ptr<int32_t>()[1] == 5);
        }
        {
            // mean over dim 1, integer input -> Float: [(0+1+2)/3, (3+4+5)/3].
            auto m1 = a.mean(1);
            ZT_TEST(m1.scalar_type() == zt::kFloat);
            const auto* p = m1.data_ptr<float>();
            ZT_TEST(p[0] == 1.0f && p[1] == 4.0f);
        }
        {
            auto mx0 = a.max(0);  // [3,4,5]
            auto mn1 = a.min(1);  // [0,3]
            const auto* mxp = mx0.data_ptr<int32_t>();
            const auto* mnp = mn1.data_ptr<int32_t>();
            ZT_TEST(mxp[0] == 3 && mxp[1] == 4 && mxp[2] == 5);
            ZT_TEST(mnp[0] == 0 && mnp[1] == 3);
        }

        // mean of a float tensor preserves dtype.
        {
            auto af =
                zt::arange(0.0, 4.0, 1.0, zt::dtype(zt::kFloat));  // [0,1,2,3]
            auto m = af.mean();
            ZT_TEST(m.scalar_type() == zt::kFloat);
            ZT_TEST(m.item<float>() == 1.5f);  // 6 / 4
        }

        // Reduction over a non-contiguous (transposed) input: the Indexer must
        // decode strides. mt = [[0,3],[1,4],[2,5]], sum(1) -> [3,5,7].
        {
            auto m =
                zt::arange(0.0, 6.0, 1.0, zt::dtype(zt::kInt)).reshape({2, 3});
            auto mt = m.transpose();
            ZT_TEST(!mt.is_contiguous());
            auto s = mt.sum(1);
            const auto* p = s.data_ptr<int32_t>();
            ZT_TEST(p[0] == 3 && p[1] == 5 && p[2] == 7);
        }

        // Negative dim indexing: sum({-1}) == sum({1}). Bind to a named local
        // before taking data_ptr() (the temporary must outlive the pointer).
        {
            auto s = a.sum({-1});
            const auto* p = s.data_ptr<int32_t>();
            ZT_TEST(p[0] == 3 && p[1] == 12);
        }
    }

    // ===================================================================
    // Phase-3 acceptance: ones({4,4}).add(ones({4,4})).sum() == 32.
    // ===================================================================
    {
        const auto total = zt::ones({4, 4}, zt::dtype(zt::kFloat))
                               .add(zt::ones({4, 4}, zt::dtype(zt::kFloat)))
                               .sum();
        ZT_TEST(total.dim() == 0);
        ZT_TEST(total.item<float>() == 32.0f);
    }

    std::printf("OK: phase-3 sanity tests passed\n");
    return 0;
}
