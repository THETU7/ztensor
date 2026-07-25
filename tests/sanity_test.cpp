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

    std::printf("OK: phase-2 sanity tests passed\n");
    return 0;
}
