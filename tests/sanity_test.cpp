// tests/sanity_test.cpp
//
// Phase-1 sanity test. Minimal (no GoogleTest yet): uses simple assertions
// and returns non-zero on failure. Later phases will introduce a real test
// framework.

#include <cassert>
#include <cstdio>
#include <vector>

#include "ztensor/zt/ArrayRef.h"
#include "ztensor/zt/Device.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/SmallVector.h"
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

    // ---- ScalarType ----
    ZT_TEST(zt::elementSize(zt::kFloat) == 4);
    ZT_TEST(zt::elementSize(zt::kLong) == 8);
    ZT_TEST(zt::elementSize(zt::kBool) == 1);
    ZT_TEST(zt::isFloatingType(zt::kDouble));
    ZT_TEST(zt::isIntegralType(zt::kInt));
    ZT_TEST(!zt::isIntegralType(zt::kFloat));
    ZT_TEST(zt::CppTypeToScalarType<float>::value == zt::kFloat);
    static_assert(
        std::is_same<zt::ScalarTypeToCppType<zt::kLong>::type, int64_t>::value,
        "scalar<->cpp type mapping");

    // ---- promoteTypes ----
    ZT_TEST(zt::promoteTypes(zt::kInt, zt::kLong) == zt::kLong);
    ZT_TEST(zt::promoteTypes(zt::kFloat, zt::kInt) == zt::kFloat);
    ZT_TEST(zt::promoteTypes(zt::kFloat, zt::kDouble) == zt::kDouble);

    // ---- Scalar ----
    zt::Scalar s_int = 42;
    zt::Scalar s_dbl = 3.5;
    ZT_TEST(s_int.toInt64() == 42);
    ZT_TEST(s_dbl.toDouble() == 3.5);
    ZT_TEST(s_int.isIntegral());
    ZT_TEST(s_dbl.isFloatingPoint());

    // ---- Device ----
    ZT_TEST(zt::Device("cpu").type() == zt::kCPU);
    ZT_TEST(zt::Device("cuda:1").index() == 1);
    ZT_TEST(zt::Device("CUDA:2").is_cuda());
    ZT_TEST(zt::Device("cpu").string() == "cpu");
    ZT_TEST(zt::Device("cuda:0").string() == "cuda:0");

    // ---- TensorOptions ----
    const auto opts = zt::TensorOptions().dtype(zt::kInt).device("cuda:0");
    ZT_TEST(opts.dtype() == zt::kInt);
    ZT_TEST(opts.device().is_cuda());

    const auto merged =
        zt::TensorOptions().device("cpu").merge(zt::dtype(zt::kDouble));
    ZT_TEST(merged.dtype() == zt::kDouble);
    ZT_TEST(merged.device().is_cpu());

    // ---- SmallVector ----
    zt::SmallVector<int64_t, 4> sv{1, 2, 3};
    sv.push_back(4);
    ZT_TEST(sv.size() == 4);
    ZT_TEST(sv[3] == 4);
    sv.resize(2);
    ZT_TEST(sv.size() == 2);
    sv.resize(100, 7);
    ZT_TEST(sv.size() == 100 && sv[99] == 7);

    // ---- ArrayRef ----
    const std::vector<int64_t> v{10, 20, 30};
    const zt::IntArrayRef ref(v);
    ZT_TEST(ref.size() == 3);
    ZT_TEST(ref[1] == 20);
    ZT_TEST(ref.slice(1, 2)[0] == 20);

    std::printf("OK: sanity tests passed\n");
    return 0;
}
