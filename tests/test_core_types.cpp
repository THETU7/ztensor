// tests/test_core_types.cpp
//
// Unit tests for ztensor's phase-1 core type infrastructure:
//   ScalarType  — element size, type traits, promotion, categorization
//   Device      — construction, comparison, string conversion
//   SmallVector — small-buffer-optimized vector
//   ArrayRef    — non-owning array reference with implicit construction
//   Scalar      — type-erased scalar value
//   TensorKey   — indexing key variant (Index, Slice, Tensor)
//   TensorOptions — dtype/device option bundle

#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "ztensor/zt/ArrayRef.h"
#include "ztensor/zt/Device.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/SmallVector.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/TensorKey.h"
#include "ztensor/zt/TensorOptions.h"

#include <gtest/gtest.h>

// ===========================================================================
// ScalarType — element sizes
// ===========================================================================
TEST(ScalarType, ElementSizes) {
    EXPECT_EQ(zt::elementSize(zt::kByte), 1u);
    EXPECT_EQ(zt::elementSize(zt::kChar), 1u);
    EXPECT_EQ(zt::elementSize(zt::kBool), 1u);
    EXPECT_EQ(zt::elementSize(zt::kShort), 2u);
    EXPECT_EQ(zt::elementSize(zt::kHalf), 2u);
    EXPECT_EQ(zt::elementSize(zt::kBFloat16), 2u);
    EXPECT_EQ(zt::elementSize(zt::kInt), 4u);
    EXPECT_EQ(zt::elementSize(zt::kFloat), 4u);
    EXPECT_EQ(zt::elementSize(zt::kLong), 8u);
    EXPECT_EQ(zt::elementSize(zt::kDouble), 8u);
    EXPECT_EQ(zt::elementSize(zt::kUndefined), 0u);
}

// ===========================================================================
// ScalarType — type traits (compile-time mappings)
// ===========================================================================
TEST(ScalarType, CppTypeToScalarType) {
    EXPECT_EQ((zt::CppTypeToScalarType<uint8_t>::value), zt::kByte);
    EXPECT_EQ((zt::CppTypeToScalarType<int8_t>::value), zt::kChar);
    EXPECT_EQ((zt::CppTypeToScalarType<int16_t>::value), zt::kShort);
    EXPECT_EQ((zt::CppTypeToScalarType<int32_t>::value), zt::kInt);
    EXPECT_EQ((zt::CppTypeToScalarType<int64_t>::value), zt::kLong);
    EXPECT_EQ((zt::CppTypeToScalarType<float>::value), zt::kFloat);
    EXPECT_EQ((zt::CppTypeToScalarType<double>::value), zt::kDouble);
    EXPECT_EQ((zt::CppTypeToScalarType<bool>::value), zt::kBool);

    // Verify static_asserts compile (they must, or the TU won't build).
    static_assert(
        std::is_same<zt::ScalarTypeToCppType<zt::kByte>::type, uint8_t>::value,
        "");
    static_assert(
        std::is_same<zt::ScalarTypeToCppType<zt::kLong>::type, int64_t>::value,
        "");
    static_assert(
        std::is_same<zt::ScalarTypeToCppType<zt::kFloat>::type, float>::value,
        "");
    static_assert(
        std::is_same<zt::ScalarTypeToCppType<zt::kBool>::type, bool>::value,
        "");
}

// ===========================================================================
// ScalarType — categorization
// ===========================================================================
TEST(ScalarType, Categorization) {
    // Integral types.
    EXPECT_TRUE(zt::isIntegralType(zt::kByte));
    EXPECT_TRUE(zt::isIntegralType(zt::kChar));
    EXPECT_TRUE(zt::isIntegralType(zt::kShort));
    EXPECT_TRUE(zt::isIntegralType(zt::kInt));
    EXPECT_TRUE(zt::isIntegralType(zt::kLong));
    EXPECT_FALSE(zt::isIntegralType(zt::kFloat));
    EXPECT_FALSE(zt::isIntegralType(zt::kBool));

    // Floating types.
    EXPECT_TRUE(zt::isFloatingType(zt::kHalf));
    EXPECT_TRUE(zt::isFloatingType(zt::kBFloat16));
    EXPECT_TRUE(zt::isFloatingType(zt::kFloat));
    EXPECT_TRUE(zt::isFloatingType(zt::kDouble));
    EXPECT_FALSE(zt::isFloatingType(zt::kInt));
    EXPECT_FALSE(zt::isFloatingType(zt::kLong));

    // Signed types.
    EXPECT_TRUE(zt::isSignedType(zt::kChar));
    EXPECT_TRUE(zt::isSignedType(zt::kShort));
    EXPECT_TRUE(zt::isSignedType(zt::kInt));
    EXPECT_TRUE(zt::isSignedType(zt::kLong));
    EXPECT_TRUE(zt::isSignedType(zt::kHalf));
    EXPECT_TRUE(zt::isSignedType(zt::kBFloat16));
    EXPECT_TRUE(zt::isSignedType(zt::kFloat));
    EXPECT_TRUE(zt::isSignedType(zt::kDouble));
    EXPECT_FALSE(zt::isSignedType(zt::kByte));
    EXPECT_FALSE(zt::isSignedType(zt::kBool));

    // Boolean.
    EXPECT_TRUE(zt::isBooleanType(zt::kBool));
    EXPECT_FALSE(zt::isBooleanType(zt::kInt));

    // ScalarTypeCode.
    EXPECT_EQ(zt::scalarTypeCode(zt::kBool), zt::ScalarTypeCode::Bool);
    EXPECT_EQ(zt::scalarTypeCode(zt::kInt), zt::ScalarTypeCode::Int);
    EXPECT_EQ(zt::scalarTypeCode(zt::kByte), zt::ScalarTypeCode::UInt);
    EXPECT_EQ(zt::scalarTypeCode(zt::kFloat), zt::ScalarTypeCode::Float);
    EXPECT_EQ(zt::scalarTypeCode(zt::kUndefined),
              zt::ScalarTypeCode::Undefined);
}

// ===========================================================================
// ScalarType — toString
// ===========================================================================
TEST(ScalarType, ToString) {
    EXPECT_EQ(zt::toString(zt::kUndefined), "Undefined");
    EXPECT_EQ(zt::toString(zt::kByte), "UInt8");
    EXPECT_EQ(zt::toString(zt::kChar), "Int8");
    EXPECT_EQ(zt::toString(zt::kShort), "Int16");
    EXPECT_EQ(zt::toString(zt::kInt), "Int32");
    EXPECT_EQ(zt::toString(zt::kLong), "Int64");
    EXPECT_EQ(zt::toString(zt::kHalf), "Float16");
    EXPECT_EQ(zt::toString(zt::kBFloat16), "BFloat16");
    EXPECT_EQ(zt::toString(zt::kFloat), "Float32");
    EXPECT_EQ(zt::toString(zt::kDouble), "Float64");
    EXPECT_EQ(zt::toString(zt::kBool), "Bool");
}

// ===========================================================================
// ScalarType — canCast
// ===========================================================================
TEST(ScalarType, CanCast) {
    // Same type always ok.
    EXPECT_TRUE(zt::canCast(zt::kInt, zt::kInt));
    EXPECT_TRUE(zt::canCast(zt::kFloat, zt::kFloat));

    // Undefined never ok.
    EXPECT_FALSE(zt::canCast(zt::kInt, zt::kUndefined));
    EXPECT_FALSE(zt::canCast(zt::kUndefined, zt::kInt));

    // Same category: wider ok, narrower not.
    EXPECT_TRUE(zt::canCast(zt::kInt, zt::kLong));
    EXPECT_FALSE(zt::canCast(zt::kLong, zt::kInt));
    EXPECT_TRUE(zt::canCast(zt::kFloat, zt::kDouble));
    EXPECT_FALSE(zt::canCast(zt::kDouble, zt::kFloat));

    // Float from int: allowed.
    EXPECT_TRUE(zt::canCast(zt::kInt, zt::kFloat));
    EXPECT_TRUE(zt::canCast(zt::kByte, zt::kDouble));

    // Int from float: not allowed.
    EXPECT_FALSE(zt::canCast(zt::kFloat, zt::kInt));
    EXPECT_FALSE(zt::canCast(zt::kDouble, zt::kLong));
}

// ===========================================================================
// ScalarType — promoteTypes
// ===========================================================================
TEST(ScalarType, PromoteTypes) {
    // Same category: wider wins.
    EXPECT_EQ(zt::promoteTypes(zt::kInt, zt::kLong), zt::kLong);
    EXPECT_EQ(zt::promoteTypes(zt::kFloat, zt::kDouble), zt::kDouble);

    // Mixed int/float -> float.
    EXPECT_EQ(zt::promoteTypes(zt::kInt, zt::kFloat), zt::kFloat);
    EXPECT_EQ(zt::promoteTypes(zt::kLong, zt::kDouble), zt::kDouble);
    EXPECT_EQ(zt::promoteTypes(zt::kShort, zt::kHalf), zt::kFloat);

    // Bool + int -> int.
    EXPECT_EQ(zt::promoteTypes(zt::kBool, zt::kInt), zt::kInt);

    // Undefined passthrough.
    EXPECT_EQ(zt::promoteTypes(zt::kUndefined, zt::kInt), zt::kInt);
    EXPECT_EQ(zt::promoteTypes(zt::kFloat, zt::kUndefined), zt::kFloat);

    // Symmetry.
    EXPECT_EQ(zt::promoteTypes(zt::kInt, zt::kFloat),
              zt::promoteTypes(zt::kFloat, zt::kInt));

    // Int + Byte -> wider int.
    EXPECT_EQ(zt::promoteTypes(zt::kByte, zt::kInt), zt::kInt);

    // Double dominates.
    EXPECT_EQ(zt::promoteTypes(zt::kHalf, zt::kDouble), zt::kDouble);
}

// ===========================================================================
// Device — construction and query
// ===========================================================================
TEST(Device, Construction) {
    // Default device is CPU.
    zt::Device d0;
    EXPECT_TRUE(d0.is_cpu());
    EXPECT_FALSE(d0.is_cuda());

    // Explicit CPU.
    zt::Device cpu("cpu");
    EXPECT_TRUE(cpu.is_cpu());
    EXPECT_EQ(cpu.string(), "cpu");
    EXPECT_EQ(cpu.index(), -1);

    // CUDA with index.
    zt::Device cuda0("cuda:0");
    EXPECT_TRUE(cuda0.is_cuda());
    EXPECT_EQ(cuda0.string(), "cuda:0");
    EXPECT_EQ(cuda0.index(), 0);

    zt::Device cuda1("cuda:1");
    EXPECT_EQ(cuda1.index(), 1);
    EXPECT_EQ(cuda1.string(), "cuda:1");

    // "cuda" without index defaults to -1 (current/default device).
    zt::Device cuda_default("cuda");
    EXPECT_TRUE(cuda_default.is_cuda());
    EXPECT_EQ(cuda_default.index(), -1);

    // kCPU / kCUDA constants.
    EXPECT_TRUE(zt::Device(zt::kCPU).is_cpu());
    EXPECT_TRUE(zt::Device(zt::kCUDA).is_cuda());
}

TEST(Device, Comparison) {
    zt::Device cpu("cpu");
    zt::Device cpu2("cpu");
    zt::Device cuda0("cuda:0");
    zt::Device cuda1("cuda:1");
    zt::Device cuda0_again("cuda:0");

    EXPECT_EQ(cpu, cpu2);
    EXPECT_EQ(cuda0, cuda0_again);
    EXPECT_NE(cpu, cuda0);
    EXPECT_NE(cuda0, cuda1);
}

// A "current/default" device (index -1) compares equal to any same-type device
// — the wildcard documented in AGENTS.md ("Device equality treats index -1 as
// a wildcard"). cuda() (index -1) and to("cuda:0") (index 0) must interoperate.
TEST(Device, WildcardEquality) {
    zt::Device cuda_default("cuda");  // index -1
    zt::Device cuda0("cuda:0");       // index 0
    zt::Device cuda1("cuda:1");       // index 1
    EXPECT_EQ(cuda_default, cuda0);
    EXPECT_EQ(cuda_default, cuda1);
    EXPECT_EQ(cuda0, cuda_default);  // symmetric
    // CPU default (index -1) likewise matches an explicit CPU.
    EXPECT_EQ(zt::Device("cpu"), zt::Device(zt::kCPU));
}

// Malformed device strings throw std::invalid_argument (Device.cpp parser).
TEST(Device, StringParseErrors) {
    EXPECT_THROW(zt::Device(""), std::invalid_argument);
    EXPECT_THROW(zt::Device("foo"), std::invalid_argument);      // unknown type
    EXPECT_THROW(zt::Device("cuda:"), std::invalid_argument);    // missing idx
    EXPECT_THROW(zt::Device("cuda:-1"), std::invalid_argument);  // negative idx
    EXPECT_THROW(zt::Device("cuda:abc"), std::invalid_argument);  // non-numeric
    // A valid construction must not throw.
    EXPECT_NO_THROW(zt::Device("cuda:0"));
}

// ===========================================================================
// SmallVector — small-buffer optimization
// ===========================================================================
TEST(SmallVector, Basic) {
    zt::SmallVector<int, 4> sv;
    EXPECT_TRUE(sv.empty());
    EXPECT_EQ(sv.size(), 0u);

    sv.push_back(10);
    sv.push_back(20);
    sv.push_back(30);
    EXPECT_EQ(sv.size(), 3u);
    EXPECT_EQ(sv[0], 10);
    EXPECT_EQ(sv[1], 20);
    EXPECT_EQ(sv[2], 30);

    // front / back.
    EXPECT_EQ(sv.front(), 10);
    EXPECT_EQ(sv.back(), 30);
}

TEST(SmallVector, InitList) {
    zt::SmallVector<int64_t, 4> sv{1, 2, 3};
    EXPECT_EQ(sv.size(), 3u);
    EXPECT_EQ(sv[2], 3);
    sv.push_back(4);
    EXPECT_EQ(sv.size(), 4u);
    EXPECT_EQ(sv[3], 4);
}

TEST(SmallVector, IteratorAndRangeFor) {
    zt::SmallVector<int, 4> sv{10, 20, 30};
    int sum = 0;
    for (int v : sv) sum += v;
    EXPECT_EQ(sum, 60);

    // Mutable via iterator.
    for (int& v : sv) v *= 2;
    EXPECT_EQ(sv[0], 20);
    EXPECT_EQ(sv[1], 40);
    EXPECT_EQ(sv[2], 60);
}

TEST(SmallVector, DataAndSize) {
    zt::SmallVector<int64_t, 4> sv{5, 6, 7};
    const int64_t* p = sv.data();
    EXPECT_EQ(p[0], 5);
    EXPECT_EQ(p[2], 7);
}

TEST(SmallVector, PopBack) {
    zt::SmallVector<int, 4> sv{1, 2, 3};
    sv.pop_back();
    EXPECT_EQ(sv.size(), 2u);
    EXPECT_EQ(sv[0], 1);
    EXPECT_EQ(sv[1], 2);
}

TEST(SmallVector, BeyondInlineCapacity) {
    // Exceeding the inline capacity (4) forces heap allocation; must still
    // work.
    zt::SmallVector<int, 4> sv;
    for (int i = 0; i < 10; ++i) sv.push_back(i);
    EXPECT_EQ(sv.size(), 10u);
    for (int i = 0; i < 10; ++i) EXPECT_EQ(sv[i], i);
}

TEST(SmallVector, Clear) {
    zt::SmallVector<int, 4> sv{1, 2, 3};
    sv.clear();
    EXPECT_TRUE(sv.empty());
    EXPECT_EQ(sv.size(), 0u);
}

TEST(SmallVector, Resize) {
    zt::SmallVector<int, 4> sv;
    sv.resize(5, 99);
    EXPECT_EQ(sv.size(), 5u);
    for (int i = 0; i < 5; ++i) EXPECT_EQ(sv[i], 99);

    // Shrink.
    sv.resize(2);
    EXPECT_EQ(sv.size(), 2u);
    EXPECT_EQ(sv[0], 99);
    EXPECT_EQ(sv[1], 99);
}

TEST(SmallVector, CopyAndMove) {
    zt::SmallVector<int, 4> a{1, 2, 3};
    zt::SmallVector<int, 4> b = a;  // copy
    EXPECT_EQ(b.size(), 3u);
    EXPECT_EQ(b[2], 3);
    b[0] = 99;
    EXPECT_EQ(a[0], 1);  // independent copy

    zt::SmallVector<int, 4> c = std::move(b);  // move
    EXPECT_EQ(c.size(), 3u);
    EXPECT_EQ(c[0], 99);
}

TEST(SmallVector, Equality) {
    zt::SmallVector<int, 4> a{1, 2, 3};
    zt::SmallVector<int, 4> b{1, 2, 3};
    zt::SmallVector<int, 4> c{1, 2, 4};
    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
}

// ===========================================================================
// ArrayRef — non-owning view of contiguous data
// ===========================================================================
TEST(ArrayRef, ImplicitFromVector) {
    std::vector<int64_t> v{1, 2, 3, 4};
    zt::IntArrayRef ref = v;
    EXPECT_EQ(ref.size(), 4u);
    EXPECT_EQ(ref[0], 1);
    EXPECT_EQ(ref[3], 4);
}

TEST(ArrayRef, ExplicitFromPointerAndSize) {
    int64_t data[] = {100, 200, 300};
    zt::IntArrayRef ref(data, 3);
    EXPECT_EQ(ref.size(), 3u);
    EXPECT_EQ(ref[1], 200);
}

TEST(ArrayRef, Iteration) {
    std::vector<int64_t> v{0, 1, 2, 3, 4};
    zt::IntArrayRef ref = v;
    int64_t sum = 0;
    for (int64_t x : ref) sum += x;
    EXPECT_EQ(sum, 10);
}

TEST(ArrayRef, Empty) {
    zt::IntArrayRef ref;
    EXPECT_TRUE(ref.empty());
    EXPECT_EQ(ref.size(), 0u);
}

TEST(ArrayRef, Equality) {
    std::vector<int64_t> a{1, 2, 3};
    std::vector<int64_t> b{1, 2, 3};
    std::vector<int64_t> c{1, 2, 4};
    EXPECT_EQ(zt::IntArrayRef(a), zt::IntArrayRef(b));
    EXPECT_NE(zt::IntArrayRef(a), zt::IntArrayRef(c));
    EXPECT_NE(zt::IntArrayRef(a), zt::IntArrayRef());
}

TEST(ArrayRef, Slice) {
    std::vector<int64_t> v{10, 20, 30, 40, 50};
    zt::IntArrayRef ref = v;
    auto s = ref.slice(1, 2);
    EXPECT_EQ(s.size(), 2u);
    EXPECT_EQ(s[0], 20);
    EXPECT_EQ(s[1], 30);
}

TEST(ArrayRef, DropFrontBack) {
    std::vector<int64_t> v{10, 20, 30, 40};
    zt::IntArrayRef ref = v;
    auto df = ref.drop_front(1);
    EXPECT_EQ(df.size(), 3u);
    EXPECT_EQ(df[0], 20);

    auto db = ref.drop_back(1);
    EXPECT_EQ(db.size(), 3u);
    EXPECT_EQ(db[2], 30);
}

// ===========================================================================
// Scalar — type-erased numeric value
// ===========================================================================
TEST(Scalar, IntConstruction) {
    zt::Scalar s(42);
    // int literal (int) -> ScalarType::Int (the Scalar(int) overload)
    EXPECT_EQ(s.type(), zt::kInt);
    EXPECT_EQ(s.toInt64(), 42);
    EXPECT_EQ(s.toDouble(), 42.0);
    EXPECT_TRUE(s.isIntegral());
    EXPECT_FALSE(s.isFloatingPoint());
}

TEST(Scalar, Int64Construction) {
    zt::Scalar s(static_cast<int64_t>(999));
    EXPECT_EQ(s.type(), zt::kLong);
    EXPECT_EQ(s.toInt64(), 999);
}

TEST(Scalar, DoubleConstruction) {
    zt::Scalar s(3.14);
    EXPECT_EQ(s.type(), zt::kDouble);
    EXPECT_DOUBLE_EQ(s.toDouble(), 3.14);
    EXPECT_TRUE(s.isFloatingPoint());
    EXPECT_FALSE(s.isIntegral());
}

TEST(Scalar, FloatConstruction) {
    zt::Scalar s(2.5f);
    EXPECT_EQ(s.type(), zt::kFloat);
    EXPECT_DOUBLE_EQ(s.toDouble(), 2.5);
    EXPECT_EQ(s.toInt64(), 2);
}

TEST(Scalar, BoolConstruction) {
    zt::Scalar t(true);
    EXPECT_EQ(t.type(), zt::kBool);
    EXPECT_TRUE(t.toBool());

    zt::Scalar f(false);
    EXPECT_FALSE(f.toBool());
}

TEST(Scalar, DefaultConstruction) {
    zt::Scalar s;  // default: 0 as Long
    EXPECT_EQ(s.type(), zt::kLong);
    EXPECT_EQ(s.toInt64(), 0);
}

// ===========================================================================
// TensorKey — indexing key variant
// ===========================================================================
TEST(TensorKey, IndexKey) {
    zt::TensorKey k = zt::Index(3);
    EXPECT_TRUE(k.IsIndex());
    EXPECT_FALSE(k.IsSlice());
    EXPECT_FALSE(k.IsTensor());
    EXPECT_EQ(k.GetIndex(), 3);

    // Negative index.
    zt::TensorKey kn = zt::Index(-1);
    EXPECT_EQ(kn.GetIndex(), -1);
}

TEST(TensorKey, SliceKey) {
    zt::TensorKey k = zt::Slice(0, 5, 2);
    EXPECT_TRUE(k.IsSlice());
    EXPECT_FALSE(k.IsIndex());
    EXPECT_FALSE(k.IsTensor());
    const auto& s = k.GetSlice();
    EXPECT_EQ(s.start.value(), 0);
    EXPECT_EQ(s.stop.value(), 5);
    EXPECT_EQ(s.step.value(), 2);
}

TEST(TensorKey, SliceWithDefaults) {
    // step defaults to nullopt (resolved later as 1).
    zt::TensorKey k = zt::Slice(0, zt::None);
    const auto& s = k.GetSlice();
    EXPECT_EQ(s.start.value(), 0);
    EXPECT_FALSE(s.stop.has_value());
    EXPECT_FALSE(s.step.has_value());
}

// Wrong-mode accessor throws (ZT_CHECK → std::runtime_error). Today's tests
// only exercise the happy path; these lock the contract.
TEST(TensorKey, WrongModeAccessorThrows) {
    zt::TensorKey idx = zt::Index(3);
    EXPECT_THROW(idx.GetSlice(), std::runtime_error);
    EXPECT_THROW(idx.GetTensor(), std::runtime_error);

    zt::TensorKey sl = zt::Slice(0, 5);
    EXPECT_THROW(sl.GetIndex(), std::runtime_error);
    EXPECT_THROW(sl.GetTensor(), std::runtime_error);

    zt::TensorKey tk =
        zt::TensorKey::Tensor(zt::ones({2}, zt::dtype(zt::kLong)));
    EXPECT_THROW(tk.GetIndex(), std::runtime_error);
    EXPECT_THROW(tk.GetSlice(), std::runtime_error);
    // Happy path: GetTensor returns the held tensor.
    EXPECT_NO_THROW(tk.GetTensor());
}

TEST(SliceSpec, ResolvePositiveStep) {
    // step=2, start defaults to 0, stop defaults to dim_size.
    zt::SliceSpec spec{zt::None, zt::None, 2};
    auto r = zt::InstantiateSlice(spec, 10);
    EXPECT_EQ(r.start, 0);
    EXPECT_EQ(r.stop, 10);
    EXPECT_EQ(r.step, 2);
}

TEST(SliceSpec, ResolveExplicit) {
    zt::SliceSpec spec{1, 5, 1};
    auto r = zt::InstantiateSlice(spec, 10);
    EXPECT_EQ(r.start, 1);
    EXPECT_EQ(r.stop, 5);
    EXPECT_EQ(r.step, 1);
}

TEST(SliceSpec, ResolveNegativeStart) {
    // Negative start wraps: -2 on dim 10 -> 8.
    zt::SliceSpec spec{-2, zt::None, 1};
    auto r = zt::InstantiateSlice(spec, 10);
    EXPECT_EQ(r.start, 8);
}

TEST(SliceSpec, ResolveNegativeStep) {
    // Negative step: start defaults to dim_size - 1.
    zt::SliceSpec spec{zt::None, zt::None, -1};
    auto r = zt::InstantiateSlice(spec, 10);
    EXPECT_EQ(r.start, 9);
    EXPECT_EQ(r.step, -1);
}

// ===========================================================================
// TensorOptions — default construction and overrides
// ===========================================================================
TEST(TensorOptions, Defaults) {
    zt::TensorOptions opts;
    EXPECT_EQ(opts.dtype(), zt::kFloat);
    EXPECT_TRUE(opts.device().is_cpu());
}

TEST(TensorOptions, DeviceOverride) {
    auto opts = zt::TensorOptions().device(zt::Device("cuda:0"));
    EXPECT_TRUE(opts.device().is_cuda());
    EXPECT_EQ(opts.device().index(), 0);
}

TEST(TensorOptions, DtypeOverride) {
    auto opts = zt::TensorOptions().dtype(zt::kInt);
    EXPECT_EQ(opts.dtype(), zt::kInt);
}

TEST(TensorOptions, ChainedOverrides) {
    auto opts =
        zt::TensorOptions().dtype(zt::kDouble).device(zt::Device("cpu"));
    EXPECT_EQ(opts.dtype(), zt::kDouble);
    EXPECT_TRUE(opts.device().is_cpu());
}
