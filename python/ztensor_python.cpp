// python/ztensor_python.cpp
//
// §8.6.F Python bindings for ztensor via pybind11.
//
// Exposes `import ztensor` with a PyTorch-flavored API:
//   - zt::Tensor as py::class_ (held by value — shallow copy cheap)
//   - Factory functions (empty/zeros/ones/arange/...)
//   - Python operator overloading (+, -, *, /, @, ==, <, ...)
//   - __getitem__ / __setitem__ translating Python int/slice/None/Ellipsis
//     into std::vector<zt::TensorKey>
//   - __dlpack__ / __dlpack_device__ for zero-copy NumPy/PyTorch interop
//   - §8.6.A–E operator coverage (unary/binary math, reductions, scans, matmul)

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "ztensor/zt/Device.h"
#include "ztensor/zt/dlpack.h"
#include "ztensor/zt/Generator.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/TensorFactories.h"
#include "ztensor/zt/TensorKey.h"
#include "ztensor/zt/TensorOptions.h"

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// =============================================================================
// pybind11 type caster for zt::Scalar — enables auto-conversion between
// Python int/float/bool and zt::Scalar at call time (not for default args).
// =============================================================================
namespace pybind11 {
namespace detail {
template<>
struct type_caster<zt::Scalar> {
    PYBIND11_TYPE_CASTER(zt::Scalar, const_name("Scalar"));

    bool load(handle src, bool /*convert*/) {
        if (::pybind11::isinstance<py::bool_>(src)) {
            value = zt::Scalar(::pybind11::cast<bool>(src));
            return true;
        }
        if (::pybind11::isinstance<py::int_>(src)) {
            value = zt::Scalar(::pybind11::cast<int64_t>(src));
            return true;
        }
        if (::pybind11::isinstance<py::float_>(src)) {
            value = zt::Scalar(::pybind11::cast<double>(src));
            return true;
        }
        return false;
    }

    static handle cast(zt::Scalar* src,
                       return_value_policy /*policy*/,
                       handle /*parent*/) {
        if (src->isFloatingPoint())
            return py::float_(src->toDouble()).release();
        if (src->type() == zt::ScalarType::Bool)
            return py::bool_(src->toBool()).release();
        return py::int_(src->toInt64()).release();
    }
};
}  // namespace detail
}  // namespace pybind11

// =============================================================================
// Helpers
// =============================================================================

/// Convert a Python sequence (tuple/list) into a zt::SmallVector<int64_t, 4>.
static zt::SmallVector<int64_t, 4> py_to_shape(py::handle obj) {
    zt::SmallVector<int64_t, 4> v;
    if (obj.is_none()) return v;
    // Accept a single int (e.g. sum(0) = reduce dim 0).
    if (py::isinstance<py::int_>(obj)) {
        v.push_back(py::cast<int64_t>(obj));
        return v;
    }
    try {
        for (auto item : py::reinterpret_borrow<py::sequence>(obj))
            v.push_back(py::cast<int64_t>(item));
    } catch (const py::cast_error&) {
        v.push_back(py::cast<int64_t>(obj));
    }
    return v;
}

/// Build a TensorOptions from Python kwargs. Consumes `dtype` and `device`
/// keys if present. Leftover keys are ignored by callers.
static zt::TensorOptions make_options(py::kwargs& kw) {
    zt::TensorOptions opts;
    if (kw.contains("dtype")) {
        opts = opts.dtype(py::cast<zt::ScalarType>(kw["dtype"]));
        PyDict_DelItemString(kw.ptr(), "dtype");  // NOLINT
    }
    if (kw.contains("device")) {
        auto dev = kw["device"];
        if (py::isinstance<py::str>(dev)) {
            opts = opts.device(py::cast<std::string>(dev));
        } else {
            opts = opts.device(py::cast<zt::Device>(dev));
        }
        PyDict_DelItemString(kw.ptr(), "device");  // NOLINT
    }
    return opts;
}

/// Convert a single Python subscript element into one TensorKey.
static zt::TensorKey py_to_single_key(py::handle key) {
    if (key.is(py::ellipsis())) return zt::TensorKey::Ellipsis();
    if (key.is_none()) return zt::TensorKey::NewAxis();
    if (py::isinstance<py::int_>(key))
        return zt::TensorKey::Index(py::cast<int64_t>(key));
    if (py::isinstance<py::slice>(key)) {
        auto s = py::reinterpret_borrow<py::object>(key);
        auto to_opt = [](py::object o) -> std::optional<int64_t> {
            if (o.is_none()) return std::nullopt;
            return py::cast<int64_t>(o);
        };
        return zt::TensorKey::Slice(zt::SliceSpec{
            to_opt(s.attr("start")),
            to_opt(s.attr("stop")),
            to_opt(s.attr("step")),
        });
    }
    try {
        return zt::TensorKey::Tensor(py::cast<zt::Tensor>(key));
    } catch (const py::cast_error&) {
    }
    throw py::index_error(
        "Unsupported index key type; expected int, slice, None, ..., or "
        "Tensor");
}

/// Convert a Python subscript (int / slice / tuple / None / ... / Tensor) into
/// a std::vector<TensorKey> suitable for Tensor::index().
static std::vector<zt::TensorKey> py_to_tensor_keys(py::handle key) {
    std::vector<zt::TensorKey> keys;
    if (py::isinstance<py::tuple>(key)) {
        for (auto item : py::reinterpret_borrow<py::tuple>(key))
            keys.push_back(py_to_single_key(item));
    } else {
        keys.push_back(py_to_single_key(key));
    }
    return keys;
}

// =============================================================================
// DLPack capsule support
// =============================================================================

static void dlpack_capsule_deleter(PyObject* cap) {
    if (!PyCapsule_IsValid(cap, "dltensor_versioned")) return;
    auto* dlmt = static_cast<DLManagedTensorVersioned*>(
        PyCapsule_GetPointer(cap, "dltensor_versioned"));
    if (dlmt != nullptr && dlmt->deleter != nullptr) {
        dlmt->deleter(dlmt);
    }
}

// =============================================================================
// Helper: extract a Scalar from a Python numeric handle.
// =============================================================================
static zt::Scalar py_to_scalar(py::handle val) {
    if (py::isinstance<py::bool_>(val)) return zt::Scalar(py::cast<bool>(val));
    if (py::isinstance<py::int_>(val))
        return zt::Scalar(py::cast<int64_t>(val));
    return zt::Scalar(py::cast<double>(val));
}

/// Build a shape vector from py::args, supporting both `f(2, 3)` and `f((2,
/// 3))`.
static zt::SmallVector<int64_t, 4> args_to_shape(py::args& args) {
    zt::SmallVector<int64_t, 4> v;
    if (args.size() == 1) {
        // A bare int (view(6) / view(-1)) is a 1-element shape. Check it
        // explicitly so we never iterate a non-sequence (iterating a Python
        // int raises "'int' object does not support indexing").
        if (py::isinstance<py::int_>(args[0])) {
            v.push_back(py::cast<int64_t>(args[0]));
            return v;
        }
        try {
            for (auto item : py::reinterpret_borrow<py::sequence>(args[0])) {
                v.push_back(py::cast<int64_t>(item));
            }
            return v;
        } catch (const py::cast_error&) {
        }
    }
    for (auto item : args) v.push_back(py::cast<int64_t>(item));
    return v;
}

// =============================================================================
// Helper: build a shape vector and call a 2-arg (shape, options) factory.
// =============================================================================
template<typename Func>
static zt::Tensor call_factory_with_shape(py::handle size,
                                          py::kwargs& kw,
                                          Func&& fn) {
    auto shape_storage = py_to_shape(size);
    auto opts = make_options(kw);
    return fn(zt::IntArrayRef(shape_storage.data(), shape_storage.size()),
              opts);
}

// =============================================================================
// Module definition
// =============================================================================

PYBIND11_MODULE(ztensor, m) {
    m.doc() =
        "ztensor: a minimal C++17 CPU + CUDA tensor library (no autograd)";

    // ZT_VERSION is a PUBLIC compile def on the zt::ztensor target
    // (src/CMakeLists.txt), so the bound string mirrors the project version.
    m.attr("__version__") = ZT_VERSION;

    // =========================================================================
    // ScalarType constants
    // =========================================================================
    py::enum_<zt::ScalarType>(m, "ScalarType", "Element type of a Tensor")
        .value("undefined", zt::ScalarType::Undefined)
        .value("uint8", zt::ScalarType::Byte)
        .value("int8", zt::ScalarType::Char)
        .value("int16", zt::ScalarType::Short)
        .value("int32", zt::ScalarType::Int)
        .value("int64", zt::ScalarType::Long)
        .value("float16", zt::ScalarType::Half)
        .value("bfloat16", zt::ScalarType::BFloat16)
        .value("float32", zt::ScalarType::Float)
        .value("float64", zt::ScalarType::Double)
        .value("bool", zt::ScalarType::Bool)
        .export_values();

    // Convenience module-level aliases.
    m.attr("uint8") = zt::kByte;
    m.attr("int8") = zt::kChar;
    m.attr("int16") = zt::kShort;
    m.attr("int32") = zt::kInt;
    m.attr("int64") = zt::kLong;
    m.attr("float16") = zt::kHalf;
    m.attr("bfloat16") = zt::kBFloat16;
    m.attr("float32") = zt::kFloat;
    m.attr("float64") = zt::kDouble;
    m.attr("bool") = zt::kBool;

    // MemoryFormat / Layout enums (used as defaults — must be registered so
    // py::arg(...) = zt::MemoryFormat::Contiguous works at import time).
    py::enum_<zt::MemoryFormat>(m, "MemoryFormat")
        .value("contiguous", zt::MemoryFormat::Contiguous)
        .export_values();
    py::enum_<zt::Layout>(m, "Layout")
        .value("strided", zt::Layout::Strided)
        .export_values();

    // =========================================================================
    // Device
    // =========================================================================
    py::class_<zt::Device>(m,
                           "Device",
                           "A compute device: a (type, index) pair.\n\n"
                           "  zt.Device('cpu')\n  zt.Device('cuda:0')")
        .def(py::init<>())
        .def(py::init<const std::string&>(), py::arg("dev_str"))
        .def_property_readonly(
            "type",
            [](const zt::Device& d) { return d.is_cpu() ? "cpu" : "cuda"; })
        .def("__eq__",
             [](const zt::Device& a, const zt::Device& b) { return a == b; })
        .def("__hash__",
             [](const zt::Device& d) { return std::hash<zt::Device>{}(d); })
        .def("__repr__", &zt::Device::string);

    // =========================================================================
    // Tensor
    // =========================================================================
    py::
        class_<zt::Tensor>(
            m, "Tensor", "A multi-dimensional array (view of a Blob).")
            .def(py::init<>(), "Create an undefined (empty) tensor.")
            .def(py::init<const zt::Tensor&>(),
                 py::arg("other"),
                 "Shallow copy (shares storage).")

            // ---- properties ----
            .def_property_readonly("ndim", &zt::Tensor::dim)
            .def_property_readonly("shape",
                                   [](const zt::Tensor& t) -> py::tuple {
                                       auto s = t.sizes();
                                       py::tuple result(s.size());
                                       for (size_t i = 0; i < s.size(); ++i)
                                           result[i] = py::int_(s[i]);
                                       return result;
                                   })
            .def_property_readonly("strides",
                                   [](const zt::Tensor& t) -> py::tuple {
                                       auto s = t.strides();
                                       py::tuple result(s.size());
                                       for (size_t i = 0; i < s.size(); ++i)
                                           result[i] = py::int_(s[i]);
                                       return result;
                                   })
            .def_property_readonly("dtype", &zt::Tensor::scalar_type)
            .def_property_readonly(
                "device", [](const zt::Tensor& t) { return t.device(); })
            .def_property_readonly("is_cpu", &zt::Tensor::is_cpu)
            .def_property_readonly("is_cuda", &zt::Tensor::is_cuda)
            .def("numel", &zt::Tensor::numel)
            .def("nbytes",
                 [](const zt::Tensor& t) -> std::size_t { return t.nbytes(); })
            .def("element_size",
                 [](const zt::Tensor& t) -> std::size_t {
                     return t.element_size();
                 })

            // ---- item() ----
            .def("item",
                 [](const zt::Tensor& self) -> py::object {
                     switch (self.scalar_type()) {
                         case zt::kFloat:
                             return py::float_(self.item<float>());
                         case zt::kDouble:
                             return py::float_(self.item<double>());
                         case zt::kInt:
                             return py::int_(self.item<int32_t>());
                         case zt::kLong:
                             return py::int_(self.item<int64_t>());
                         case zt::kShort:
                             return py::int_(self.item<int16_t>());
                         case zt::kChar:
                             return py::int_(self.item<int8_t>());
                         case zt::kByte:
                             return py::int_(self.item<uint8_t>());
                         case zt::kBool:
                             return py::bool_(self.item<bool>());
                         case zt::kHalf:
                             return py::float_(
                                 static_cast<float>(self.item<zt::Half>()));
                         case zt::kBFloat16:
                             return py::float_(
                                 static_cast<float>(self.item<zt::BFloat16>()));
                         default:
                             throw py::value_error("Unknown dtype in item()");
                     }
                 })
            .def("numpy",
                 [](const zt::Tensor& self) -> py::object {
                     if (!self.is_cpu()) {
                         throw py::value_error(
                             "numpy(): only CPU tensors are supported (got " +
                             self.device().string() + ")");
                     }
                     // Zero-copy view: NumPy's from_dlpack consumes our
                     // __dlpack__ capsule and keeps the backing Blob alive
                     // through the DLPack deleter, so the array stays valid
                     // even after `self` goes out of scope.
                     py::module_ np = py::module_::import("numpy");
                     return np.attr("from_dlpack")(self);
                 })

            // ---- shape-only views ----
            .def("contiguous",
                 &zt::Tensor::contiguous,
                 py::arg("memory_format") = zt::MemoryFormat::Contiguous)
            .def("is_contiguous",
                 &zt::Tensor::is_contiguous,
                 py::arg("memory_format") = zt::MemoryFormat::Contiguous)
            .def("view",
                 [](const zt::Tensor& self, py::args args) {
                     auto st = args_to_shape(args);
                     return self.view(zt::IntArrayRef(st.data(), st.size()));
                 })
            .def("reshape",
                 [](const zt::Tensor& self, py::args args) {
                     auto st = args_to_shape(args);
                     return self.reshape(zt::IntArrayRef(st.data(), st.size()));
                 })
            .def("permute",
                 [](const zt::Tensor& self, py::args args) {
                     auto st = args_to_shape(args);
                     return self.permute(zt::IntArrayRef(st.data(), st.size()));
                 })
            .def("transpose",
                 py::overload_cast<int64_t, int64_t>(&zt::Tensor::transpose,
                                                     py::const_),
                 py::arg("dim0"),
                 py::arg("dim1"))
            .def("t",
                 py::overload_cast<>(&zt::Tensor::transpose, py::const_),
                 "2-D transpose.")
            .def("squeeze",
                 py::overload_cast<>(&zt::Tensor::squeeze, py::const_))
            .def("squeeze",
                 py::overload_cast<int64_t>(&zt::Tensor::squeeze, py::const_),
                 py::arg("dim"))
            .def("unsqueeze", &zt::Tensor::unsqueeze, py::arg("dim"))
            .def("flatten",
                 &zt::Tensor::flatten,
                 py::arg("start_dim") = 0,
                 py::arg("end_dim") = -1)
            .def("slice",
                 &zt::Tensor::slice,
                 py::arg("dim"),
                 py::arg("start"),
                 py::arg("end"),
                 py::arg("step") = 1)
            .def(
                "expand",
                [](const zt::Tensor& self, py::handle sizes) {
                    auto st = py_to_shape(sizes);
                    return self.expand(zt::IntArrayRef(st.data(), st.size()));
                },
                py::arg("sizes"))
            .def(
                "broadcast_to",
                [](const zt::Tensor& self, py::handle sizes) {
                    auto st = py_to_shape(sizes);
                    return self.broadcast_to(
                        zt::IntArrayRef(st.data(), st.size()));
                },
                py::arg("sizes"))
            .def("clone", &zt::Tensor::clone)

            // ---- §8.6.C construction ----
            .def("narrow",
                 &zt::Tensor::narrow,
                 py::arg("dim"),
                 py::arg("start"),
                 py::arg("length"))
            .def(
                "repeat",
                [](const zt::Tensor& self, py::handle repeats) {
                    auto st = py_to_shape(repeats);
                    return self.repeat(zt::IntArrayRef(st.data(), st.size()));
                },
                py::arg("repeats"))
            .def(
                "tile",
                [](const zt::Tensor& self, py::handle reps) {
                    auto st = py_to_shape(reps);
                    return self.tile(zt::IntArrayRef(st.data(), st.size()));
                },
                py::arg("reps"))
            .def("split",
                 py::overload_cast<int64_t, int64_t>(&zt::Tensor::split,
                                                     py::const_),
                 py::arg("split_size"),
                 py::arg("dim") = 0)
            .def("chunk",
                 py::overload_cast<int64_t, int64_t>(&zt::Tensor::chunk,
                                                     py::const_),
                 py::arg("chunks"),
                 py::arg("dim") = 0)

            // ---- conversion ----
            .def("to",
                 py::overload_cast<zt::TensorOptions, bool>(&zt::Tensor::to,
                                                            py::const_),
                 py::arg("options"),
                 py::arg("copy") = false)
            .def("to",
                 py::overload_cast<zt::ScalarType, bool>(&zt::Tensor::to,
                                                         py::const_),
                 py::arg("dtype"),
                 py::arg("copy") = false)
            .def("to",
                 py::overload_cast<const zt::Device&, bool>(&zt::Tensor::to,
                                                            py::const_),
                 py::arg("device"),
                 py::arg("copy") = false)
            .def("cpu", &zt::Tensor::cpu)
            .def("cuda", &zt::Tensor::cuda)

            // ---- inplace writes ----
            .def("copy_",
                 &zt::Tensor::copy_,
                 py::arg("src"),
                 py::arg("non_blocking") = false)
            .def(
                "fill_",
                [](zt::Tensor& self, py::handle val) {
                    return self.fill_(py_to_scalar(val));
                },
                py::arg("value"))
            .def("zero_", &zt::Tensor::zero_)

            // ---- inplace random ----
            .def("uniform_",
                 &zt::Tensor::uniform_,
                 py::arg("from") = 0.0,
                 py::arg("to") = 1.0)
            .def("normal_",
                 &zt::Tensor::normal_,
                 py::arg("mean") = 0.0,
                 py::arg("stddev") = 1.0)
            .def(
                "random_", &zt::Tensor::random_, py::arg("from"), py::arg("to"))

            // ---- element-wise arithmetic (out-of-place) ----
            .def(
                "add",
                [](const zt::Tensor& self,
                   const zt::Tensor& other,
                   py::object alpha) {
                    return self.add(other, py::cast<zt::Scalar>(alpha));
                },
                py::arg("other"),
                py::arg("alpha") = py::int_(1))
            .def(
                "sub",
                [](const zt::Tensor& self,
                   const zt::Tensor& other,
                   py::object alpha) {
                    return self.sub(other, py::cast<zt::Scalar>(alpha));
                },
                py::arg("other"),
                py::arg("alpha") = py::int_(1))
            .def("mul",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::mul,
                                                      py::const_),
                 py::arg("other"))
            .def("div",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::div,
                                                      py::const_),
                 py::arg("other"))
            .def("neg", &zt::Tensor::neg)

            // ---- inplace arithmetic ----
            .def(
                "add_",
                [](zt::Tensor& self,
                   const zt::Tensor& other,
                   py::object alpha) -> zt::Tensor& {
                    return self.add_(other, py::cast<zt::Scalar>(alpha));
                },
                py::arg("other"),
                py::arg("alpha") = py::int_(1))
            .def(
                "sub_",
                [](zt::Tensor& self,
                   const zt::Tensor& other,
                   py::object alpha) -> zt::Tensor& {
                    return self.sub_(other, py::cast<zt::Scalar>(alpha));
                },
                py::arg("other"),
                py::arg("alpha") = py::int_(1))
            .def("mul_",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::mul_),
                 py::arg("other"))
            .def("div_",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::div_),
                 py::arg("other"))
            .def("neg_", &zt::Tensor::neg_)

            // ---- comparisons ----
            .def("eq",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::eq,
                                                      py::const_),
                 py::arg("other"))
            .def("ne",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::ne,
                                                      py::const_),
                 py::arg("other"))
            .def("lt",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::lt,
                                                      py::const_),
                 py::arg("other"))
            .def("le",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::le,
                                                      py::const_),
                 py::arg("other"))
            .def("gt",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::gt,
                                                      py::const_),
                 py::arg("other"))
            .def("ge",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::ge,
                                                      py::const_),
                 py::arg("other"))

            // ---- unary math (§8.6.A) ----
            .def("abs", &zt::Tensor::abs)
            .def("abs_", &zt::Tensor::abs_)
            .def("sqrt", &zt::Tensor::sqrt)
            .def("sqrt_", &zt::Tensor::sqrt_)
            .def("rsqrt", &zt::Tensor::rsqrt)
            .def("exp", &zt::Tensor::exp)
            .def("log", &zt::Tensor::log)
            .def("log2", &zt::Tensor::log2)
            .def("log10", &zt::Tensor::log10)
            .def("sin", &zt::Tensor::sin)
            .def("cos", &zt::Tensor::cos)
            .def("tan", &zt::Tensor::tan)
            .def("sinh", &zt::Tensor::sinh)
            .def("cosh", &zt::Tensor::cosh)
            .def("tanh", &zt::Tensor::tanh)
            .def("asin", &zt::Tensor::asin)
            .def("acos", &zt::Tensor::acos)
            .def("atan", &zt::Tensor::atan)
            .def("sigmoid", &zt::Tensor::sigmoid)
            .def("reciprocal", &zt::Tensor::reciprocal)
            .def("floor", &zt::Tensor::floor)
            .def("ceil", &zt::Tensor::ceil)
            .def("round", &zt::Tensor::round)
            .def("trunc", &zt::Tensor::trunc)
            .def("sign", &zt::Tensor::sign)
            .def("frac", &zt::Tensor::frac)

            // ---- binary math (§8.6.A) ----
            .def("pow",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::pow,
                                                      py::const_),
                 py::arg("exponent"))
            .def("fmod",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::fmod,
                                                      py::const_),
                 py::arg("other"))
            .def(
                "remainder",
                py::overload_cast<const zt::
                                      Tensor&>(&zt::Tensor::remainder,
                                               py::const_),
                py::arg("other"))
            .def("maximum",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::maximum,
                                                      py::const_),
                 py::arg("other"))
            .def("minimum",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::minimum,
                                                      py::const_),
                 py::arg("other"))
            .def("atan2",
                 py::overload_cast<const zt::Tensor&>(&zt::Tensor::atan2,
                                                      py::const_),
                 py::arg("other"))

            // ---- ternary / clamp (§8.6.A) ----
            .def_static("where",
                        &zt::Tensor::where,
                        py::arg("condition"),
                        py::arg("a"),
                        py::arg("b"))
            .def(
                "clamp",
                [](const zt::Tensor& self,
                   const std::optional<zt::Scalar>& min,
                   const std::optional<zt::Scalar>& max) {
                    return self.clamp(min, max);
                },
                py::arg("min") = py::none(),
                py::arg("max") = py::none())
            .def(
                "clamp_",
                [](zt::Tensor& self, zt::Scalar min, zt::Scalar max)
                    -> zt::Tensor& { return self.clamp_(min, max); },
                py::arg("min"),
                py::arg("max"))

            // ---- reductions ----
            .def("sum",
                 py::overload_cast<>(&zt::Tensor::sum, py::const_),
                 "Sum of all elements.")
            .def("mean",
                 py::overload_cast<>(&zt::Tensor::mean, py::const_),
                 "Mean of all elements.")
            .def(
                "sum",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.sum(zt::IntArrayRef(st.data(), st.size()),
                                    keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)
            .def(
                "mean",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.mean(zt::IntArrayRef(st.data(), st.size()),
                                     keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)
            .def("max", py::overload_cast<>(&zt::Tensor::max, py::const_))
            .def("min", py::overload_cast<>(&zt::Tensor::min, py::const_))
            .def(
                "max",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.max(zt::IntArrayRef(st.data(), st.size()),
                                    keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)
            .def(
                "min",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.min(zt::IntArrayRef(st.data(), st.size()),
                                    keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)

            // ---- §8.6.B reductions ----
            .def("prod", py::overload_cast<>(&zt::Tensor::prod, py::const_))
            .def(
                "prod",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.prod(zt::IntArrayRef(st.data(), st.size()),
                                     keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)
            .def("argmin", py::overload_cast<>(&zt::Tensor::argmin, py::const_))
            .def(
                "argmin",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.argmin(zt::IntArrayRef(st.data(), st.size()),
                                       keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)
            .def("argmax", py::overload_cast<>(&zt::Tensor::argmax, py::const_))
            .def(
                "argmax",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.argmax(zt::IntArrayRef(st.data(), st.size()),
                                       keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)
            .def("all", py::overload_cast<>(&zt::Tensor::all, py::const_))
            .def(
                "all",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.all(zt::IntArrayRef(st.data(), st.size()),
                                    keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)
            .def("any", py::overload_cast<>(&zt::Tensor::any, py::const_))
            .def(
                "any",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.any(zt::IntArrayRef(st.data(), st.size()),
                                    keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)
            .def("count_nonzero",
                 py::overload_cast<>(&zt::Tensor::count_nonzero, py::const_))
            .def(
                "count_nonzero",
                [](const zt::Tensor& self, py::handle dims, bool keepdim) {
                    auto st = py_to_shape(dims);
                    return self.count_nonzero(
                        zt::IntArrayRef(st.data(), st.size()), keepdim);
                },
                py::arg("dim"),
                py::arg("keepdim") = false)
            .def("var",
                 py::overload_cast<bool>(&zt::Tensor::var, py::const_),
                 py::arg("unbiased") = true)
            .def(
                "var",
                [](const zt::Tensor& self,
                   py::handle dims,
                   bool keepdim,
                   bool unbiased) {
                    auto st = py_to_shape(dims);
                    return self.var(zt::IntArrayRef(st.data(), st.size()),
                                    keepdim,
                                    unbiased);
                },
                py::arg("dim"),
                py::arg("keepdim") = false,
                py::arg("unbiased") = true)
            .def("std",
                 py::overload_cast<bool>(&zt::Tensor::std, py::const_),
                 py::arg("unbiased") = true)
            .def(
                "std",
                [](const zt::Tensor& self,
                   py::handle dims,
                   bool keepdim,
                   bool unbiased) {
                    auto st = py_to_shape(dims);
                    return self.std(zt::IntArrayRef(st.data(), st.size()),
                                    keepdim,
                                    unbiased);
                },
                py::arg("dim"),
                py::arg("keepdim") = false,
                py::arg("unbiased") = true)
            .def(
                "norm",
                [](const zt::Tensor& self,
                   double p,
                   const std::optional<py::handle>& dims,
                   bool keepdim) {
                    auto scalar_p = zt::Scalar(p);
                    if (dims.has_value()) {
                        auto st = py_to_shape(*dims);
                        return self.norm(scalar_p,
                                         zt::IntArrayRef(st.data(), st.size()),
                                         keepdim);
                    }
                    return self.norm(scalar_p);
                },
                py::arg("p") = 2.0,
                py::arg("dim") = py::none(),
                py::arg("keepdim") = false)

            // ---- §8.6.B scans ----
            .def("cumsum", &zt::Tensor::cumsum, py::arg("dim"))
            .def("cumprod", &zt::Tensor::cumprod, py::arg("dim"))

            // ---- linear algebra ----
            .def("mm",
                 &zt::Tensor::mm,
                 py::arg("other"),
                 "2-D matrix multiplication.")
            .def("bmm",
                 &zt::Tensor::bmm,
                 py::arg("other"),
                 "3-D batch matrix multiplication.")
            .def("matmul",
                 &zt::Tensor::matmul,
                 py::arg("other"),
                 "N-d matrix multiplication (broadcast batch dims).")
            .def(
                "addmm",
                [](const zt::Tensor& self,
                   const zt::Tensor& A,
                   const zt::Tensor& B,
                   py::object beta,
                   py::object alpha) {
                    return self.addmm(A,
                                      B,
                                      py::cast<zt::Scalar>(beta),
                                      py::cast<zt::Scalar>(alpha));
                },
                py::arg("A"),
                py::arg("B"),
                py::arg("beta") = py::int_(1),
                py::arg("alpha") = py::int_(1),
                "out = beta*self + alpha*(A @ B)")

            // ---- indexing ----
            .def("__getitem__",
                 [](const zt::Tensor& self, py::handle key) -> zt::Tensor {
                     return self.index(py_to_tensor_keys(key));
                 })
            .def("__setitem__",
                 [](zt::Tensor& self, py::handle key, py::handle value) {
                     auto keys = py_to_tensor_keys(key);
                     if (py::isinstance<zt::Tensor>(value)) {
                         self.index_put_(keys, py::cast<zt::Tensor>(value));
                     } else {
                         self.index_put_(keys, py_to_scalar(value));
                     }
                 })
            .def("__len__",
                 [](const zt::Tensor& self) -> int64_t {
                     if (self.dim() == 0)
                         throw py::type_error(
                             "len() of a 0-d tensor is not supported");
                     return self.size(0);
                 })

            // ---- §8.6.D index enhancements ----
            .def("nonzero",
                 &zt::Tensor::nonzero,
                 "Coordinates of every non-zero element as an (N, ndim) int64 "
                 "tensor.")
            .def("masked_select",
                 &zt::Tensor::masked_select,
                 py::arg("mask"),
                 "Select elements where mask is True (1-D result).")
            .def(
                "masked_fill_",
                [](zt::Tensor& self,
                   const zt::Tensor& mask,
                   py::handle value) -> zt::Tensor& {
                    return self.masked_fill_(mask, py_to_scalar(value));
                },
                py::arg("mask"),
                py::arg("value"))
            .def("scatter_",
                 py::overload_cast<int64_t,
                                   const zt::Tensor&,
                                   const zt::Tensor&>(&zt::Tensor::scatter_),
                 py::arg("dim"),
                 py::arg("index"),
                 py::arg("src"))
            .def(
                "gather", &zt::Tensor::gather, py::arg("dim"), py::arg("index"))

            // ---- Python numeric operators ----
            .def("__neg__", [](const zt::Tensor& self) { return self.neg(); })
            .def("__abs__", [](const zt::Tensor& self) { return self.abs(); })
            .def("__add__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a + py::cast<zt::Tensor>(b);
                     return a + py_to_scalar(b);
                 })
            .def("__sub__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a - py::cast<zt::Tensor>(b);
                     return a - py_to_scalar(b);
                 })
            .def("__mul__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a * py::cast<zt::Tensor>(b);
                     return a * py_to_scalar(b);
                 })
            .def("__truediv__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a / py::cast<zt::Tensor>(b);
                     return a / py_to_scalar(b);
                 })
            .def("__matmul__",
                 [](const zt::Tensor& a, const zt::Tensor& b) {
                     return a.matmul(b);
                 })
            // Reverse operators
            .def("__radd__",
                 [](const zt::Tensor& b, py::handle a) -> zt::Tensor {
                     return py_to_scalar(a) + b;
                 })
            .def("__rsub__",
                 [](const zt::Tensor& b, py::handle a) -> zt::Tensor {
                     return py_to_scalar(a) - b;
                 })
            .def("__rmul__",
                 [](const zt::Tensor& b, py::handle a) -> zt::Tensor {
                     return py_to_scalar(a) * b;
                 })
            .def("__rtruediv__",
                 [](const zt::Tensor& b, py::handle a) -> zt::Tensor {
                     return py_to_scalar(a) / b;
                 })
            .def("__rmatmul__",
                 [](const zt::Tensor& b, const zt::Tensor& a) {
                     return a.matmul(b);
                 })
            // Inplace (Tensor only for now — scalar inplace is add_(Scalar)
            // etc.)
            .def("__iadd__",
                 [](zt::Tensor& self, py::handle other) -> zt::Tensor& {
                     if (py::isinstance<zt::Tensor>(other))
                         return self.add_(py::cast<zt::Tensor>(other));
                     return self.add_(py_to_scalar(other));
                 })
            .def("__isub__",
                 [](zt::Tensor& self, py::handle other) -> zt::Tensor& {
                     if (py::isinstance<zt::Tensor>(other))
                         return self.sub_(py::cast<zt::Tensor>(other));
                     return self.sub_(py_to_scalar(other));
                 })
            .def("__imul__",
                 [](zt::Tensor& self, py::handle other) -> zt::Tensor& {
                     if (py::isinstance<zt::Tensor>(other))
                         return self.mul_(py::cast<zt::Tensor>(other));
                     return self.mul_(py_to_scalar(other));
                 })
            .def("__itruediv__",
                 [](zt::Tensor& self, py::handle other) -> zt::Tensor& {
                     if (py::isinstance<zt::Tensor>(other))
                         return self.div_(py::cast<zt::Tensor>(other));
                     return self.div_(py_to_scalar(other));
                 })
            // Comparisons (accept Tensor or scalar)
            .def("__eq__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a == py::cast<zt::Tensor>(b);
                     return a == py_to_scalar(b);
                 })
            .def("__ne__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a != py::cast<zt::Tensor>(b);
                     return a != py_to_scalar(b);
                 })
            .def("__lt__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a < py::cast<zt::Tensor>(b);
                     return a < py_to_scalar(b);
                 })
            .def("__le__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a <= py::cast<zt::Tensor>(b);
                     return a <= py_to_scalar(b);
                 })
            .def("__gt__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a > py::cast<zt::Tensor>(b);
                     return a > py_to_scalar(b);
                 })
            .def("__ge__",
                 [](const zt::Tensor& a, py::handle b) -> zt::Tensor {
                     if (py::isinstance<zt::Tensor>(b))
                         return a >= py::cast<zt::Tensor>(b);
                     return a >= py_to_scalar(b);
                 })
            // __bool__ errors for multi-element tensors
            .def("__bool__",
                 [](const zt::Tensor& self) -> bool {
                     if (self.numel() != 1)
                         throw py::value_error(
                             "Boolean value of Tensor with more than one value "
                             "is ambiguous");
                     // Dispatch on dtype to read the raw element and check !=
                     // 0.
                     switch (self.scalar_type()) {
                         case zt::kFloat:
                             return self.item<float>() != 0.0F;
                         case zt::kDouble:
                             return self.item<double>() != 0.0;
                         case zt::kHalf:
                             return static_cast<float>(self.item<zt::Half>()) !=
                                    0.0F;
                         case zt::kBFloat16:
                             return static_cast<float>(
                                        self.item<zt::BFloat16>()) != 0.0F;
                         case zt::kBool:
                             return self.item<bool>();
                         case zt::kByte:
                             return self.item<uint8_t>() != 0;
                         case zt::kChar:
                             return self.item<int8_t>() != 0;
                         case zt::kShort:
                             return self.item<int16_t>() != 0;
                         case zt::kInt:
                             return self.item<int32_t>() != 0;
                         case zt::kLong:
                             return self.item<int64_t>() != 0;
                         default:
                             return false;
                     }
                 })

            // ---- DLPack ----
            // ToDLPack() emits a *versioned* (DLPack 1.x)
            // DLManagedTensorVersioned (Tensor.cpp sets version.major = 1), so
            // the exchange capsule name must be "dltensor_versioned" — NOT
            // "dltensor" (the DLPack 0.x name for the unversioned
            // DLManagedTensor). dlpack_capsule_deleter checks for the same
            // name; a mismatch would make the guard return early and leak the
            // wrapper + shape buffer + the Blob shared_ptr on every export. The
            // `stream` arg is honored only by CUDA consumers (DLPack 1.x sync
            // contract); CPU exports ignore it.
            .def(
                "__dlpack__",
                [](const zt::Tensor& self, py::object stream) -> py::capsule {
                    (void)stream;
                    auto* dlmt = self.ToDLPack();
                    return py::capsule(
                        dlmt, "dltensor_versioned", dlpack_capsule_deleter);
                },
                py::arg("stream") = py::none(),
                "Export the tensor via DLPack (zero-copy).")
            .def("__dlpack_device__",
                 [](const zt::Tensor& self) -> py::tuple {
                     const auto& d = self.device();
                     if (d.is_cpu()) return py::make_tuple(1, 0);
                     return py::make_tuple(2, d.index() >= 0 ? d.index() : 0);
                 })

            // ---- repr ----
            .def("__repr__",
                 [](const zt::Tensor& self) { return self.string(); })
            .def("__str__",
                 [](const zt::Tensor& self) { return self.string(); });

    // =========================================================================
    // Factory functions
    //
    // NOTE: py::kwargs does NOT count toward py::arg annotations. When the
    // lambda takes (named_param, py::kwargs), only the named params need
    // py::arg annotations. When the lambda takes (py::args, py::kwargs),
    // there MUST be zero py::arg annotations.
    // =========================================================================

    // -- empty / zeros / ones: (size, *, dtype=None, device=None) --
    m.def(
        "empty",
        [](py::handle size, py::kwargs kw) {
            return call_factory_with_shape(size, kw, zt::empty);
        },
        py::arg("size"),
        "Create an uninitialized tensor.");

    m.def(
        "zeros",
        [](py::handle size, py::kwargs kw) {
            return call_factory_with_shape(size, kw, zt::zeros);
        },
        py::arg("size"),
        "Create a tensor filled with zeros.");

    m.def(
        "ones",
        [](py::handle size, py::kwargs kw) {
            return call_factory_with_shape(size, kw, zt::ones);
        },
        py::arg("size"),
        "Create a tensor filled with ones.");

    m.def(
        "full",
        [](py::handle size, py::handle fill_value, py::kwargs kw) {
            auto shape_storage = py_to_shape(size);
            auto opts = make_options(kw);
            return zt::full(
                zt::IntArrayRef(shape_storage.data(), shape_storage.size()),
                py_to_scalar(fill_value),
                opts);
        },
        py::arg("size"),
        py::arg("fill_value"),
        "Create a tensor filled with a scalar value.");

    // -- eye: (n, *, dtype=None, device=None) --
    m.def(
        "eye",
        [](int64_t n, py::kwargs kw) { return zt::eye(n, make_options(kw)); },
        py::arg("n"),
        "Create a 2-D identity matrix.");

    // -- arange: (*args, **kwargs) -- complex overloads, use args+kwargs --
    m.def(
        "arange",
        [](py::args args, py::kwargs kw) {
            auto opts = make_options(kw);
            if (args.size() == 1) {
                return zt::arange(py_to_scalar(args[0]), opts);
            }
            auto start = py_to_scalar(args[0]);
            auto end = py_to_scalar(args[1]);
            zt::Scalar step = args.size() >= 3 ? py_to_scalar(args[2])
                                               : zt::Scalar(int64_t{1});
            return zt::arange(start, end, step, opts);
        },
        "arange(end, *, dtype=None, device=None)\n"
        "arange(start, end, step=1, *, dtype=None, device=None)");

    // -- linspace / logspace: complex overloads --
    m.def(
        "linspace",
        [](py::args args, py::kwargs kw) {
            auto opts = make_options(kw);
            auto start = zt::Scalar(py::cast<double>(args[0]));
            auto end = zt::Scalar(py::cast<double>(args[1]));
            auto steps = py::cast<int64_t>(args[2]);
            if (args.size() >= 4 && !args[3].is_none())
                return zt::linspace(
                    start, end, steps, py::cast<bool>(args[3]), opts);
            return zt::linspace(start, end, steps, opts);
        },
        "linspace(start, end, steps, endpoint=True, *, dtype=None, "
        "device=None)");

    m.def(
        "logspace",
        [](py::args args, py::kwargs kw) {
            auto opts = make_options(kw);
            auto start = zt::Scalar(py::cast<double>(args[0]));
            auto end = zt::Scalar(py::cast<double>(args[1]));
            auto steps = py::cast<int64_t>(args[2]);
            double base = 10.0;
            if (args.size() >= 4 && !args[3].is_none())
                base = py::cast<double>(args[3]);
            return zt::logspace(start, end, steps, base, opts);
        },
        "logspace(start, end, steps, base=10.0, *, dtype=None, device=None)");

    // -- _like factories: (input, *, dtype=None, device=None) --
    m.def(
        "empty_like",
        [](const zt::Tensor& self, py::kwargs kw) {
            auto opts = zt::TensorOptions()
                            .dtype(self.scalar_type())
                            .device(self.device())
                            .merge(make_options(kw));
            return zt::empty_like(self, opts);
        },
        py::arg("input"),
        "Create an uninitialized tensor with the same shape/device as input.");

    m.def(
        "zeros_like",
        [](const zt::Tensor& self, py::kwargs kw) {
            auto opts = zt::TensorOptions()
                            .dtype(self.scalar_type())
                            .device(self.device())
                            .merge(make_options(kw));
            return zt::zeros_like(self, opts);
        },
        py::arg("input"));

    m.def(
        "ones_like",
        [](const zt::Tensor& self, py::kwargs kw) {
            auto opts = zt::TensorOptions()
                            .dtype(self.scalar_type())
                            .device(self.device())
                            .merge(make_options(kw));
            return zt::ones_like(self, opts);
        },
        py::arg("input"));

    m.def(
        "full_like",
        [](const zt::Tensor& self, py::handle fill_value, py::kwargs kw) {
            auto opts = zt::TensorOptions()
                            .dtype(self.scalar_type())
                            .device(self.device())
                            .merge(make_options(kw));
            return zt::full_like(self, py_to_scalar(fill_value), opts);
        },
        py::arg("input"),
        py::arg("fill_value"));

    // -- random: (size, *, dtype=None, device=None) --
    m.def(
        "rand",
        [](py::handle size, py::kwargs kw) {
            return call_factory_with_shape(
                size, kw, [](zt::IntArrayRef s, zt::TensorOptions o) {
                    return zt::rand(s, o);
                });
        },
        py::arg("size"),
        "Create a tensor with samples from Uniform[0, 1).");

    m.def(
        "randn",
        [](py::handle size, py::kwargs kw) {
            return call_factory_with_shape(
                size, kw, [](zt::IntArrayRef s, zt::TensorOptions o) {
                    return zt::randn(s, o);
                });
        },
        py::arg("size"),
        "Create a tensor with samples from N(0, 1).");

    m.def(
        "randint",
        [](int64_t low, int64_t high, py::handle size, py::kwargs kw) {
            auto shape_storage = py_to_shape(size);
            auto opts = make_options(kw);
            return zt::randint(
                low,
                high,
                zt::IntArrayRef(shape_storage.data(), shape_storage.size()),
                opts);
        },
        py::arg("low"),
        py::arg("high"),
        py::arg("size"),
        "Create a tensor with random integers in [low, high).");

    m.def("manual_seed",
          &zt::manual_seed,
          py::arg("seed"),
          "Set the global random seed.");

    // -- linear algebra --
    m.def("mm",
          &zt::mm,
          py::arg("a"),
          py::arg("b"),
          "2-D matrix multiplication.");
    m.def("bmm",
          &zt::bmm,
          py::arg("a"),
          py::arg("b"),
          "3-D batch matrix multiplication.");
    m.def("matmul",
          &zt::matmul,
          py::arg("a"),
          py::arg("b"),
          "N-d matrix multiplication.");
    m.def(
        "addmm",
        [](const zt::Tensor& C,
           const zt::Tensor& A,
           const zt::Tensor& B,
           py::object beta,
           py::object alpha) {
            return zt::addmm(C,
                             A,
                             B,
                             py::cast<zt::Scalar>(beta),
                             py::cast<zt::Scalar>(alpha));
        },
        py::arg("C"),
        py::arg("A"),
        py::arg("B"),
        py::arg("beta") = py::int_(1),
        py::arg("alpha") = py::int_(1),
        "beta*C + alpha*(A @ B).");

    // -- construction / concatenation (§8.6.C) --
    // Use lambdas because ArrayRef<Tensor> isn't auto-converted by pybind11.
    m.def(
        "cat",
        [](const std::vector<zt::Tensor>& tensors, int64_t dim) {
            return zt::cat(tensors, dim);
        },
        py::arg("tensors"),
        py::arg("dim") = 0,
        "Concatenate tensors along a dimension.");
    m.def(
        "stack",
        [](const std::vector<zt::Tensor>& tensors, int64_t dim) {
            return zt::stack(tensors, dim);
        },
        py::arg("tensors"),
        py::arg("dim") = 0,
        "Stack tensors along a new dimension.");
    m.def(
        "hstack",
        [](const std::vector<zt::Tensor>& tensors) {
            return zt::hstack(tensors);
        },
        py::arg("tensors"),
        "Stack tensors horizontally (column-wise).");
    m.def(
        "vstack",
        [](const std::vector<zt::Tensor>& tensors) {
            return zt::vstack(tensors);
        },
        py::arg("tensors"),
        "Stack tensors vertically (row-wise).");
    m.def(
        "dstack",
        [](const std::vector<zt::Tensor>& tensors) {
            return zt::dstack(tensors);
        },
        py::arg("tensors"),
        "Stack tensors depth-wise (along third axis).");
    m.def(
        "split",
        [](const zt::Tensor& tensor, int64_t split_size, int64_t dim) {
            return zt::split(tensor, split_size, dim);
        },
        py::arg("tensor"),
        py::arg("split_size"),
        py::arg("dim") = 0,
        "Split a tensor into chunks of the given size along a dim.");
    m.def(
        "chunk",
        [](const zt::Tensor& tensor, int64_t chunks, int64_t dim) {
            return zt::chunk(tensor, chunks, dim);
        },
        py::arg("tensor"),
        py::arg("chunks"),
        py::arg("dim") = 0,
        "Split a tensor into the given number of chunks along a dim.");

    // =========================================================================
    // Version
    // =========================================================================
    m.attr("__version__") = ZT_VERSION;
}
