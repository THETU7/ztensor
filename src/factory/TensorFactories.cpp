// ztensor/factory/TensorFactories.cpp
//
// Tensor factory functions: empty / zeros / ones / full / eye / arange /
// from_blob / *_like. Modeled on PyTorch's TensorFactories.cpp, restricted to
// the CPU path (CUDA arrives in phase 4).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ztensor/zt/Tensor.h"
#include "ztensor/zt/utility/Log.h"

#include "core/MemoryManager.h"
#include "kernel/Rand.h"

namespace zt {
namespace {

// Resolve a TensorOptions against defaults the way PyTorch does: take the
// explicitly-set fields of `options`, fall back to Float / CPU.
TensorOptions resolved_options(TensorOptions options) {
    if (!options.has_dtype()) options = options.dtype(ScalarType::Float);
    if (!options.has_device()) options = options.device(Device(kCPU));
    if (!options.has_layout()) options = options.layout(Layout::Strided);
    return options;
}

}  // namespace

// ---- empty ----------------------------------------------------------------
Tensor empty(IntArrayRef size, TensorOptions options) {
    options = resolved_options(options);
    Tensor::ShapeVector shape(size.begin(), size.end());
    return Tensor(shape, options.dtype(), options.device());
}

Tensor empty_like(const Tensor& self, TensorOptions options) {
    if (!options.has_dtype()) options = options.dtype(self.scalar_type());
    if (!options.has_device()) options = options.device(self.device());
    return empty(self.sizes(), options);
}

// ---- zeros / ones / full --------------------------------------------------
Tensor zeros(IntArrayRef size, TensorOptions options) {
    Tensor t = empty(size, options);
    t.zero_();
    return t;
}
Tensor ones(IntArrayRef size, TensorOptions options) {
    Tensor t = empty(size, options);
    t.fill_(Scalar(1));
    return t;
}
Tensor full(IntArrayRef size, Scalar fill_value, TensorOptions options) {
    Tensor t = empty(size, options);
    t.fill_(fill_value);
    return t;
}

Tensor zeros_like(const Tensor& self, TensorOptions options) {
    if (!options.has_dtype()) options = options.dtype(self.scalar_type());
    if (!options.has_device()) options = options.device(self.device());
    return zeros(self.sizes(), options);
}
Tensor ones_like(const Tensor& self, TensorOptions options) {
    if (!options.has_dtype()) options = options.dtype(self.scalar_type());
    if (!options.has_device()) options = options.device(self.device());
    return ones(self.sizes(), options);
}
Tensor full_like(const Tensor& self, Scalar fill_value, TensorOptions options) {
    if (!options.has_dtype()) options = options.dtype(self.scalar_type());
    if (!options.has_device()) options = options.device(self.device());
    return full(self.sizes(), fill_value, options);
}

// ---- arange ---------------------------------------------------------------
// Defined first; the (end, options) overload forwards to it. We do NOT give
// `step` a default value here (only in the header), so the two arange
// overloads are unambiguous at the call site.
//
// The sequence is materialized on CPU (host pointer writes) and then moved to
// the requested device via Tensor::to(): correct for any device, and avoids a
// per-backend arange kernel. The transfer is a single coarse Memcpy when the
// target is CUDA.
Tensor arange(Scalar start, Scalar end, Scalar step, TensorOptions options) {
    const Device dst_device =
        options.has_device() ? options.device() : Device(kCPU);
    options = resolved_options(options);
    ZT_CHECK(step.toDouble() != 0.0, "arange: step must be non-zero");
    const double s = start.toDouble();
    const double e = end.toDouble();
    const double k = step.toDouble();
    const int64_t n = static_cast<int64_t>(std::ceil((e - s) / k));
    const int64_t count = n > 0 ? n : 0;
    Tensor::ShapeVector shape{count};
    // Always build on CPU first; move below.
    Tensor t(shape, options.dtype(), Device(kCPU));
    if (count == 0) return t.to(dst_device, /*copy=*/false);
    auto fill_arr = [&](auto* base) {
        using T = typename std::remove_pointer<decltype(base)>::type;
        for (int64_t i = 0; i < count; ++i) {
            base[i] = static_cast<T>(s + static_cast<double>(i) * k);
        }
    };
    switch (options.dtype()) {
        case ScalarType::Bool: {
            auto* p = t.data_ptr<bool>();
            for (int64_t i = 0; i < count; ++i)
                p[i] = static_cast<bool>(s + static_cast<double>(i) * k);
            break;
        }
        case ScalarType::Byte:
            fill_arr(t.data_ptr<std::uint8_t>());
            break;
        case ScalarType::Char:
            fill_arr(t.data_ptr<std::int8_t>());
            break;
        case ScalarType::Short:
            fill_arr(t.data_ptr<std::int16_t>());
            break;
        case ScalarType::Int:
            fill_arr(t.data_ptr<std::int32_t>());
            break;
        case ScalarType::Long:
            fill_arr(t.data_ptr<std::int64_t>());
            break;
        case ScalarType::Float:
            fill_arr(t.data_ptr<float>());
            break;
        case ScalarType::Double:
            fill_arr(t.data_ptr<double>());
            break;
        default:
            ZT_LOG_ERROR("arange: unsupported dtype {}",
                         toString(options.dtype()));
    }
    return t.to(dst_device, /*copy=*/false);
}

Tensor arange(Scalar end, TensorOptions options) {
    options = resolved_options(options);
    return arange(Scalar(0), end, Scalar(1), options);
}

// ---- eye ------------------------------------------------------------------
// Built on CPU (host pointer writes for the diagonal) then moved to the
// requested device. Correct for any device without a per-backend kernel.
Tensor eye(int64_t n, TensorOptions options) {
    const Device dst_device =
        options.has_device() ? options.device() : Device(kCPU);
    options = resolved_options(options);
    Tensor::ShapeVector shape{n, n};
    Tensor t(shape, options.dtype(), Device(kCPU));
    t.zero_();
    // Set the diagonal to 1 (handles any dtype via Scalar dispatch).
    const std::size_t esize = t.element_size();
    const int64_t d = std::min(t.size(0), t.size(1));
    auto set_one = [&](void* p) {
        switch (options.dtype()) {
            case ScalarType::Bool:
                *static_cast<bool*>(p) = true;
                break;
            case ScalarType::Byte:
                *static_cast<std::uint8_t*>(p) = 1;
                break;
            case ScalarType::Char:
                *static_cast<std::int8_t*>(p) = 1;
                break;
            case ScalarType::Short:
                *static_cast<std::int16_t*>(p) = 1;
                break;
            case ScalarType::Int:
                *static_cast<std::int32_t*>(p) = 1;
                break;
            case ScalarType::Long:
                *static_cast<std::int64_t*>(p) = 1;
                break;
            case ScalarType::Float:
                *static_cast<float*>(p) = 1.0f;
                break;
            case ScalarType::Double:
                *static_cast<double*>(p) = 1.0;
                break;
            default:
                ZT_LOG_ERROR("eye: unsupported dtype {}",
                             toString(options.dtype()));
        }
    };
    for (int64_t i = 0; i < d; ++i) {
        auto* p = static_cast<std::uint8_t*>(t.data_ptr()) +
                  (i * t.stride(0) + i * t.stride(1)) * esize;
        set_one(p);
    }
    return t.to(dst_device, /*copy=*/false);
}

// ---- from_blob ------------------------------------------------------------
// Most general overload: defined first so the 3- and 4-arg convenience
// overloads can forward to it unambiguously.
Tensor from_blob(void* data,
                 IntArrayRef sizes,
                 IntArrayRef strides,
                 std::function<void(void*)> deleter,
                 TensorOptions options) {
    options = resolved_options(options);
    Tensor::ShapeVector shape(sizes.begin(), sizes.end());
    Tensor::ShapeVector str(strides.begin(), strides.end());
    // When the caller passes no deleter, the Blob must NOT free the buffer
    // (external memory whose lifetime is managed elsewhere). We install a
    // no-op deleter to distinguish this case from an internally-allocated
    // Blob (whose deleter_ stays null and is freed via MemoryManager::Free).
    if (!deleter) {
        deleter = [](void*) { /* external memory: do nothing */ };
    }
    auto blob = std::make_shared<Blob>(options.device(), data, deleter);
    return Tensor(shape, str, data, options.dtype(), blob);
}

Tensor from_blob(void* data,
                 IntArrayRef sizes,
                 IntArrayRef strides,
                 TensorOptions options) {
    return from_blob(
        data, sizes, strides, std::function<void(void*)>{nullptr}, options);
}

Tensor from_blob(void* data, IntArrayRef sizes, TensorOptions options) {
    options = resolved_options(options);
    Tensor::ShapeVector shape(sizes.begin(), sizes.end());
    auto strides = Tensor::ShapeVector(shape.size(), 1);
    // Compute row-major strides.
    if (!shape.empty()) {
        strides[shape.size() - 1] = 1;
        for (std::size_t i = shape.size() - 1; i-- > 0;) {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
    }
    return from_blob(data,
                     sizes,
                     IntArrayRef(strides.data(), strides.size()),
                     std::function<void(void*)>{nullptr},
                     options);
}

// ---- linear algebra (DESIGN §8.5.A) -----------------------------------------
// Thin delegates to the Tensor member methods; they exist so call sites can
// use the free-function PyTorch form (`zt::mm(a, b)`) as well as the method
// form (`a.mm(b)`).

Tensor mm(const Tensor& self, const Tensor& other) { return self.mm(other); }
Tensor bmm(const Tensor& self, const Tensor& other) { return self.bmm(other); }
Tensor matmul(const Tensor& self, const Tensor& other) {
    return self.matmul(other);
}
Tensor addmm(const Tensor& C,
             const Tensor& A,
             const Tensor& B,
             Scalar beta,
             Scalar alpha) {
    return C.addmm(A, B, beta, alpha);
}

// ---- random (DESIGN §8.5.C) -------------------------------------------------

Tensor rand(IntArrayRef size, TensorOptions options, const Generator& gen) {
    options = resolved_options(options);
    Tensor t = empty(size, options);
    kernel::Rand(t, /*from=*/0.0, /*to=*/1.0, gen);
    return t;
}

Tensor randn(IntArrayRef size, TensorOptions options, const Generator& gen) {
    options = resolved_options(options);
    Tensor t = empty(size, options);
    kernel::RandN(t, /*mean=*/0.0, /*stddev=*/1.0, gen);
    return t;
}

Tensor randint(int64_t low, int64_t high, IntArrayRef size,
               TensorOptions options, const Generator& gen) {
    // Default to Long if no dtype specified (PyTorch convention).
    if (!options.has_dtype()) options = options.dtype(ScalarType::Long);
    options = resolved_options(options);
    Tensor t = empty(size, options);
    kernel::RandInt(t, low, high, gen);
    return t;
}

Tensor& uniform_(Tensor& self, double from, double to,
                 const Generator& gen) {
    kernel::Uniform_(self, from, to, gen);
    return self;
}

Tensor& normal_(Tensor& self, double mean, double stddev,
                const Generator& gen) {
    kernel::Normal_(self, mean, stddev, gen);
    return self;
}

Tensor& random_(Tensor& self, int64_t from, int64_t to,
                const Generator& gen) {
    kernel::Random_(self, from, to, gen);
    return self;
}

}  // namespace zt
