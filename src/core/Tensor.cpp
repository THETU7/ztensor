// ztensor/core/Tensor.cpp
//
// Implementation of zt::Tensor. Phase 2 covers shape queries, shape-only
// views (which never touch data, only the {shape,strides,data_ptr} tuple),
// contiguous()/clone()/copy_/fill_/zero_, and to() conversions.

#include "ztensor/zt/Tensor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "ztensor/zt/utility/Log.h"

#include "core/MemoryManager.h"

namespace zt {
namespace {

// Row-major (C-contiguous) strides for `shape`, in elements (NOT bytes).
Tensor::ShapeVector contiguous_strides(const Tensor::ShapeVector& shape) {
    const auto ndim = shape.size();
    Tensor::ShapeVector strides(ndim, 1);
    if (ndim == 0) return strides;
    strides[ndim - 1] = 1;
    for (std::size_t i = ndim - 1; i-- > 0;) {
        const int64_t next = shape[i + 1] > 0 ? shape[i + 1] : 1;
        strides[i] = strides[i + 1] * next;
    }
    return strides;
}

int64_t numel_of(const Tensor::ShapeVector& shape) {
    int64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

// Normalize a (possibly negative) dim index into [0, ndim).
int64_t wrap_dim(int64_t dim, int64_t ndim) {
    ZT_CHECK(ndim > 0, "wrap_dim: tensor has no dimensions");
    if (dim < 0) dim += ndim;
    ZT_CHECK(dim >= 0 && dim < ndim,
             "wrap_dim: dim {} out of range for ndim {}",
             dim,
             ndim);
    return dim;
}

// Resolve a -1 in `view_shape` against numel of the original.
Tensor::ShapeVector resolve_view_shape(IntArrayRef view_shape, int64_t numel) {
    int64_t known = 1;
    int slot = -1;
    for (std::size_t i = 0; i < view_shape.size(); ++i) {
        const int64_t d = view_shape[i];
        if (d == -1) {
            ZT_CHECK(slot == -1, "view: at most one -1 allowed");
            slot = static_cast<int64_t>(i);
        } else {
            ZT_CHECK(d >= 0, "view: negative dim {} not allowed", d);
            known *= d;
        }
    }
    Tensor::ShapeVector out(view_shape.size());
    for (std::size_t i = 0; i < view_shape.size(); ++i) {
        out[i] = view_shape[i];
    }
    if (slot >= 0) {
        ZT_CHECK(known != 0 && numel % known == 0,
                 "view: cannot infer -1; numel={} not divisible by {}",
                 numel,
                 known);
        out[slot] = numel / known;
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

Tensor::Tensor(const ShapeVector& shape, ScalarType dtype, const Device& device)
    : shape_(shape), dtype_(dtype) {
    check_device_supported(device);
    strides_ = contiguous_strides(shape_);
    const std::size_t bytes =
        static_cast<std::size_t>(numel()) * element_size();
    blob_ = std::make_shared<Blob>(bytes, device);
    data_ptr_ = blob_->GetDataPtr();
}

Tensor::Tensor(IntArrayRef shape, ScalarType dtype, const Device& device)
    : Tensor(ShapeVector(shape.begin(), shape.end()), dtype, device) {}

Tensor::Tensor(const ShapeVector& shape,
               const ShapeVector& strides,
               void* data_ptr,
               ScalarType dtype,
               std::shared_ptr<Blob> blob)
    : shape_(shape),
      strides_(strides),
      data_ptr_(data_ptr),
      dtype_(dtype),
      blob_(std::move(blob)) {}

// ---------------------------------------------------------------------------
// Shape queries
// ---------------------------------------------------------------------------

int64_t Tensor::size(int64_t dim) const {
    return shape_[wrap_dim(dim, this->dim())];
}
int64_t Tensor::stride(int64_t dim) const {
    return strides_[wrap_dim(dim, this->dim())];
}

int64_t Tensor::numel() const noexcept { return numel_of(shape_); }

std::size_t Tensor::nbytes() const noexcept {
    if (shape_.empty() || numel() == 0) return 0;
    // Spanned bytes = element_size * sum over strided extent. For contiguous
    // tensors this equals numel * element_size; for arbitrary strides we use
    // the max byte reached.
    const auto esize = element_size();
    // Use the bytes that contiguous() would touch for safety: numel * esize.
    return static_cast<std::size_t>(numel()) * esize;
}

int64_t Tensor::ItemRefOffset() const {
    if (!blob_) return 0;
    const auto base = static_cast<const std::uint8_t*>(blob_->GetDataPtr());
    return static_cast<int64_t>(static_cast<const std::uint8_t*>(data_ptr_) -
                                base);
}

const Device& Tensor::device() const noexcept {
    static const Device kDefaultCPU = Device(kCPU);
    return blob_ ? blob_->GetDevice() : kDefaultCPU;
}

TensorOptions Tensor::options() const noexcept {
    return TensorOptions().dtype(dtype_).device(device());
}

// ---------------------------------------------------------------------------
// is_contiguous / contiguous
// ---------------------------------------------------------------------------

bool Tensor::is_contiguous(MemoryFormat /*mf*/) const {
    // A tensor is row-major contiguous iff strides[i] == product(shape[i+1:]).
    const auto ndim = shape_.size();
    if (ndim == 0) return true;
    int64_t acc = 1;
    for (std::size_t i = ndim; i-- > 0;) {
        if (shape_[i] == 1) continue;  // size-1 dims tolerate any stride
        if (strides_[i] != acc) return false;
        acc *= shape_[i];
    }
    return true;
}

Tensor Tensor::contiguous(MemoryFormat /*mf*/) const {
    if (is_contiguous()) return *this;
    Tensor out(shape_, dtype_, device());
    out.copy_(*this);
    return out;
}

Tensor Tensor::clone() const {
    Tensor out(shape_, dtype_, device());
    out.copy_(*this);
    return out;
}

// ---------------------------------------------------------------------------
// Shape-only views
// ---------------------------------------------------------------------------

Tensor Tensor::view(IntArrayRef sizes) const {
    ZT_CHECK(is_contiguous(),
             "view(): tensor must be contiguous; call .contiguous() first");
    const auto new_shape = resolve_view_shape(sizes, numel());
    ZT_CHECK(numel_of(new_shape) == numel(),
             "view: shape {} is incompatible with numel {}",
             new_shape.size(),
             numel());
    auto new_strides = contiguous_strides(new_shape);
    return Tensor(new_shape, new_strides, data_ptr_, dtype_, blob_);
}

Tensor Tensor::reshape(IntArrayRef sizes) const {
    const auto new_shape = resolve_view_shape(sizes, numel());
    ZT_CHECK(numel_of(new_shape) == numel(), "reshape: incompatible numel");
    if (is_contiguous()) {
        auto new_strides = contiguous_strides(new_shape);
        return Tensor(new_shape, new_strides, data_ptr_, dtype_, blob_);
    }
    return contiguous().reshape(sizes);
}

Tensor Tensor::permute(IntArrayRef dims) const {
    const auto ndim = this->dim();
    ZT_CHECK(static_cast<int64_t>(dims.size()) == ndim,
             "permute: expected {} dims, got {}",
             ndim,
             dims.size());
    ShapeVector seen(ndim, 0);
    ShapeVector new_shape(ndim), new_strides(ndim);
    for (std::size_t i = 0; i < dims.size(); ++i) {
        const int64_t d = wrap_dim(dims[i], ndim);
        ZT_CHECK(seen[d] == 0, "permute: dim {} repeated", d);
        seen[d] = 1;
        new_shape[i] = shape_[d];
        new_strides[i] = strides_[d];
    }
    return Tensor(new_shape, new_strides, data_ptr_, dtype_, blob_);
}

Tensor Tensor::transpose(int64_t dim0, int64_t dim1) const {
    const auto ndim = this->dim();
    dim0 = wrap_dim(dim0, ndim);
    dim1 = wrap_dim(dim1, ndim);
    auto new_shape = shape_;
    auto new_strides = strides_;
    std::swap(new_shape[dim0], new_shape[dim1]);
    std::swap(new_strides[dim0], new_strides[dim1]);
    return Tensor(new_shape, new_strides, data_ptr_, dtype_, blob_);
}

Tensor Tensor::transpose() const {
    ZT_CHECK(dim() == 2, "transpose(): no-arg form requires a 2-D tensor");
    return transpose(0, 1);
}

Tensor Tensor::squeeze() const {
    ShapeVector ns, nst;
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        if (shape_[i] != 1) {
            ns.push_back(shape_[i]);
            nst.push_back(strides_[i]);
        }
    }
    if (ns.empty()) {
        ns.push_back(1);
        nst.push_back(1);
    }  // 0-d corner case -> keep as is
    // Produce a 0-d tensor when all dims were 1.
    if (ns.size() == 1 && shape_.size() > 1 && numel() == 1) {
        // Keep a scalar (shape {}) view.
        return Tensor(ShapeVector{}, ShapeVector{}, data_ptr_, dtype_, blob_);
    }
    return Tensor(ns, nst, data_ptr_, dtype_, blob_);
}

Tensor Tensor::squeeze(int64_t dim) const {
    const auto ndim = this->dim();
    dim = wrap_dim(dim, ndim);
    ZT_CHECK(shape_[dim] == 1,
             "squeeze(): dim {} has size {}, not 1",
             dim,
             shape_[dim]);
    ShapeVector ns, nst;
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        if (static_cast<int64_t>(i) == dim) continue;
        ns.push_back(shape_[i]);
        nst.push_back(strides_[i]);
    }
    return Tensor(ns, nst, data_ptr_, dtype_, blob_);
}

Tensor Tensor::unsqueeze(int64_t dim) const {
    const auto ndim = this->dim();
    int64_t d = dim;
    if (d < 0) d += static_cast<int64_t>(ndim) + 1;
    ZT_CHECK(d >= 0 && d <= static_cast<int64_t>(ndim),
             "unsqueeze: dim {} out of range for ndim {}",
             dim,
             ndim);
    ShapeVector ns, nst;
    for (std::size_t i = 0; i <= shape_.size(); ++i) {
        if (static_cast<int64_t>(i) == d) {
            ns.push_back(1);
            nst.push_back(0);  // stride of a size-1 dim is irrelevant
        }
        if (i < shape_.size()) {
            ns.push_back(shape_[i]);
            nst.push_back(strides_[i]);
        }
    }
    return Tensor(ns, nst, data_ptr_, dtype_, blob_);
}

Tensor Tensor::flatten(int64_t start, int64_t end) const {
    const auto ndim = this->dim();
    if (ndim == 0) return *this;
    start = wrap_dim(start, ndim);
    end = wrap_dim(end, ndim);
    ZT_CHECK(start <= end, "flatten: start {} > end {}", start, end);
    ShapeVector ns, nst;
    for (int64_t i = 0; i < start; ++i) {
        ns.push_back(shape_[i]);
        nst.push_back(strides_[i]);
    }
    int64_t flat = 1;
    for (int64_t i = start; i <= end; ++i) flat *= shape_[i];
    ns.push_back(flat);
    nst.push_back(strides_[end]);
    for (int64_t i = end + 1; i < ndim; ++i) {
        ns.push_back(shape_[i]);
        nst.push_back(strides_[i]);
    }
    return Tensor(ns, nst, data_ptr_, dtype_, blob_);
}

Tensor Tensor::slice(int64_t dim,
                     int64_t start,
                     int64_t end,
                     int64_t step) const {
    ZT_CHECK(step != 0, "slice: step must be non-zero");
    const auto ndim = this->dim();
    dim = wrap_dim(dim, ndim);
    const int64_t len = shape_[dim];
    auto clamp = [len](int64_t x) {
        if (x < 0) x += len;
        if (x < 0) return static_cast<int64_t>(0);
        if (x > len) return len;
        return x;
    };
    int64_t s = clamp(start);
    int64_t e = clamp(end);
    if (step > 0) {
        if (e < s) e = s;
    } else {
        if (e > s) e = s;
    }
    const int64_t new_len =
        step > 0 ? (e - s + step - 1) / step : (s - e + (-step) - 1) / (-step);
    ShapeVector ns = shape_;
    ShapeVector nst = strides_;
    ns[dim] = new_len > 0 ? new_len : 0;
    nst[dim] = strides_[dim] * step;
    auto* base = static_cast<std::uint8_t*>(data_ptr_) +
                 s * strides_[dim] * element_size();
    return Tensor(ns, nst, base, dtype_, blob_);
}

Tensor Tensor::expand(IntArrayRef sizes) const {
    const auto ndim = this->dim();
    ZT_CHECK(static_cast<int64_t>(sizes.size()) >= ndim,
             "expand: target rank {} < source rank {}",
             sizes.size(),
             ndim);
    const auto extra = sizes.size() - ndim;
    ShapeVector ns, nst;
    for (std::size_t i = 0; i < extra; ++i) {
        ns.push_back(sizes[i]);
        nst.push_back(0);
    }
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        const int64_t want = sizes[extra + i];
        ZT_CHECK(want == shape_[i] || shape_[i] == 1,
                 "expand: dim {} has size {}, cannot expand to {}",
                 i,
                 shape_[i],
                 want);
        ns.push_back(want);
        nst.push_back(shape_[i] == 1 ? 0 : strides_[i]);
    }
    return Tensor(ns, nst, data_ptr_, dtype_, blob_);
}

// ---------------------------------------------------------------------------
// to()
// ---------------------------------------------------------------------------

Tensor Tensor::to(ScalarType dtype, bool copy) const {
    return to(device(), dtype, copy);
}

Tensor Tensor::to(const Device& target_device,
                  ScalarType target_dtype,
                  bool copy) const {
    if (!copy && target_dtype == dtype_ && target_device == device()) {
        return *this;
    }
    if (!defined()) {
        return *this;
    }
    Tensor out(shape_, target_dtype, target_device);
    if (target_dtype == dtype_ && target_device == device()) {
        out.copy_(*this);
    } else if (target_dtype == dtype_) {
        // device change only
        out.copy_(*this);
    } else {
        // dtype change: copy with element-wise cast.
        out.copy_(*this);
    }
    return out;
}

Tensor Tensor::to(TensorOptions options, bool copy) const {
    return to(options.device(), options.dtype(), copy);
}

// ---------------------------------------------------------------------------
// Assignment (shallow vs deep) + copy_/fill_/zero_
// ---------------------------------------------------------------------------

Tensor& Tensor::operator=(const Tensor& other) & {
    if (this != &other) {
        shape_ = other.shape_;
        strides_ = other.strides_;
        data_ptr_ = other.data_ptr_;
        dtype_ = other.dtype_;
        blob_ = other.blob_;  // shallow: share Blob
    }
    return *this;
}

Tensor& Tensor::operator=(const Tensor& other) && {
    // rvalue form: deep-copy data.
    copy_(other);
    return *this;
}

Tensor& Tensor::operator=(Scalar v) && {
    fill_(v);
    return *this;
}

// Generic strided -> strided copy with element-wise cast. Handles arbitrary
// strides (broadcast / non-contiguous) and dtype conversions. The actual
// dispatch is inlined into copy_() below via per-element read/write lambdas.

Tensor& Tensor::copy_(const Tensor& src, bool /*non_blocking*/) {
    ZT_CHECK(defined(), "copy_: destination is undefined");
    ZT_CHECK(src.defined(), "copy_: source is undefined");
    ZT_CHECK(shape_ == src.shape_,
             "copy_: shape mismatch {} vs {}",
             src.shape_.size(),
             shape_.size());
    // Allow dtype change (cast) when shapes match.
    if (dtype_ == src.dtype_) {
        // Same dtype: bytewise strided copy.
        const auto ndim = shape_.size();
        const std::size_t esize = element_size();
        if (src.is_contiguous() && is_contiguous()) {
            MemoryManager::Memcpy(device(),
                                  data_ptr_,
                                  src.device(),
                                  src.data_ptr_,
                                  static_cast<std::size_t>(numel()) * esize);
        } else {
            // Element-wise strided memcpy.
            if (ndim == 0) {
                MemoryManager::Memcpy(
                    device(), data_ptr_, src.device(), src.data_ptr_, esize);
            } else {
                ShapeVector idx(ndim, 0);
                auto* db = static_cast<std::uint8_t*>(data_ptr_);
                const auto* sb =
                    static_cast<const std::uint8_t*>(src.data_ptr_);
                while (true) {
                    std::int64_t doff = 0, soff = 0;
                    for (std::size_t i = 0; i < ndim; ++i) {
                        doff += idx[i] * strides_[i];
                        soff += idx[i] * src.strides_[i];
                    }
                    MemoryManager::Memcpy(device(),
                                          db + doff * esize,
                                          src.device(),
                                          sb + soff * esize,
                                          esize);
                    std::size_t i = ndim;
                    while (i-- > 0) {
                        if (++idx[i] < shape_[i]) break;
                        idx[i] = 0;
                    }
                    if (i == static_cast<std::size_t>(-1)) break;
                }
            }
        }
    } else {
        // Different dtype: element-wise cast copy (CPU-only path for now).
        ZT_CHECK(device().is_cpu() && src.device().is_cpu(),
                 "copy_: cross-device cast not supported yet");
        const auto ndim = shape_.size();
        const std::size_t src_esize = src.element_size();
        const std::size_t dst_esize = element_size();
        auto* db = static_cast<std::uint8_t*>(data_ptr_);
        const auto* sb = static_cast<const std::uint8_t*>(src.data_ptr_);
        ShapeVector idx(ndim, 0);
        while (true) {
            std::int64_t doff = 0, soff = 0;
            for (std::size_t i = 0; i < ndim; ++i) {
                doff += idx[i] * strides_[i];
                soff += idx[i] * src.strides_[i];
            }
            auto read_double = [&](const void* p) -> double {
                switch (src.dtype_) {
                    case ScalarType::Bool:
                        return static_cast<double>(
                            *static_cast<const bool*>(p));
                    case ScalarType::Byte:
                        return static_cast<double>(
                            *static_cast<const std::uint8_t*>(p));
                    case ScalarType::Char:
                        return static_cast<double>(
                            *static_cast<const std::int8_t*>(p));
                    case ScalarType::Short:
                        return static_cast<double>(
                            *static_cast<const std::int16_t*>(p));
                    case ScalarType::Int:
                        return static_cast<double>(
                            *static_cast<const std::int32_t*>(p));
                    case ScalarType::Long:
                        return static_cast<double>(
                            *static_cast<const std::int64_t*>(p));
                    case ScalarType::Float:
                        return static_cast<double>(
                            *static_cast<const float*>(p));
                    case ScalarType::Double:
                        return static_cast<double>(
                            *static_cast<const double*>(p));
                    default:
                        ZT_LOG_ERROR("copy_: unsupported source dtype {}",
                                     toString(src.dtype_));
                }
            };
            auto write_double = [&](void* p, double v) {
                switch (dtype_) {
                    case ScalarType::Bool:
                        *static_cast<bool*>(p) = (v != 0);
                        break;
                    case ScalarType::Byte:
                        *static_cast<std::uint8_t*>(p) =
                            static_cast<std::uint8_t>(v);
                        break;
                    case ScalarType::Char:
                        *static_cast<std::int8_t*>(p) =
                            static_cast<std::int8_t>(v);
                        break;
                    case ScalarType::Short:
                        *static_cast<std::int16_t*>(p) =
                            static_cast<std::int16_t>(v);
                        break;
                    case ScalarType::Int:
                        *static_cast<std::int32_t*>(p) =
                            static_cast<std::int32_t>(v);
                        break;
                    case ScalarType::Long:
                        *static_cast<std::int64_t*>(p) =
                            static_cast<std::int64_t>(v);
                        break;
                    case ScalarType::Float:
                        *static_cast<float*>(p) = static_cast<float>(v);
                        break;
                    case ScalarType::Double:
                        *static_cast<double*>(p) = v;
                        break;
                    default:
                        ZT_LOG_ERROR("copy_: unsupported dst dtype {}",
                                     toString(dtype_));
                }
            };
            write_double(db + doff * dst_esize,
                         read_double(sb + soff * src_esize));
            std::size_t i = ndim;
            while (i-- > 0) {
                if (++idx[i] < shape_[i]) break;
                idx[i] = 0;
            }
            if (i == static_cast<std::size_t>(-1)) break;
        }
    }
    return *this;
}

Tensor& Tensor::fill_(Scalar v) {
    ZT_CHECK(defined(), "fill_: tensor is undefined");
    // Dispatch on dtype: cast v and fill element by element (handles strided).
    const std::size_t esize = element_size();
    const auto ndim = shape_.size();
    auto fill_one = [&](void* p) {
        switch (dtype_) {
            case ScalarType::Bool:
                *static_cast<bool*>(p) = v.toBool();
                break;
            case ScalarType::Byte:
                *static_cast<std::uint8_t*>(p) =
                    static_cast<std::uint8_t>(v.toInt64());
                break;
            case ScalarType::Char:
                *static_cast<std::int8_t*>(p) =
                    static_cast<std::int8_t>(v.toInt64());
                break;
            case ScalarType::Short:
                *static_cast<std::int16_t*>(p) =
                    static_cast<std::int16_t>(v.toInt64());
                break;
            case ScalarType::Int:
                *static_cast<std::int32_t*>(p) =
                    static_cast<std::int32_t>(v.toInt64());
                break;
            case ScalarType::Long:
                *static_cast<std::int64_t*>(p) = v.toInt64();
                break;
            case ScalarType::Float:
                *static_cast<float*>(p) = static_cast<float>(v.toDouble());
                break;
            case ScalarType::Double:
                *static_cast<double*>(p) = v.toDouble();
                break;
            default:
                ZT_LOG_ERROR("fill_: unsupported dtype {}", toString(dtype_));
        }
    };
    if (is_contiguous()) {
        if (dtype_ == ScalarType::Float) {
            const float fv = static_cast<float>(v.toDouble());
            std::fill_n(static_cast<float*>(data_ptr_), numel(), fv);
        } else if (dtype_ == ScalarType::Long) {
            const std::int64_t iv = v.toInt64();
            std::fill_n(static_cast<std::int64_t*>(data_ptr_), numel(), iv);
        } else {
            // generic element-wise
            for (int64_t i = 0; i < numel(); ++i) {
                fill_one(static_cast<std::uint8_t*>(data_ptr_) + i * esize);
            }
        }
    } else {
        ShapeVector idx(ndim, 0);
        while (true) {
            std::int64_t off = 0;
            for (std::size_t i = 0; i < ndim; ++i) off += idx[i] * strides_[i];
            fill_one(static_cast<std::uint8_t*>(data_ptr_) + off * esize);
            std::size_t i = ndim;
            while (i-- > 0) {
                if (++idx[i] < shape_[i]) break;
                idx[i] = 0;
            }
            if (i == static_cast<std::size_t>(-1)) break;
        }
    }
    return *this;
}

Tensor& Tensor::zero_() {
    ZT_CHECK(defined(), "zero_: tensor is undefined");
    if (is_contiguous()) {
        if (data_ptr_ != nullptr) {
            std::memset(data_ptr_,
                        0,
                        static_cast<std::size_t>(numel()) * element_size());
        }
    } else {
        fill_(Scalar(0));
    }
    return *this;
}

// ---------------------------------------------------------------------------
// string
// ---------------------------------------------------------------------------

std::string Tensor::string() const {
    std::ostringstream oss;
    oss << "zt::Tensor[";
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        oss << shape_[i];
        if (i + 1 < shape_.size()) oss << ",";
    }
    oss << "]{" << toString(dtype_) << "," << device().string() << "}";
    return oss.str();
}

}  // namespace zt
