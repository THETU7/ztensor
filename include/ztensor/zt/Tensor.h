// ztensor/zt/Tensor.h
//
// zt::Tensor: a multi-dimensional view of a Blob. Modeled on Open3D's
// open3d::core::Tensor (a {shape, strides, data_ptr, dtype, shared_ptr<Blob>}
// tuple) and exposing a PyTorch-flavored public API.
//
// Phase 2 scope: shape queries, shape-only views (view/reshape/permute/...),
// contiguous()/clone()/copy_()/to(), and the empty/zeros/ones/full/eye/
// arange/from_blob factories. Arithmetic operators arrive in phase 3.
//
// Ownership semantics (Open3D parity):
//   * Tensor is a non-owning view; Blob is the sole owner.
//   * `a = b` is a SHALLOW copy (shares Blob).
//   * Assignment to an rvalue Tensor, e.g. `a[i] = b` (indexing lands later),
//     is a DEEP copy. This is expressed with ref-qualifiers (`&` vs `&&`).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "ztensor/zt/ArrayRef.h"
#include "ztensor/zt/Blob.h"
#include "ztensor/zt/Device.h"
#include "ztensor/zt/MemoryFormat.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/SmallVector.h"
#include "ztensor/zt/TensorOptions.h"
#include "ztensor/zt/utility/Log.h"

namespace zt {

class Tensor {
public:
    // ── shape / strides storage ────────────────────────────────────────────
    using ShapeVector = SmallVector<int64_t, 4>;

    // ── constructors ───────────────────────────────────────────────────────

    // Default-constructed tensor: no Blob, scalar_type Undefined, shape {0}.
    Tensor() = default;

    // Copy / move are shallow (share Blob); they must be defaulted explicitly
    // because we declare user-provided copy-assignment operators below.
    Tensor(const Tensor&) noexcept = default;
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&&) & noexcept = default;

    // Allocate a new contiguous tensor (uninitialized values).
    Tensor(const ShapeVector& shape, ScalarType dtype, const Device& device);

    // Permissive IntArrayRef overload (so {2, 3} works).
    Tensor(IntArrayRef shape, ScalarType dtype, const Device& device);

    // Fully specified view over an existing Blob: highest freedom, used by all
    // view operations (view/reshape/transpose/...).
    Tensor(const ShapeVector& shape,
           const ShapeVector& strides,
           void* data_ptr,
           ScalarType dtype,
           std::shared_ptr<Blob> blob);

    // ── query: shape / dtype / device ──────────────────────────────────────
    int64_t dim() const noexcept { return static_cast<int64_t>(shape_.size()); }
    int64_t ndimension() const noexcept { return dim(); }
    IntArrayRef sizes() const noexcept {
        return IntArrayRef(shape_.data(), shape_.size());
    }
    IntArrayRef strides() const noexcept {
        return IntArrayRef(strides_.data(), strides_.size());
    }
    int64_t size(int64_t dim) const;
    int64_t stride(int64_t dim) const;
    int64_t numel() const noexcept;
    std::size_t nbytes() const noexcept;  // bytes spanned by the view
    std::size_t element_size() const noexcept {
        return zt::elementSize(dtype_);
    }
    int64_t ItemRefOffset() const;  // byte offset of data_ptr_ into the blob

    ScalarType scalar_type() const noexcept { return dtype_; }
    const Device& device() const noexcept;
    bool is_cpu() const noexcept { return device().is_cpu(); }
    bool is_cuda() const noexcept { return device().is_cuda(); }
    bool defined() const noexcept { return blob_ != nullptr; }
    TensorOptions options() const noexcept;

    // ── data access ────────────────────────────────────────────────────────
    void* data_ptr() noexcept { return data_ptr_; }
    const void* data_ptr() const noexcept { return data_ptr_; }
    template<typename T>
    T* data_ptr() noexcept {
        return static_cast<T*>(data_ptr_);
    }
    template<typename T>
    const T* data_ptr() const noexcept {
        return static_cast<const T*>(data_ptr_);
    }

    // Read a 0-d (or size-1) tensor as a scalar.
    template<typename T>
    T item() const;

    // ── shape-only views (zero-copy, share Blob) ───────────────────────────
    Tensor contiguous(MemoryFormat mf = MemoryFormat::Contiguous) const;
    bool is_contiguous(MemoryFormat mf = MemoryFormat::Contiguous) const;

    Tensor view(IntArrayRef sizes) const;
    Tensor reshape(IntArrayRef sizes) const;
    Tensor permute(IntArrayRef dims) const;
    Tensor transpose(int64_t dim0, int64_t dim1) const;
    Tensor transpose() const;  // 2-D special case
    Tensor squeeze() const;
    Tensor squeeze(int64_t dim) const;
    Tensor unsqueeze(int64_t dim) const;
    Tensor flatten(int64_t start = 0, int64_t end = -1) const;
    Tensor slice(int64_t dim,
                 int64_t start,
                 int64_t end,
                 int64_t step = 1) const;
    Tensor expand(IntArrayRef sizes) const;
    Tensor broadcast_to(IntArrayRef sizes) const { return expand(sizes); }
    Tensor clone() const;

    // ── conversion ─────────────────────────────────────────────────────────
    Tensor to(TensorOptions options, bool copy = false) const;
    Tensor to(ScalarType dtype, bool copy = false) const;
    Tensor to(const Device& device, ScalarType dtype, bool copy = false) const;
    Tensor cpu() const { return to(Device(kCPU), dtype_, /*copy=*/false); }
    Tensor cuda() const { return to(Device(kCUDA), dtype_, /*copy=*/false); }

    // ── inplace writes ─────────────────────────────────────────────────────
    // lvalue assignment = shallow copy (view-sharing), matching NumPy/PyTorch.
    Tensor& operator=(const Tensor& other) &;
    // rvalue assignment = deep copy of `other`'s data into `*this`'s buffer.
    // Used by `a[i] = b` style expressions once indexing is implemented.
    Tensor& operator=(const Tensor& other) &&;
    // Fill from a scalar (deep).
    Tensor& operator=(Scalar v) &&;

    // Copy `src` into `*this` (deep). Requires same shape & dtype.
    Tensor& copy_(const Tensor& src, bool non_blocking = false);
    // Fill the whole view with `v` (deep).
    Tensor& fill_(Scalar v);
    Tensor& zero_();

    // ── string repr ────────────────────────────────────────────────────────
    std::string string() const;

private:
    ShapeVector shape_ = {0};
    ShapeVector strides_ = {1};
    void* data_ptr_ = nullptr;
    ScalarType dtype_ = ScalarType::Undefined;
    std::shared_ptr<Blob> blob_;  // may be nullptr (default-constructed).

    friend Tensor empty(IntArrayRef, TensorOptions);
    friend Tensor from_blob(void*,
                            IntArrayRef,
                            IntArrayRef,
                            std::function<void(void*)>,
                            TensorOptions);
};

// Static_asserts on sizeof would go here; intentionally omitted so the layout
// can evolve.

// ---------------------------------------------------------------------------
// Templates (defined inline).
// ---------------------------------------------------------------------------

template<typename T>
T Tensor::item() const {
    ZT_CHECK(numel() == 1,
             "item(): expected a single-element tensor, got numel={}",
             numel());
    ZT_CHECK(CppTypeToScalarType<T>::value == dtype_,
             "item(): dtype mismatch (requested {})",
             toString(CppTypeToScalarType<T>::value));
    return *data_ptr<T>();
}

}  // namespace zt
