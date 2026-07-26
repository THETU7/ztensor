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
#include <vector>

#include "ztensor/zt/ArrayRef.h"
#include "ztensor/zt/Blob.h"
#include "ztensor/zt/Device.h"
#include "ztensor/zt/dlpack.h"
#include "ztensor/zt/MemoryFormat.h"
#include "ztensor/zt/Scalar.h"
#include "ztensor/zt/ScalarType.h"
#include "ztensor/zt/SmallVector.h"
#include "ztensor/zt/TensorKey.h"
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

    // The Blob backing this view (shared with all views of the same storage).
    // Exposed so internal ops that build a new strided view of the SAME blob
    // (e.g. advanced-indexing restrihe) can do so outside Tensor.cpp.
    std::shared_ptr<Blob> GetBlob() const noexcept { return blob_; }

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
    // Move to `device`, preserving dtype.
    Tensor to(const Device& device, bool copy = false) const;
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

    // ── element-wise arithmetic (out-of-place) ─────────────────────────────
    // Dtypes follow PyTorch/NumPy: arithmetic promotes the two operands via
    // promoteTypes, except `div` of two non-floating (integer/bool) tensors ->
    // Float (NumPy true division). `other` may be a Tensor (broadcast) or a
    // Scalar (wrapped as a 0-d tensor). `alpha` scales `other` for add/sub.
    Tensor add(const Tensor& other, const Scalar& alpha = 1) const;
    Tensor sub(const Tensor& other, const Scalar& alpha = 1) const;
    Tensor mul(const Tensor& other) const;
    Tensor div(const Tensor& other) const;
    Tensor neg() const;
    Tensor add(Scalar other, const Scalar& alpha = 1) const;
    Tensor sub(Scalar other, const Scalar& alpha = 1) const;
    Tensor mul(Scalar other) const;
    Tensor div(Scalar other) const;

    // ── element-wise arithmetic (inplace) ──────────────────────────────────
    // Computed out-of-place into a temporary and copied back (so dtype
    // promotion + cast are handled by copy_). The broadcast result shape must
    // match self's shape, else this throws.
    Tensor& add_(const Tensor& other, const Scalar& alpha = 1);
    Tensor& sub_(const Tensor& other, const Scalar& alpha = 1);
    Tensor& mul_(const Tensor& other);
    Tensor& div_(const Tensor& other);
    Tensor& neg_();
    Tensor& add_(Scalar other, const Scalar& alpha = 1);
    Tensor& sub_(Scalar other, const Scalar& alpha = 1);
    Tensor& mul_(Scalar other);
    Tensor& div_(Scalar other);

    // Compound assignment (member: mutates *this, returns *this).
    Tensor& operator+=(const Tensor& other) { return add_(other); }
    Tensor& operator-=(const Tensor& other) { return sub_(other); }
    Tensor& operator*=(const Tensor& other) { return mul_(other); }
    Tensor& operator/=(const Tensor& other) { return div_(other); }
    Tensor& operator+=(Scalar other) { return add_(other); }
    Tensor& operator-=(Scalar other) { return sub_(other); }
    Tensor& operator*=(Scalar other) { return mul_(other); }
    Tensor& operator/=(Scalar other) { return div_(other); }

    // ── comparisons (Bool output) ──────────────────────────────────────────
    // Inputs are promoted to a common dtype, compared element-wise (with
    // broadcasting), and the result is a Bool tensor.
    Tensor eq(const Tensor& other) const;
    Tensor ne(const Tensor& other) const;
    Tensor lt(const Tensor& other) const;
    Tensor le(const Tensor& other) const;
    Tensor gt(const Tensor& other) const;
    Tensor ge(const Tensor& other) const;
    Tensor eq(Scalar other) const;
    Tensor ne(Scalar other) const;
    Tensor lt(Scalar other) const;
    Tensor le(Scalar other) const;
    Tensor gt(Scalar other) const;
    Tensor ge(Scalar other) const;

    // ── indexing ───────────────────────────────────────────────────────────
    // Read: `t.index({Index(1), Slice(0,3), Tensor(idx)})`. With no Tensor
    // keys present the result is a zero-copy view (basic indexing: int +
    // slice); with any Tensor key it is a materialized gather (advanced
    // indexing). Boolean Tensor keys are masks, expanded to int64 internally.
    Tensor index(const std::vector<TensorKey>& keys) const;

    // Write: in-place scatter of `value` into the indexed locations.
    // `value` broadcasts to the indexed result shape. Non-atomic — duplicate
    // indices give last-writer-wins (matches PyTorch `index_put_`).
    Tensor& index_put_(const std::vector<TensorKey>& keys, const Tensor& value);
    Tensor& index_put_(const std::vector<TensorKey>& keys, Scalar value);

    // Single-key convenience overloads (each forwards to index()).
    Tensor operator[](int64_t i) const;
    Tensor operator[](const SliceSpec& s) const;
    Tensor operator[](const Tensor& idx) const;

    // ── reductions ─────────────────────────────────────────────────────────
    // Full reduction (all axes) collapses to a 0-d scalar; the `dims` overloads
    // reduce specific axes. keepdim keeps reduced axes as size 1. Output dtype:
    // sum/min/max preserve the input dtype; mean of an integer tensor is Float
    // (else the input dtype).
    Tensor sum() const;
    Tensor mean() const;
    Tensor max() const;
    Tensor min() const;
    Tensor sum(IntArrayRef dims, bool keepdim = false) const;
    Tensor mean(IntArrayRef dims, bool keepdim = false) const;
    Tensor max(IntArrayRef dims, bool keepdim = false) const;
    Tensor min(IntArrayRef dims, bool keepdim = false) const;

    // ── linear algebra (DESIGN §8.5.A) ─────────────────────────────────────
    // Only Float / Double / Half are supported. BFloat16 and integer matmul
    // are rejected. Half is computed in float on the CPU (cast back) and
    // natively via cuBLAS on CUDA.
    //
    // mm:    2D·2D -> 2D. (self {m,k}, other {k,n} -> {m,n}.)
    // bmm:   3D·3D -> 3D, batch dim must match (no broadcast).
    // matmul: N-d, broadcasts batch dims (all but the last 2). 1D operands
    //         are unsqueezed to 2D and the injected dim squeezed back.
    Tensor mm(const Tensor& other) const;
    Tensor bmm(const Tensor& other) const;
    Tensor matmul(const Tensor& other) const;
    // out = beta*self + alpha*(A@B). self is the bias (C); A {m,k}, B {k,n}.
    // Output dtype follows promote(self, A, B).
    Tensor addmm(const Tensor& A,
                 const Tensor& B,
                 Scalar beta = 1,
                 Scalar alpha = 1) const;

    // ── random (DESIGN §8.5.C) ───────────────────────────────────────────
    // Factory members that fill `*this` with random samples. Each has a
    // free-function counterpart declared in TensorFactories.h.
    //
    // uniform_([from, to)): fill with uniform samples, preserve this dtype.
    // normal_(mean, stddev): fill with normal samples, preserve this dtype.
    // random_(from, to): fill with uniform integers, preserve this dtype.
    Tensor& uniform_(double from, double to);
    Tensor& normal_(double mean, double stddev);
    Tensor& random_(int64_t from, int64_t to);

    // ── DLPack (DESIGN §8.5.D) ───────────────────────────────────────────
    // Zero-copy export/import via the DLPack C ABI. Strides are converted
    // between ztensor's element-count convention and DLPack's byte convention
    // automatically.
    struct DLManagedTensorVersioned* ToDLPack() const;
    static Tensor FromDLPack(const struct DLManagedTensorVersioned* dlmt);
    static Tensor FromDLPack(const struct DLManagedTensor* dlmt);  // v0 compat

    // ── CUDA memory pool (DESIGN §8.5.E E-4) ──────────────────────────────
    // Static helpers for diagnostics and lifecycle management of the four-tier
    // CUDA cache allocator.  No-ops when BUILD_CUDA_MODULE is off.
#ifdef BUILD_CUDA_MODULE
    static void PrintMemoryPoolStats();
    static void TrimMemoryPool();
    static void ShutdownMemoryPool();
#endif  // BUILD_CUDA_MODULE

    // Per-tensor stream operations.  cudaStream_t is only visible under
    // NVCC, so these are guarded with __CUDACC__ rather than
    // BUILD_CUDA_MODULE (same discipline as CUDAUtils.h).
#ifdef __CUDACC__
    // Notify the memory pool that `*this`'s backing memory will be used on
    // `stream` in addition to its current home stream.  Must be called
    // before work is enqueued on that stream.
    void record_stream(cudaStream_t stream);

    // Move `*this`'s backing memory home stream to `stream`.  Future reads/
    // writes are expected to happen there.  The old home becomes a recorded
    // extra use.
    void set_stream(cudaStream_t stream);
#endif  // __CUDACC__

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

// ---------------------------------------------------------------------------
// Free operators (PyTorch-style triple overloads).
//
// `==`/`!=`/`<`/... return a Bool TENSOR (element-wise), matching NumPy/PyTorch
// — NOT a single bool. Every operator here is a thin delegate to a member
// method, except `operator/(Scalar, Tensor)`, which needs a 0-d numerator
// tensor and is therefore declared here but defined out-of-line in Tensor.cpp.
// ---------------------------------------------------------------------------

// Unary negation.
inline Tensor operator-(const Tensor& self) { return self.neg(); }

// Arithmetic: Tensor <-> Tensor.
inline Tensor operator+(const Tensor& a, const Tensor& b) { return a.add(b); }
inline Tensor operator-(const Tensor& a, const Tensor& b) { return a.sub(b); }
inline Tensor operator*(const Tensor& a, const Tensor& b) { return a.mul(b); }
inline Tensor operator/(const Tensor& a, const Tensor& b) { return a.div(b); }

// Arithmetic: Tensor <-> Scalar.
inline Tensor operator+(const Tensor& a, Scalar b) { return a.add(b); }
inline Tensor operator-(const Tensor& a, Scalar b) { return a.sub(b); }
inline Tensor operator*(const Tensor& a, Scalar b) { return a.mul(b); }
inline Tensor operator/(const Tensor& a, Scalar b) { return a.div(b); }

// Arithmetic: Scalar <-> Tensor (+ and * are commutative; - flips via
// (-b)+a; / is defined out-of-line below).
inline Tensor operator+(Scalar a, const Tensor& b) { return b.add(a); }
inline Tensor operator*(Scalar a, const Tensor& b) { return b.mul(a); }
inline Tensor operator-(Scalar a, const Tensor& b) { return b.neg().add(a); }
Tensor operator/(Scalar a, const Tensor& b);  // defined in Tensor.cpp

// Comparisons: Tensor <-> Tensor.
inline Tensor operator==(const Tensor& a, const Tensor& b) { return a.eq(b); }
inline Tensor operator!=(const Tensor& a, const Tensor& b) { return a.ne(b); }
inline Tensor operator<(const Tensor& a, const Tensor& b) { return a.lt(b); }
inline Tensor operator<=(const Tensor& a, const Tensor& b) { return a.le(b); }
inline Tensor operator>(const Tensor& a, const Tensor& b) { return a.gt(b); }
inline Tensor operator>=(const Tensor& a, const Tensor& b) { return a.ge(b); }

// Comparisons: Tensor <-> Scalar.
inline Tensor operator==(const Tensor& a, Scalar b) { return a.eq(b); }
inline Tensor operator!=(const Tensor& a, Scalar b) { return a.ne(b); }
inline Tensor operator<(const Tensor& a, Scalar b) { return a.lt(b); }
inline Tensor operator<=(const Tensor& a, Scalar b) { return a.le(b); }
inline Tensor operator>(const Tensor& a, Scalar b) { return a.gt(b); }
inline Tensor operator>=(const Tensor& a, Scalar b) { return a.ge(b); }

// Comparisons: Scalar <-> Tensor. eq/ne are symmetric; the ordered comparisons
// reverse (a<b  <=>  b>a, etc.).
inline Tensor operator==(Scalar a, const Tensor& b) { return b.eq(a); }
inline Tensor operator!=(Scalar a, const Tensor& b) { return b.ne(a); }
inline Tensor operator<(Scalar a, const Tensor& b) { return b.gt(a); }
inline Tensor operator<=(Scalar a, const Tensor& b) { return b.ge(a); }
inline Tensor operator>(Scalar a, const Tensor& b) { return b.lt(a); }
inline Tensor operator>=(Scalar a, const Tensor& b) { return b.le(a); }

}  // namespace zt
