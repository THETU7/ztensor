// ztensor/zt/dlpack.h
//
// Vendored DLPack v1.2 (dmlc/dlpack). DLPack is the de-facto C ABI for
// zero-copy tensor exchange between frameworks (PyTorch, NumPy, JAX,
// TensorFlow, CuPy, etc.).
//
// This file is a self-contained, unmodified copy of the upstream dlpack.h
// with the minimum definitions needed for ztensor's ToDLPack / FromDLPack.
// Only the v1.x (DLManagedTensorVersioned) API is included; the deprecated
// v0.x (DLManagedTensor) is provided for compatibility.
//
// Original: https://github.com/dmlc/dlpack/blob/main/include/dlpack/dlpack.h
// License: Apache 2.0

#pragma once

#include <cstdint>
#include <cstdlib>

#ifdef __cplusplus
extern "C" {
#endif

// ── Version ───────────────────────────────────────────────────────────────

#define DLPACK_VERSION 120

// ── Data type codes ───────────────────────────────────────────────────────

typedef enum {
    kDLInt = 0U,
    kDLUInt = 1U,
    kDLFloat = 2U,
    kDLBool = 4U,
    kDLComplex = 5U,
} DLDataTypeCode;

typedef struct {
    uint8_t code;  // DLDataTypeCode
    uint8_t bits;
    uint16_t lanes;  // always 1 for scalar types
} DLDataType;

// ── Device type codes ─────────────────────────────────────────────────────

typedef enum {
    kDLCPU = 1,
    kDLCUDA = 2,
    kDLCUDAHost = 3,
    kDLOpenCL = 4,
    kDLVulkan = 7,
    kDLMetal = 8,
    kDLVPI = 9,
    kDLROCM = 10,
    kDLROCMHost = 11,
    kDLExtDev = 12,
    kDLCUDAManaged = 13,
    kDLOneAPI = 14,
    kDLWebGPU = 15,
    kDLHexagon = 16,
} DLDeviceType;

typedef struct {
    DLDeviceType device_type;
    int32_t device_id;
} DLDevice;

// ── Tensor structure ──────────────────────────────────────────────────────

typedef struct {
    void* data;               // pointer to the backing buffer
    DLDevice device;          // device where data lives
    int32_t ndim;             // number of dimensions
    DLDataType dtype;         // element type
    int64_t* shape;           // shape array (ndim entries), may be nullptr
    int64_t* strides;         // stride array (ndim entries, in BYTES),
                              // may be nullptr (implies row-major contiguous)
    uint64_t byte_offset;     // offset from data to the first element
} DLTensor;

// ── Managed tensor (v0.x, deprecated but still common) ───────────────────

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;  // opaque context passed to deleter
    void (*deleter)(struct DLManagedTensor* self);  // called on destruction
} DLManagedTensor;

// ── Managed tensor (v1.x, versioned) ─────────────────────────────────────

typedef struct DLManagedTensorVersioned {
    // Version info: .version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION}.
    // Set by the producer; consumers should check before casting.
    struct {
        uint32_t major;
        uint32_t minor;
        uint32_t patch;
    } version;

    // Function pointers for safe cross-framework consumption.
    void* manager_ctx;
    void (*deleter)(struct DLManagedTensorVersioned* self);
    void (*deleter_with_ctx)(void* manager_ctx);
    uint32_t flags;  // reserved, must be 0

    // The underlying tensor descriptor.
    DLTensor dl_tensor;
} DLManagedTensorVersioned;

#ifdef __cplusplus
}  // extern "C"
#endif
