# ztensor

A minimal C++17 CPU + CUDA tensor library (no autograd).

> Design principle: **PyTorch's face (public API), Open3D's skeleton (C++
> implementation architecture)**. See [`docs/DESIGN.md`](docs/DESIGN.md) for
> the full design document.

## Status

Phase 1 (bootstrap) is complete: CMake build, tooling (clang-format /
clang-tidy / git-cliff), core scalar/device/options types, and spdlog-backed
logging. The `Tensor` class and operators land in later phases.

## Requirements

- C++17 compiler (GCC / Clang)
- CMake >= 3.21
- **spdlog** (system-installed, e.g. `dnf install spdlog-devel`)
- Optional: CUDA toolkit (only when `BUILD_CUDA_MODULE=ON`)
- Optional: AMD ROCm/HIP toolkit (only when `BUILD_HIP_MODULE=ON`)
- Optional: Moore Threads MUSA SDK (only when `BUILD_MUSA_MODULE=ON`)
- Optional: `clang-format`, `clang-tidy`, `git-cliff` (for development)

## Build

```bash
# Configure (CPU only, the default)
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Build
cmake --build build

# Run the example
./build/examples/basic
```

With CUDA:

```bash
cmake -B build -DBUILD_CUDA_MODULE=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build
```

With AMD GPU (HIP/ROCm) — mutually exclusive with CUDA. The HIP backend reuses
the CUDA source tree: the same `.cu` files are compiled as HIP and a vendor
header (`include/ztensor/zt/cuda/Vendor.h`) remaps `cuda*`/`cublas*` →
`hip*`/`hipblas*` at compile time, so `BUILD_HIP_MODULE=ON` *also* defines
`BUILD_CUDA_MODULE`. No source changes are needed per op.

```bash
cmake -B build-rocm -DBUILD_HIP_MODULE=ON -DCMAKE_HIP_ARCHITECTURES=native
cmake --build build-rocm
```

Target specific gfx cards with `-DGPU_TARGETS=gfx90a;gfx942;gfx1030;gfx1100`
(or `-DAMDGPU_TARGETS=...`; both forward to `CMAKE_HIP_ARCHITECTURES`).

With Moore Threads GPU (MUSA) — mutually exclusive with CUDA and HIP. As with
HIP, the MUSA backend reuses the CUDA source tree verbatim: the vendor header
remaps `cuda*`/`cublas*` → `musa*`/`mublas*` at compile time, so
`BUILD_MUSA_MODULE=ON` *also* defines `BUILD_CUDA_MODULE`, and no per-op source
changes are needed. The difference is the toolchain: CMake has no native MUSA
language, so the `.cu` files are compiled as **CXX** by Moore Threads' clang
(`mcc`/`clang++`, passed as `CMAKE_CXX_COMPILER`) with `-x musa -mtgpu`, and
`-DZT_MUSA_ARCHITECTURES=21` selects the Moore Threads arch (`mp_21`, MTT S80).

```bash
cmake -B build-musa \
    -DCMAKE_CXX_COMPILER=/usr/local/musa/bin/clang++ \
    -DBUILD_MUSA_MODULE=ON \
    -DZT_MUSA_ARCHITECTURES=21
cmake --build build-musa
```

The CMake configure validates that `CMAKE_CXX_COMPILER` resolves to
`${MUSA_PATH}/bin/clang++` (default `MUSA_PATH=/usr/local/musa`) — only that
driver accepts `-x musa`. MUSA 4.3 only partially implements the async
memory-pool API (the pool-management symbols are absent, and
`musaMallocAsync`/`musaFreeAsync` are declared but not exported), so the vendor
header backs those six `cuda*` symbols with inline async→sync shims onto the
real sync `musaMalloc`/`musaFree`; ztensor's allocator source is untouched, and
the "async" path simply runs synchronously under MUSA. This backend is a
**compile check** — MUSA kernels compile to device code for the listed `mp_<N>`
targets
without a GPU present, but running the GPU-op tests needs a real Moore Threads
device. The `scripts/ci/build_musa.sh` helper builds it inside the local
`localhost/ztensor-musa:rc4.3.0` podman image:

```bash
scripts/ci/build_musa.sh
# Override arches: ZT_MUSA_ARCHITECTURES=21;22;31 scripts/ci/build_musa.sh
# Also run the CPU-only ctest subset: ZT_RUN_TESTS=1 scripts/ci/build_musa.sh
```

## Python wheels

Distributable manylinux wheels (CPU + CUDA 11.8) are built inside a local
`manylinux-cu118` podman image, repaired with `auditwheel`, and smoke-tested:

```bash
scripts/ci/build_wheels.sh both
# CPU:  wheelhouse/ztensor-0.1.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
# CUDA: wheelhouse/ztensor-0.1.0+cu118-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

The CUDA wheel carries a `+cu118` PEP 440 local tag so the two can coexist.
Both expose a flat top-level module — `import ztensor` is unchanged. auditwheel
tags each with its full glibc range (`manylinux_2_27…2_28`); the CUDA wheel
bundles the CUDA runtime libs (~430 MB) for a self-contained install — shrinking
it via `--exclude` + `nvidia-*-cu11` runtime deps is the documented follow-up.

An AMD ROCm (HIP) wheel is built in a separate `localhost/ztensor-rocm:7.14`
podman image (Ubuntu 22.04 / glibc 2.35, ROCm 7.14):

```bash
scripts/ci/build_wheels_rocm.sh
# ROCm: wheelhouse/ztensor-0.1.0+rocm714-cp312-cp312-manylinux_2_35_x86_64.whl
# Override targets: GPU_TARGETS=gfx90a;gfx942;gfx1030;gfx1100
```

Unlike the CUDA wheel, the ROCm wheel **bundles no ROCm libraries** — it ships
only `ztensor.<so>` (plus `libgomp`). A matching **system ROCm 7.x install is
required at runtime** (the convention PyTorch/JAX ROCm wheels follow): bundling
the ROCm libs would pull in the ~250 MB JIT chain ztensor never uses, and
patchelf ≤ 0.18 (every pip-installable version) corrupts the large ROCm ELFs
during auditwheel's soname-rewrite step. The default targets are
`gfx90a;gfx942;gfx1030;gfx1100` (MI200/MI300 + RDNA2/3 dGPUs); override
`GPU_TARGETS` for other cards.

## Development

```bash
# Format check
clang-format --dry-run -Werror $(find include src examples -name '*.cpp' -o -name '*.h')

# Generate changelog from conventional commits
git-cliff -o CHANGELOG.md
```

## Layout

```
docs/        design document
include/     public headers (ztensor/zt/...)
src/         implementation (core / kernel / factory / utility)
examples/    usage examples
tests/       unit tests (later phases)
cmake/       CMake helper modules
```
