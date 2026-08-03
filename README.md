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
- CMake >= 3.18
- **spdlog** (system-installed, e.g. `dnf install spdlog-devel`)
- Optional: CUDA toolkit (only when `BUILD_CUDA_MODULE=ON`)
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
