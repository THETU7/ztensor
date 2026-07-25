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
