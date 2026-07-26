# AGENTS.md

> Onboarding guide for AI agents (and human contributors) working on ztensor.
> Read this first. For the full design rationale, see [`docs/DESIGN.md`](docs/DESIGN.md).

## What ztensor is

A minimal C++17 CPU + CUDA tensor library, **no autograd**. Design principle:
**PyTorch's face (public API), Open3D's skeleton (C++ implementation)**.

- Namespace: `zt` (`zt::Tensor`, `zt::empty`, ...).
- `Tensor` is a non-owning view; `Blob` is the sole memory owner. Slicing /
  transposing / viewing shares the `Blob` zero-copy via `shared_ptr<Blob>`.
- Device dispatch is plain `if (IsCPU()) ... else if (IsCUDA()) ...`; dtype
  dispatch is a macro (`DISPATCH_SCALARTYPE_TO_TEMPLATE`, lands in phase 3).
  There is **no** PyTorch-style op dispatcher.

## Where the design lives

[`docs/DESIGN.md`](docs/DESIGN.md) is the **single source of truth** for
architecture, API contracts, and the phase plan. If implementation and
DESIGN.md ever conflict, DESIGN.md wins (update it deliberately if a decision
changes). AGENTS.md is the quick-start companion; DESIGN.md is the spec.

## Current status (phase 2 complete)

| Phase | Status | Delivers |
|---|---|---|
| 1. Bootstrap | ✅ done | CMake, tooling (clang-format/clang-tidy/git-cliff), core scalar/device/options types, spdlog logger |
| 2. Tensor semantics | ✅ done | `Tensor`/`Blob`/`MemoryManager` (CPU), factories, shape-only views, `copy_`/`to`, ref-qualifier assignment |
| 3. CPU operators | next | `ParallelFor`, `Dispatch.h`, `Indexer`, elementwise/reduction op quartet (`Op{.h,.cpp,CPU.cpp}`) |
| 4. CUDA backend | — | `MemoryManagerCUDA`, `ParallelForCUDA`, per-op `OpCUDA.cu` |
| 5. Polish | — | indexing, matmul (cuBLAS/Eigen), Half/BFloat16, DLPack, sanitizers (GoogleTest landed early — see `tests/`) |

Check the phase-2 acceptance criteria in DESIGN.md §8/§11 before treating
anything as done.

## Build

> ⚠️ **Default compiler is clang.** Pass `-DCMAKE_C_COMPILER=clang
> -DCMAKE_CXX_COMPILER=clang++` (and `-DCMAKE_CUDA_HOST_COMPILER=clang++`
> when enabling CUDA) on every configure. GCC still builds, but the project
> is validated against clang first; treat a clang-only failure as a real bug
> even if GCC accepts the code.

> ⚠️ **Sandbox caveat:** in this environment the shell `PATH` is shadowed by
> an AppImage wrapper at `/home/thetu/AppImages/`, which makes bare `cmake`
> resolve to a broken shim and emit `Could not find CMAKE_ROOT`. The system
> `/usr/bin/cmake` works, but only when invoked with a clean environment.
> **Always build with:**
> ```bash
> env -i PATH=/usr/bin:/bin HOME=$HOME /usr/bin/cmake -B build \
>     -DCMAKE_BUILD_TYPE=Debug \
>     -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
> env -i PATH=/usr/bin:/bin HOME=$HOME /usr/bin/cmake --build build -j
> ./build/tests/zt_sanity_test
> ./build/examples/basic
> ```
> Run these under `dangerouslyDisableSandbox: true`. The same applies to
> `clang-format`, `git-cliff`, and `ctest` — invoke the absolute binary under
> `/usr/bin` (or `/home/thetu/.cargo/bin/git-cliff`) with a clean `env -i`.

CUDA is opt-in and off by default:
```bash
env -i PATH=/usr/bin:/bin HOME=$HOME /usr/bin/cmake -B build \
    -DBUILD_CUDA_MODULE=ON -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_CUDA_HOST_COMPILER=clang++
```

Toolchain on this machine (verified): CMake 4.3, clang 22.1.8 (default),
GCC 16.1, CUDA 13.2, clang-format / clang-tidy, git-cliff 2.13.1,
spdlog 1.15.3 (system-installed).

### Coverage report (clang source-based, opt-in)

`ZT_ENABLE_COVERAGE=ON` adds clang's `-fprofile-instr-generate
-fcoverage-mapping` (forced `-O0 -g`) via the `zt::warnings` INTERFACE target,
then a `coverage` build target renders the report. **Clang-only** — on GCC the
option is warned and ignored (no flags, no target), matching
`ZT_ENABLE_SANITIZER`. `llvm-profdata`/`llvm-cov` must be on `PATH`.

```bash
env -i PATH=/usr/bin:/bin HOME=$HOME /usr/bin/cmake -B build \
    -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DZT_ENABLE_COVERAGE=ON
env -i PATH=/usr/bin:/bin HOME=$HOME /usr/bin/cmake --build build -j
env -i PATH=/usr/bin:/bin HOME=$HOME /usr/bin/cmake --build build --target coverage
# → build/coverage/zt.profdata      merged profile
# → build/coverage/coverage.json    machine-readable (region/branch/function)
# → build/coverage/html/index.html  annotated source tree
# → per-file region/line/branch/function table printed to stdout
```

## Code layout

```
include/ztensor/zt/   public headers (Tensor.h, Blob.h, TensorFactories.h, ...)
src/core/             Tensor.cpp, Blob.cpp, MemoryManager.{h,cpp} (internal header)
src/factory/          TensorFactories.cpp (empty/zeros/ones/full/eye/arange/from_blob/*_like)
src/utility/          Log.cpp (spdlog facade)
src/kernel/           (phase 3: op quartet Op{.h,.cpp,CPU.cpp,[CUDA.cu,Impl.h]})
cmake/ZtWarnings.cmake  -Wall -Wextra -Werror for CXX + NVCC; sanitizer + coverage flag sets
cmake/ZtCoverage.cmake  `coverage` target: llvm-profdata merge + llvm-cov HTML/JSON/report
tests/sanity_test.cpp   GoogleTest cases (gtest linked via find_package, system install)
examples/basic.cpp      phase demo
docs/DESIGN.md          the spec — read it
```

`src/core/MemoryManager.h` is an **internal** header (under `src/`), included
as `#include "core/MemoryManager.h"`. Public headers live under
`include/ztensor/zt/` and are included as `#include "ztensor/zt/..."`.

## Coding conventions

- **C++17**, `CMAKE_CXX_EXTENSIONS OFF`, `-Wall -Wextra -Werror` (warnings are
  errors; do not weaken this — fix the root cause). NVCC additionally treats
  `cross-execution-space-call` as an error and enables
  `--expt-relaxed-constexpr --expt-extended-lambda`.
- **clang-format** is Google style, 4-space indent, 80-col limit
  (`.clang-format`). Run `clang-format -i` on changed files before committing.
- **clang-tidy** config in `.clang-tidy` (bugprone/performance/modernize/
  readability). Not yet wired into the build as a hard gate.
- **Includes** are grouped via `.clang-format IncludeCategories`:
  C system → C++ stdlib → spdlog/fmt → `ztensor/zt/...` public → `"..."`
  private. `clang-format -i` will sort them.
- **Logging**: use the macros from `zt/utility/Log.h` — never call spdlog
  directly from library code:
  - `ZT_LOG_INFO / ZT_LOG_WARNING` for diagnostics;
  - `ZT_LOG_ERROR(...)` **throws `std::runtime_error`** — use it for
    unrecoverable contract violations;
  - `ZT_CHECK(cond, ...)` and `ZT_CHECK_EQ/NE/LT/LE/GT/GE(a,b)` for
    preconditions (shape/device/dtype validation in op entry points).
- **Conventional Commits** are mandatory (`feat:`, `fix:`, `refactor:`,
  `docs:`, `test:`, `chore:`), optionally with a scope
  (`feat(core): ...`). git-cliff parses these for `CHANGELOG.md`.
- Generate the changelog before a release with
  `git-cliff -o CHANGELOG.md`.

## Architecture invariants (do not break these)

1. **Tensor never owns memory.** Only `Blob` does, via `shared_ptr<Blob>`. All
   views (view/reshape/transpose/slice/permute/...) construct a new `Tensor`
   that **reuses the same Blob** and only rewrites `{shape, strides, data_ptr}`.
2. **`Blob` does not store its byte size** (negative strides can reach before
   the base). Callers track extents.
3. **`Blob` ownership modes**, distinguished by `deleter_`:
   - `deleter_ == nullptr`  → internally allocated; freed via
     `MemoryManager::Free` on destruction.
   - `deleter_` is a no-op lambda → external memory (e.g. `from_blob` with no
     deleter); **not freed** by the Blob.
   - `deleter_` is a real function → external memory with custom cleanup
     (DLPack, moved `std::vector`, ...); invoked on destruction.
4. **Assignment ref-qualifiers** (Open3D parity): `operator=(...) &` is a
   **shallow** view copy (`a = b` shares the Blob); `operator=(...) &&` is a
   **deep** copy (`a[i] = b` writes data back). Don't add a non-qualified
   `operator=`.
5. **`BUILD_CUDA_MODULE` must be consistent in three places**: `target_sources`
   (only compile `.cu` when on), `target_compile_definitions` (propagate the
   macro), and `#ifdef BUILD_CUDA_MODULE` in headers. Touch all three together.
6. **strides are in elements, not bytes** (differs from PyTorch; matches
   Open3D).

## Known pitfalls (learned the hard way)

- **`Scalar` overloads**: do not provide both `Scalar(int)` and
  `Scalar(std::int32_t)` — they collide on targets where `int` is 32-bit. Use
  `Scalar(int)` alone; it covers 32-bit portably.
- **`constexpr` default ctor + anonymous union**: clang (correctly) rejects
  `constexpr Scalar() = default;` when the class has an anonymous union and no
  union member has a default member-initializer — the active member is then
  indeterminate, which is not constexpr-satisfying until C++23 (GCC is lax and
  accepts it). Give the default-active union member an initializer, e.g.
  `std::int64_t as_int_ = 0;`, so the defaulted ctor is constexpr in C++17.
  General rule: **validate with clang**; code that compiles under GCC alone may
  hide a real defect.
- **`ArrayRef(initializer_list)`**: GCC's `-Winit-list-lifetime` warns on it.
  The warning is a false positive for the function-argument use case (the
  backing temporary lives to the end of the full expression). It is silenced
  with a file-level `#pragma GCC diagnostic` in `include/ztensor/zt/ArrayRef.h`
  — do not remove that pragma, and do not let the constructor take dangerous
  lifetime escapes (e.g. storing an `initializer_list`-backed `ArrayRef` in a
  member).
- **Brace-init `{n,n}` for Tensor shape** is ambiguous between `ShapeVector`
  (= `SmallVector`) and `IntArrayRef`. Inside `.cpp` files, construct an
  explicit `Tensor::ShapeVector shape{...}` and pass that; do not write
  `Tensor({2,3}, ...)`.
- **`arange` overload resolution**: define the 4-arg
  `arange(start,end,step,options)` **before** the 2-arg `arange(end,options)`
  in `TensorFactories.cpp`, and have the 2-arg form forward to it. With
  `Scalar step = 1` defaulted in the header, name lookup inside the 2-arg body
  can otherwise resolve to the wrong overload.
- **fmt format strings**: literal braces in the format string must be escaped
  (`{{` / `}}`), e.g. `ZT_LOG_INFO("view({{6}})")` — a bare `{6}` is parsed as
  positional arg #6 and throws `fmt::format_error: argument not found` at
  runtime.
- **`-fdiagnostics-all-candidates`** is your friend when GCC reports a
  conversion failure without listing candidates.
- **Optional build flags are orthogonal**: `ZT_ENABLE_SANITIZER` (ASan+UBSan,
  GCC/Clang) and `ZT_ENABLE_COVERAGE` (clang source-based) are independent
  INTERFACE flag sets on `zt::warnings`. They can be combined, but coverage
  forces `-O0` and sanitizers change memory layout — neither should be left on
  for a release build. Both are clang-first: a clang-only failure under either
  is a real bug.
- **Coverage under non-clang is a no-op**: `ZT_ENABLE_COVERAGE=ON` with GCC
  warns and is ignored (no flags, no `coverage` target), so the option never
  breaks a GCC build. Do not turn the `zt_add_coverage_target` helper into a
  hard error on non-clang — that would diverge from the sanitizer option's UX.

## Testing

`tests/sanity_test.cpp` is a GoogleTest binary (gtest is pulled in via
`find_package(GTest CONFIG REQUIRED)` against the system install — there is
**no** FetchContent/vendored copy). A custom `main` calls `zt::Logger::Init()`
before `RUN_ALL_TESTS()`. Add `TEST(Suite, Case)` blocks there for new
behavior; `gtest_discover_tests` registers each as its own ctest entry. Run
via `ctest --test-dir build`. Every phase's acceptance test from DESIGN.md
§8/§11 should be reflected here.

## When extending the library

Follow DESIGN.md §4.6.3 (the "op quartet") for new operators in phase 3+:
```
src/kernel/Op.h       # public entry + OpCPU (+ OpCUDA under #ifdef)
src/kernel/Op.cpp     # device dispatch (if IsCPU/IsCUDA)
src/kernel/OpCPU.cpp  # OpenMP implementation
src/kernel/OpCUDA.cu  # CUDA implementation (BUILD_CUDA_MODULE only), shared OpImpl.h
```
Validate device consistency + shape broadcastability with `ZT_CHECK_*` at the
`Op.cpp` entry, then dispatch. CPU path uses `ParallelFor` (phase 3); CUDA
uses the grid-stride `ElementWiseKernel_` with `ZT_HOST_DEVICE` lambdas.

Before finishing work on a phase:
1. Build with **clang first** (`-DCMAKE_CXX_COMPILER=clang++`), `-Werror` clean
   (CPU only) **and** with `-DBUILD_CUDA_MODULE=ON` (when the phase touches
   CUDA); then spot-check GCC. A clang-only failure must be fixed, not worked
   around.
2. `clang-format -i` on all changed sources; `clang-format --dry-run -Werror`
   must pass.
3. Extend `tests/sanity_test.cpp` to cover the new behavior; `ctest` green.
4. Commit with a Conventional Commit message scoped to the area
   (`feat(kernel): ...`).
5. If the phase is a release milestone, regenerate `CHANGELOG.md` with
   git-cliff.
