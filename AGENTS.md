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

## Current status (phase 6: operator extensions in progress)

| Phase | Status | Delivers |
|---|---|---|
| 1. Bootstrap | ✅ done | CMake, tooling (clang-format/clang-tidy/git-cliff), core scalar/device/options types, spdlog logger |
| 2. Tensor semantics | ✅ done | `Tensor`/`Blob`/`MemoryManager` (CPU), factories, shape-only views, `copy_`/`to`, ref-qualifier assignment |
| 3. CPU operators | ✅ done | `ParallelFor`, `Dispatch.h`, `Indexer`, elementwise/reduction op quartet (`Op{.h,.cpp,CPU.cpp}`) |
| 4. CUDA backend | ✅ done | `MemoryManagerCUDA`, public `zt/cuda/{Exception,Guard,Stream}.h` (check macros, `CUDAScopedDevice`, stream helpers), `ParallelForCUDA` (grid-stride `ElementWiseKernel_`), per-op `OpCUDA.cu`, `Tensor::cuda()`/`to(Device)`, CPU↔CUDA `copy_`/cast |
| 5. Polish | 🔶 almost done | indexing (`TensorKey`/`index`/`index_put_`/`operator[]`, CPU+CUDA, bool masks via `NonZero`); Half/BFloat16 (§8.5.B, ✅ done); matmul/mm/bmm/addmm (§8.5.A, ✅ done — Eigen CPU + cuBLAS CUDA); rand (§8.5.C, ✅ done — Philox); DLPack (§8.5.D, ✅ done); MemoryManagerCached (§8.5.E, ✅ done — four-tier cache allocator + multi-stream infra); **still open**: Python bindings (§8.5.F, pybind11) |
| 6. Operator extensions | 🔶 in progress | §8.6.A unary/binary math (✅ done, `35d6530`); §8.6.B reduction/accumulation (✅ done, `20d0a92`); §8.6.C construction/concat (✅ done, `d18ad82`); §8.6.D index enhancements (✅ done — `Ellipsis`/`NewAxis`/`index_add_`/`scatter_`/`scatter_add_`/`gather`/`index_fill_`/`index_copy_`/`masked_fill_`/`masked_select`/`nonzero`/`argwhere`; new `kernel/Scatter` quartet; fixed `NonZeroCUDA` ndim≥2 shape bug); **still open**: §8.6.E BFloat16 matmul (`check_matmul_dtype` still rejects BF16), §8.6.F Python bindings (pybind11, no `python/` dir yet). See DESIGN.md §8.6 for the per-sub-item plan. Separately, §8.7 Eigen interop opt-in module (`zt::ztensor_eigen`, vector + matrix conversion) shipped alongside phase 6 (✅ done). |

Check the phase-4/phase-5 acceptance criteria in DESIGN.md §8/§11 before
treating anything as done.

## Build

> ⚠️ **Default compiler is clang.** Pass `-DCMAKE_C_COMPILER=clang
> -DCMAKE_CXX_COMPILER=clang++` on every configure. GCC still builds, but the
> project is validated against clang first; treat a clang-only failure as a
> real bug even if GCC accepts the code.

> ⚠️ **CUDA host compiler must be g++-15** (not clang++ or the system g++-16):
> CUDA 13.x's nvcc rejects GCC ≥ 16's libstdc++ ("unsupported GNU version!
> gcc versions later than 15 are not supported") and current clang as a host.
> The host compiler only compiles kernel `.cu` host-side code; the `.cpp/.h` code is
> still clang-first via `CMAKE_CXX_COMPILER=clang++`.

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

CUDA is opt-in and off by default. nvcc must be on `PATH` (add
`/usr/local/cuda/bin`) and the host compiler pinned to g++-15:
```bash
env -i PATH=/usr/bin:/bin:/usr/local/cuda/bin HOME=$HOME /usr/bin/cmake -B build \
    -DBUILD_CUDA_MODULE=ON -DCMAKE_CUDA_ARCHITECTURES=native \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15
env -i PATH=/usr/bin:/bin:/usr/local/cuda/bin HOME=$HOME /usr/bin/cmake --build build -j
env -i PATH=/usr/bin:/bin:/usr/local/cuda/bin HOME=$HOME /usr/bin/ctest --test-dir build
```

Toolchain on this machine (verified): CMake 4.3, clang 22.1.8 (default),
GCC 16.1 (g++-15 also installed for the CUDA host), CUDA 13.3 (RTX 5060 Ti,
`sm_120`), clang-format / clang-tidy, git-cliff 2.13.1, spdlog 1.15.3
(system-installed).

### AMD GPU (HIP/ROCm) build

The HIP backend is **mutually exclusive with CUDA** (`BUILD_CUDA_MODULE AND
BUILD_HIP_MODULE` is a `FATAL_ERROR`) and reuses the CUDA source tree exactly:
the 14 `.cu` kernels are compiled as HIP (`set_source_files_properties(...
LANGUAGE HIP)`), and `include/ztensor/zt/cuda/Vendor.h` is a vendor-selection
shim that, under `BUILD_HIP_MODULE`, `#define`s every `cuda*`/`cublas*` symbol
to its `hip*`/`hipblas*` equivalent and includes `<hip/hip_runtime.h>` +
`<hipblas/hipblas.h>`. To keep every existing `#ifdef BUILD_CUDA_MODULE`
dispatch shim and public header compiling unchanged, the HIP build **also
defines `BUILD_CUDA_MODULE`** (in `src/CMakeLists.txt`) — so `BUILD_CUDA_MODULE`
means "the GPU/CUDA-source backend is on", and `BUILD_HIP_MODULE` additionally
means "compile those sources as HIP". Modeled on ggml's `ggml-hip` (no hipify).

HIP is **built inside the `localhost/ztensor-rocm:7.14` podman image**, not on
the bare host — ROCm's hip-clang, hipBLAS/rocBLAS, and CMake config packages
are all there and the host has none of them. The host does have the AMD GPU
(Radeon 760M, gfx1103) reachable via `/dev/kfd` + `/dev/dri/renderD12[89]`,
which is used only for *running* the tests:

```bash
podman run --rm \
    --device /dev/kfd --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
    --security-opt label=disable --group-add keep-groups \
    --env HSA_OVERRIDE_GFX_VERSION=11.0.3 \
    -v "$PWD:/work:Z" -w /work localhost/ztensor-rocm:7.14 \
    bash -c 'cmake -B build-rocm -DBUILD_HIP_MODULE=ON \
                  -DCMAKE_HIP_ARCHITECTURES=native -DBUILD_TESTS=ON && \
              cmake --build build-rocm -j$(nproc) && \
              ctest --test-dir build-rocm --output-on-failure'
```

`HSA_OVERRIDE_GFX_VERSION=11.0.3` is required for the gfx1103 iGPU (RDNA3 is
not on ROCm's official target list; `11.0.3` is the closest gfx1100-class
variant and the kernels are built `native` = gfx1103 anyway). Use
`-DGPU_TARGETS=gfxNNNN;...` (or `-DAMDGPU_TARGETS=...`) instead of `native` to
target a specific set; both forward to `CMAKE_HIP_ARCHITECTURES`. Pass
The build keeps the project default `ZT_WARNINGS_AS_ERRORS=ON`: the HIP build
is `-Wall -Wextra -Werror` clean under the base image's g++-11 host. The CXX
flag set in `ZtWarnings.cmake` (`-Wall -Wextra -Werror`, applied via
`$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>`) is **not** gated on
`BUILD_CUDA_MODULE`, so it lands on the CPU `.cpp` sources too, and g++'s
`-Wall` includes `-Wint-in-bool-context`, which flags the bool `acc * v`
product path in `ScanCPU.cpp` / `ReductionCPU.cpp`. That path is diverted with
`if constexpr (is_same_v<T,bool>) return acc && v;`, and — crucially — the
non-bool multiply lives in the `else` branch: g++-11 otherwise still analyzes
the discarded statement (it follows the `if`, so it is not a discarded branch)
and emits the warning anyway, so a bare `if constexpr` + fallback does *not*
silence it. If a future toolchain surfaces some new warning, fall back to
`-DZT_WARNINGS_AS_ERRORS=OFF`. The HIP-language `.cu` TUs get no `ZtWarnings`
flags (the CXX flags are language-gated to CXX and the NVCC block is
CUDA-only), so hip-clang itself emits only benign notes. Verified with
`ZT_WARNINGS_AS_ERRORS=ON`: the full build is warning-free and 666/666 ctests
pass on gfx1103 (hipBLAS GEMM fp16/bf16/float/double, reductions, elementwise,
memory pool, events, streams, H2D/D2H).

### Moore Threads GPU (MUSA) build

The MUSA backend is **mutually exclusive with CUDA and HIP** (the three
`BUILD_*_MODULE` flags go through a count-based mutex in the top-level
`CMakeLists.txt`: exactly one may be ON) and reuses the CUDA source tree in the
same way as HIP — `include/ztensor/zt/cuda/Vendor.h` is the vendor-selection
shim that, under `BUILD_MUSA_MODULE`, `#define`s every `cuda*`/`cublas*` symbol
to its `musa*`/`mublas*` equivalent and includes `<musa_runtime.h>` +
`<mublas.h>`. As with HIP, the MUSA build **also defines `BUILD_CUDA_MODULE`**
(in `src/CMakeLists.txt`) so every existing `#ifdef BUILD_CUDA_MODULE` dispatch
shim and public header compiles unchanged; `BUILD_MUSA_MODULE` additionally
selects the musa vendor path. Modeled on ggml's `ggml-musa` (no hipify).

The toolchain difference from HIP is the language. CMake has **no native MUSA
language**, so — unlike HIP's `set_source_files_properties(... LANGUAGE HIP)` —
the 14 `.cu` kernels are compiled as **CXX** by Moore Threads' clang
(`mcc`/`clang++`, which *is* `CMAKE_CXX_COMPILER`) with `-x musa` (selects the
MUSA front end) + `-mtgpu` (enables device codegen) + one
`--cuda-gpu-arch=mp_<N>` per `ZT_MUSA_ARCHITECTURES` entry (default `21`, MTT
S80). The flags are **per-source** on the kernel `.cu` set only, so the runtime
`.cpp` host files in the same target compile as plain CXX (no `-x musa`). The
configure validates `CMAKE_CXX_COMPILER`'s realpath equals
`${MUSA_PATH}/bin/clang++`'s realpath (`FATAL_ERROR` otherwise) — only that
driver accepts `-x musa`. `-x musa` defines `__MUSACC__` (not `__CUDACC__`) in
device TUs, so every kernel-syntax guard reads
`__CUDACC__ || __HIPCC__ || __MUSACC__` (`Macros.h`'s `ZT_HOST_DEVICE`,
`ParallelFor.h`, `ReductionCUDA.cu`'s `is_nan` specializations, the `__half`/
`__nv_bfloat16` interop guards in `Half.h`/`BFloat16.h`). MUSA's `__half` is
identical to CUDA's; its `__mt_bfloat16` is aliased to `__nv_bfloat16`.

**MUSA 4.3's async memory-pool family is only partially implemented**
(verified against `musa_runtime_api.h` + `nm -D libmusart.so`):
`musaMallocFromPoolAsync` is declared *and* exported; `musaMallocAsync` /
`musaFreeAsync` are declared but **not exported** (would link-fail); and the
four pool-management symbols — `musaDeviceGetDefaultMemPool`,
`musaMemPool{Get,Set}Attribute`, `musaMemPoolTrimTo` — exist only as
commented-out `// extern` stubs with no real declaration. The pool flow is
therefore unusable as a whole: there's no way to obtain or configure a
`musaMemPool_t`, and even the stream-only `musaMallocAsync`/`musaFreeAsync`
don't link. But the bucketed pool in `SizeBucketedPool.hpp` threads
`cudaMallocAsync`/`cudaFreeAsync` through *ungated* code, so the async tiers
can't simply be compiled out. The fix that leaves ztensor's four-tier allocator
source untouched: `CUDART_VERSION` is synthesized to `11020` so the existing
`#if CUDART_VERSION >= 11020` tiers compile unchanged, and `Vendor.h` backs the
six `cuda*` async/pool symbols with `static inline` async→sync shims that route
onto the real, exported sync `musaMalloc`/`musaFree` (dropping the stream — a
sync free is immediately complete, so correct, just not concurrent); the pool
query/management calls are benign no-ops (`cudaDeviceGetDefaultMemPool` hands
back a non-null sentinel so the callers' "pool supported?" check reads yes;
attribute getters zero their out-param). Net effect: ztensor's allocator source
is untouched; under MUSA the "async" path simply runs synchronously.

MUSA is **built inside the `localhost/ztensor-musa:rc4.3.0` podman image**
(Ubuntu 22.04, MUSA 4.3.0 under `/usr/local/musa`) — there is no Moore Threads
device on this host, so this is a **pure compile check** (the user's
requirement: "只需要能编译通过即可"). `scripts/ci/build_musa.sh` is the wrapper
(mounts the repo, forwards `ZT_MUSA_ARCHITECTURES`/`ZT_RUN_TESTS`), and
`scripts/ci/build_inner_musa.sh` is the in-container builder:

```bash
scripts/ci/build_musa.sh
# Override arches:      ZT_MUSA_ARCHITECTURES=21;22;31 scripts/ci/build_musa.sh
# CPU-only ctest too:   ZT_RUN_TESTS=1 scripts/ci/build_musa.sh
```

The build keeps the project default `ZT_WARNINGS_AS_ERRORS=ON`: the MUSA build
is `-Wall -Wextra -Werror` clean. The one MUSA-specific `-Werror` trap is
`ParallelFor.h`'s `#pragma unroll` on the templated grid-stride inner loop:
MUSA's clang-14 sometimes cannot transform it and emits
`-Wpass-failed=transform-warning`, and its `-Wno-pass-failed` form is rejected
as an unknown option, so the pragma is source-guarded with
`#if !defined(__MUSACC__)` (a missed unroll is not a correctness issue). The
kernel `.cu` TUs get no `ZtWarnings` flags (CXX-only), and `-ffast-math` is
deliberately *not* added (ggml does) — it implies `-ffinite-math-only`, which
makes `isnan()` a constant false and breaks `ReductionCUDA`'s `is_nan` checks
(the same reason the HIP backend uses `-funsafe-math-optimizations` instead).
Verified with `ZT_WARNINGS_AS_ERRORS=ON`: library + tests + examples build
cleanly for `mp_21` with no warnings (muBLAS GEMM, all 14 kernels, the shimmed
async allocator, events, streams). Running the GPU-op tests needs a real Moore
Threads device and is out of scope here.

### Python wheel builds (local CI, podman)

`scripts/ci/build_wheels.sh [cpu|cuda|both]` builds distributable manylinux
wheels inside `localhost/manylinux-cu118:8.10` (AlmaLinux 8, gcc 8.5, CUDA
11.8, Python 3.12): deps are pre-baked in the image (spdlog + eigen devel,
scikit-build-core + pybind11 + numpy + pytest; patchelf ≥0.14 — AlmaLinux 8's
EPEL only ships 0.12, so `build_inner.sh` pip-installs a modern one and the
base image should too), a recent spdlog is vendored via FetchContent (the
image's spdlog 1.5 / fmt 6.2 is too old for `Log.h`'s `fmt::format_string`),
each wheel is `auditwheel repair --plat manylinux_2_28_x86_64`'d (which emits
the wheel's full glibc compatibility range — typically `manylinux_2_27…2_28`),
then smoke-tested in a throwaway `--system-site-packages` venv (`import
ztensor`, `pytest python/tests` — that flag inherits the image's pytest+numpy
so no network install is needed). The CUDA build has no GPU available, so
CUDA-op tests run on the GPU box separately; import + CPU ops (120 tests) are
exercised in-container.

Two portability fixes exist solely for the gcc 8.5 baseline (the dev build is
clang-first and unaffected):

- `Tensor`'s defaulted **copy ctor has no `noexcept`** — gcc ≤ 8 *deletes* a
  defaulted special member whose explicit exception-spec is stronger than the
  implicit one (the implicit copy is potentially-throwing, since `SmallVector`
  copy heap-allocates). Dropping it is also safer (a throwing copy propagates
  instead of `std::terminate`-ing through a violated `noexcept`).
- The **unary-`+`-on-a-function idiom is avoided** in `UnaryEWCPU.cpp`
  (`fn<T>` rather than `+fn<T>`) — gcc 8 rejects unary `+` on a function; the
  function-pointer return type already performs the decay.

And two for the CUDA 11.8 baseline (the dev build is on CUDA 13.3; both fixes
expand to the original code there, so it is unaffected):

- `MatMulCUDA.cu` calls cuBLAS through **`ZT_CUBLAS_GEMM_EX` /
  `ZT_CUBLAS_GEMM_STRIDED_BATCHED_EX`** macros that select the 64-bit-index
  `*_64` API on CUDA ≥ 12 and the classic int API on older toolkits (the `_64`
  variants shipped in CUDA 12.0). On ≥ 12 the macros are the `_64` symbols; on
  11.8 they are the classic ones and the `int64_t` dims narrow to `int`.
- `ReductionCUDA.cu`'s `__half` / `__nv_bfloat16` NaN checks widen to float
  and use **`isnan(__half2float(v))` / `isnan(__bfloat162float(v))`** rather
  than `__hisnan` — `__hisnan` is `__device__`-only on CUDA < 12, so the
  `__host__ __device__` `is_nan` helper can't call it. A half/bf16 is NaN iff
  its float widening is, so this is equivalent and portable.

`VERSION` may carry a PEP 440 local tag (`0.1.0+cu118` for the CUDA wheel);
`CMakeLists.txt` strips the `+local` suffix before `project(VERSION …)` while
the wheel's regex metadata provider reads the full string.

#### ROCm (HIP) wheel

`scripts/ci/build_wheels_rocm.sh` → `build_inner_rocm.sh` builds a separate
ROCm wheel inside `localhost/ztensor-rocm:7.14` (Ubuntu 22.04, glibc 2.35, ROCm
7.14, Python 3.12 — **not** the AlmaLinux/CUDA image). Same scikit-build-core
flow, adapted for ROCm:

- Version `0.1.0+rocm714` (PEP 440 local tag, trap-restored `VERSION`).
- `BUILD_HIP_MODULE=ON`, default `GPU_TARGETS=gfx90a;gfx942;gfx1030;gfx1100`
  (MI200/MI300 + RDNA2/3 dGPUs; override via env). Kernels compile for any
  listed gfx target with **no GPU present** — a device is only needed to *run*.
- `auditwheel repair --plat manylinux_2_35_x86_64` (glibc 2.35 base ⇒ 2_35).

**The ROCm wheel bundles no ROCm libraries** — only `ztensor.<so>` plus
`libgomp` (vendored spdlog/fmt are static). `build_inner_rocm.sh` enumerates
the ROCm sonames the module links (`ldd | grep /opt/rocm/lib`) and passes each
to `auditwheel --exclude`, leaving them external. A matching **system ROCm 7.x
install is required at runtime** (PyTorch/JAX ROCm wheels do the same). Two
reasons bundling is wrong here:

- `auditwheel`'s soname-rewrite runs `patchelf --set-soname` on every bundled
  lib, and patchelf ≤ 0.18 (every pip-installable version) corrupts the large
  ROCm ELFs (librocblas et al.): "the PHDR segment is not covered by a LOAD
  segment", and the libs then fail to load at import. (`--set-rpath` alone is
  safe; only `--set-soname` corrupts. The fix is in patchelf ≥ 0.18, not on
  PyPI.) `--set-rpath`-only would be safe but pointless given the next point.
- Bundling pulls in the transitive JIT chain behind `libamdhip64` — 143 MB
  `libLLVM` + 102 MB `libclang-cpp` + `libamd_comgr` — that ztensor never uses
  (kernels are pre-compiled per gfx target, never JIT'd at runtime). A bundled
  wheel would be ~800 MB instead of 1.5 MB.

The in-container smoke test is CPU-only (`import ztensor` + `test_basic.py`,
120 tests, `LD_LIBRARY_PATH=/opt/rocm/lib`). HIP-op tests run out-of-band on the
GPU box via `python/tests/test_hip_gpu.py` (elementwise via ParallelFor,
hipBLAS GEMM in fp32/fp64, atomicAdd reduction, H2D/D2H) against a wheel whose
gfx targets include the card.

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

### Pre-commit formatting hook (clang-format)

`.githooks/pre-commit` formats every **staged** C++/CUDA source
(`.h/.hpp/.hh/.cc/.cpp/.cxx/.cu/.cuh`) with `clang-format -i` and re-stages
it, so a commit never introduces unformatted code. Enable per clone:

```bash
git config core.hooksPath .githooks
```

- Binary resolution: `$CLANG_FORMAT` override → `/usr/bin/clang-format` (this
  sandbox shadows bare `clang-format` with a broken AppImage shim) →
  whatever is on `$PATH`.
- Skip one commit: `SKIP_CLANG_FORMAT=1 git commit`, or
  `git commit --no-verify`.
- Files that were never clang-format-clean get **fully** reformatted the
  first time a commit touches them (e.g. `python/ztensor_python.cpp` as of
  `2c3912e`) — expect one larger diff, then the file stays clean. The
  `clang-format --dry-run -Werror` gate in "When extending the library" still
  applies.

## Code layout

```
include/ztensor/zt/   public headers (Tensor.h, TensorKey.h, Blob.h, TensorFactories.h, Macros.h, ...)
include/ztensor/zt/cuda/  public CUDA host helpers, all `#ifdef BUILD_CUDA_MODULE`-gated: Exception.h (`ZT_CUDA_CHECK`/`ZT_CUDA_GET_LAST_ERROR`), Guard.h (`CUDAScopedDevice` + cuda device helpers), Stream.h (per-thread current stream, `CUDAStreamGuard`, `GetStream`/`GetDefaultStream`; modeled on c10/cuda)
include/ztensor/zt/eigen/  OPTIONAL Eigen interop, header-only, opt-in via the separate `zt::ztensor_eigen` CMake target (keeps Eigen PRIVATE in the core `ztensor` target): `EigenConvert.h` — `Vec2f/Vec3f/Vec2d/Vec3d` + `Matrix2/3/4{f,d}`/`MatrixX{f,d}` aliases; `from_vector`/`to_vector` over `std::vector<E>` (column-vector element → 2-D `{N,Rows}`, matrix element → 3-D `{N,Rows,Cols}`, rank adapts to the element); `from_matrix`/`to_matrix` for a single matrix (zero-copy strided view of any direct-access expr — plain `Matrix`/`Map`/`Block`/`Transpose`); strides derived from `sizeof(E)` so over-aligned Eigen types stay correct, ColMajor expressed via strides (data never transposed)
src/core/             Tensor.cpp, Blob.cpp, MemoryManager.{h,cpp} (internal header)
src/core/cuda/         CUDAUtils.cpp — out-of-line impls for zt/cuda/{Exception,Guard}.h (`__ThrowCudaError`, cuda device helpers, `CUDAScopedDevice`)
src/core/cuda/         CUDAStreamContext.cpp — out-of-line impls for zt/cuda/Stream.h (thread-local current stream + `CUDAStreamGuard` + `WaitForStream`; phase 5 §8.5.E E-1)
src/core/cuda/         CUDAEventPool.{h,.cpp} — pooled cudaEventDisableTiming events + bridgeStreams (phase 5 §8.5.E E-2, BUILD_CUDA_MODULE-gated)
src/core/cuda/         CudaMemoryPool.{h,.cpp} — four-tier cache dispatcher (slab/bucketed/async/direct) — public entry for CUDA alloc (phase 5 §8.5.E E-3c)
src/core/tensor/cuda/internal/  SizeBucketedPool.hpp, GPUSlabAllocator.hpp, DeferredFreeQueue.hpp (phase 5 §8.5.E E-3, header-only, BUILD_CUDA_MODULE-gated)
src/core/cuda/         MemoryManagerCUDA.cpp — thin shim → CudaMemoryPool (alloc/free); cudaMemcpyAsync path unchanged (phase 4, §8.5.E)
src/core/cuda/         TensorCUDA.cpp — CUDA-side Tensor methods (cuda(), copy_, etc.)
src/core/ParallelFor.h     ParallelFor template + ElementWiseKernel_/ParallelForCUDA_ (CUDA path under __CUDACC__)
src/core/AdvancedIndexing.{h,cpp}  AdvancedIndexPreprocessor + AdvancedIndexer (phase 5 indexing)
src/factory/          TensorFactories.cpp (empty/zeros/ones/full/eye/arange/from_blob/*_like)
src/utility/          Log.cpp (spdlog facade)
src/kernel/           op headers + device dispatchers (.h + .cpp)
src/kernel/cpu/        CPU implementations (*CPU.cpp): Fill, BinaryEW, UnaryEW, Copy, Reduction, Index, NonZero, Scatter, MatMul, Rand
src/kernel/cuda/       CUDA implementations (*CUDA.cu): Fill, BinaryEW, UnaryEW, Copy, Reduction, Index, NonZero, Scatter, MatMul, Rand
                       (MatMul §8.5.A — Eigen CPU / cuBLAS CUDA, NOT ParallelFor)
cmake/ZtWarnings.cmake  -Wall -Wextra -Werror for CXX + NVCC; sanitizer + coverage flag sets
cmake/ZtCoverage.cmake  `coverage` target: llvm-profdata merge + llvm-cov HTML/JSON/report
tests/                  GoogleTest suite (gtest linked via find_package, system install)
tests/test_main.cpp       shared entry point (Logger::Init + RUN_ALL_TESTS)
tests/test_core_types.cpp ScalarType, Device, SmallVector, ArrayRef, Scalar, TensorKey, TensorOptions
tests/test_tensor_creation.cpp  factories: empty/zeros/ones/full/eye/arange/from_blob/*_like
tests/test_tensor_views.cpp     view/reshape/transpose/squeeze/unsqueeze/permute/flatten/slice/expand
tests/test_tensor_copy.cpp      clone/copy_/to()
tests/test_tensor_assignment.cpp lvalue shallow, move, rvalue deep
tests/test_element_wise.cpp     BinaryEW (+-*/), UnaryEW (neg), comparisons, broadcasting, inplace
tests/test_reduction.cpp        sum/mean/max/min (full + per-axis, keepdim)
tests/test_index.cpp            basic (int/slice), advanced (tensor/bool), index_put_, operator[]
tests/test_half.cpp             Half (float16): conversion, arithmetic, tensor ops, reductions
tests/test_bfloat16.cpp         BFloat16: conversion, arithmetic, tensor ops, reductions
tests/test_matmul.cpp           matmul/mm/bmm/addmm (2D, batched, batch-broadcast, 1D operands)
tests/test_cuda.cpp             CUDA backend (only compiled under BUILD_CUDA_MODULE)
tests/test_cuda_memory_pool.cpp CUDA cache allocator (§8.5.E): hit-rate, slab/bucket routing, multi-stream reuse, release_stream lifecycle, env disable (only compiled under BUILD_CUDA_MODULE)
tests/test_cuda_stream.cpp CUDA per-thread stream + event pool (§8.5.E E-1/E-2): default-stream nullptr, CUDAStreamGuard RAII, CudaEventPool reuse/bridge/shutdown (only compiled under BUILD_CUDA_MODULE)
examples/basic.cpp      phase demo
docs/DESIGN.md          the spec — read it
```

`src/core/MemoryManager.h` is an **internal** header (under `src/`), included
as `#include "core/MemoryManager.h"`. Public headers live under
`include/ztensor/zt/` and are included as `#include "ztensor/zt/..."`. Public
CUDA host helpers (`zt/cuda/Exception.h`, `zt/cuda/Guard.h`,
`zt/cuda/Stream.h`) are `#ifdef BUILD_CUDA_MODULE`-gated, so the CPU build
never sees `cudaStream_t`/`cudaError_t`. `__CUDACC__` is reserved for actual
kernel syntax (`.cu` TUs only), and the `ZT_HOST_DEVICE` annotation lives in
the public `zt/zt/Macros.h`.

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
   **HIP wrinkle**: `BUILD_HIP_MODULE=ON` *also* defines `BUILD_CUDA_MODULE`
   (the HIP build reuses the entire CUDA-source backend), so those three places
   stay unchanged; the HIP-specific selectors are a **fourth axis** —
   `set_source_files_properties(... LANGUAGE HIP)` in `src/CMakeLists.txt`, the
   `BUILD_HIP_MODULE` macro (selects the hip branch of `Vendor.h`), and the
   `__CUDACC__ || __HIPCC__` kernel-syntax guards (`Macros.h`, `ParallelFor.h`,
   `Half.h`/`BFloat16.h`). When adding a GPU feature, keep the three
   `BUILD_CUDA_MODULE` places consistent *and* decide whether the new guard
   needs `|| __HIPCC__`.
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
- **nvcc host flags must be dashed** (`-Xcompiler=-Wall`, not
  `-Xcompiler=Wall`): CUDA 13.x's nvcc mis-parses a bare non-dashed token
  passed through `-Xcompiler=...` when combined with `-c`/`-o`, surfacing as
  the host-compiler error `cannot specify '-o' with '-c' and multiple files`.
  `cmake/ZtWarnings.cmake` spells every host flag in its dashed GCC form for
  this reason — do not "simplify" `-Xcompiler=-Wall,-Wextra,-Werror` back to
  the un-dashed form.
- **CUDA host compiler is pinned to g++-15**: CUDA 13.x rejects GCC ≥ 16
  ("unsupported GNU version! gcc versions later than 15 are not supported")
  and current clang as a host. Always pass
  `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15` when enabling CUDA; the `.cpp/.h`
  code is still clang-first via `CMAKE_CXX_COMPILER=clang++`. nvcc itself must
  be on `PATH` (add `/usr/local/cuda/bin` to the `env -i` PATH).
- **CUDA runtime helpers are `BUILD_CUDA_MODULE`-gated, kernel code is `__CUDACC__`-gated**:
  Runtime helpers (`CUDAScopedDevice`, `cuda::GetStream`, `ZT_CUDA_CHECK`,
  `CudaMemoryPool`, etc.) are declared under `#ifdef BUILD_CUDA_MODULE` so both
  `.cpp` and `.cu` TUs in a CUDA build can use them. `.cpp` TUs include
  `<cuda_runtime.h>` via the host compiler with `-I/usr/local/cuda/include`.
  `__CUDACC__` is reserved exclusively for code containing kernel syntax
  (`__global__`, `__device__`, `<<<>>>`) that only nvcc can compile
  (`ParallelFor.h`'s `ElementWiseKernel_`, `Indexer.h`'s `ZT_HOST_DEVICE`).
- **No shared CPU/CUDA element-functor headers (ODR hazard)**: the per-element
  copy-with-cast body is duplicated in `CopyCPU.cpp` (host lambda) and
  `CopyCUDA.cu` (`__device__` lambda) rather than shared via a templated
  `*Impl.h`. A single shared template would instantiate the CPU `ParallelFor`
  in one TU and the CUDA one in another, producing two definitions of the same
  symbol — the linker picks one, and `ParallelFor(CPU): device cuda is not CPU`
  fires at runtime. Keep the bodies per-backend.
- **`Device` equality treats index -1 as a wildcard**: `Device(kCUDA)` (the
  "current/default" device, index -1) compares equal to any same-type device,
  so `cuda()` (index -1) and `to(Device("cuda:0"))` (index 0) interoperate in
  binary ops. The allocator's `CUDAScopedDevice`/`AssertCUDADeviceAvailable`
  resolve -1 to the concrete current device before any `cudaSetDevice` call.
- **Indexing (`index_put_`/`IndexSet`) is non-atomic**: a write with duplicate
  indices (e.g. `t.index_put_({TensorKey::Tensor(idx)}, v)` where `idx` repeats
  a row) gives last-writer-wins, matching PyTorch `index_put_` (no accumulate).
  Use an explicit reduction (e.g. a future `index_add_`) for atomic semantics.
  This applies to both the CPU and CUDA backends — the gather/scatter kernel is
  the same `AdvancedIndexer` with mode-conditional pointer arithmetic.
- **`Tensor::item<T>()` does NOT copy device→host** (Python `.item()`): it reads
  `data_ptr<T>()` directly with no D2H copy/sync. On a *device* 0-d tensor that
  dereferences a device pointer on the host — **segfault on NVIDIA**, silent
  garbage on HIP/ROCm (whose large-BAR mapping makes the device pointer
  host-readable, so it returns 0 / a stale partial instead of crashing). The
  C++ ctests and `test_hip_gpu.py` always go `.sum().cpu().item(...)` (move to
  CPU first). Never call `.item()` on a tensor that may still be on the GPU.
- **`t[i] = v` only does the right thing for basic indexing**: `operator[]`
  returns a Tensor; for int/slice keys that Tensor is a view sharing `*this`'s
  blob, so the existing rvalue `operator=` deep-copies `v` back into the right
  storage. For advanced (Tensor-key) or bool-mask keys the result is a
  materialized gather (its own blob), so `t[idx] = v` writes the temporary,
  not `t`. Use `t.index_put_({TensorKey::Tensor(idx)}, v)` for those.
- **`TensorKey`'s Tensor alternative breaks the `TensorKey.h` ↔ `Tensor.h`
  cycle via `shared_ptr<Tensor>`**: `TensorKey.h` only forward-declares
  `Tensor`; the Tensor-holding constructor and `GetTensor()` are out-of-line in
  `TensorKey.cpp` (which includes `Tensor.h`). `Tensor.h` includes
  `TensorKey.h` (it needs the complete type for `std::vector<TensorKey>`
  members). Do not move the Tensor alternative to hold a `Tensor` by value in
  the variant — that would require `TensorKey.h` to include `Tensor.h`,
  creating a hard cycle.
- **MatMul is the BLAS exception to the op quartet (DESIGN §8.5.A)**: unlike
  every other op, `kernel/cpu/MatMulCPU.cpp` + `kernel/cuda/MatMulCUDA.cu` does NOT use
  `ParallelFor`/`Indexer` — it calls Eigen (CPU) / cuBLAS (CUDA) directly.
  Shape/broadcast logic lives in `Tensor.cpp`'s `do_mm`/`do_bmm`/`do_matmul`/
  `do_addmm`, which allocate the output and call `kernel::MatMul` /
  `kernel::AddMM`. Row-major↔column-major: cuBLAS calls pass `(B, A)` reversed
  with `CUBLAS_OP_N` on both (since `C_row=A@B ⟺ C_row^T=B^T@A^T`); leading
  dims are `n`/`k` respectively. Half: CPU promotes to float (Eigen has no
  half GEMM); CUDA uses `CUBLAS_COMPUTE_32F_FAST_16F` (NOT
  `CUBLAS_COMPUTE_16F`, which requires half-precision alpha/beta). BFloat16
  and integer matmul are rejected. Eigen/CUDA-Eigen warnings are silenced with
  `target_include_directories(... SYSTEM PRIVATE ${EIGEN3_INCLUDE_DIR})`.
- **HIP backend reuses the CUDA tree via `Vendor.h`, not hipify** (DESIGN:
  AMD-GPU parity with ggml's `ggml-hip`). Under `BUILD_HIP_MODULE`,
  `include/ztensor/zt/cuda/Vendor.h` `#define`s every `cuda*`/`cublas*` symbol
  ztensor uses to its `hip*`/`hipblas*` equivalent and pulls in
  `<hip/hip_runtime.h>` + `<hipblas/hipblas.h>`. The macro surface is
  intentionally **minimal** — only the runtime/stream/event/device/BLAS symbols
  ztensor actually references (no driver/VMM/graph/warp-shuffle/CUB intrinsics,
  which ztensor never uses). When adding a new CUDA runtime/BLAS call, add the
  mapping to `Vendor.h`'s HIP branch in the same change. MUSA will extend this
  with a later `#elif defined(BUILD_MUSA_MODULE)` branch (not yet implemented).
- **`__CUDACC__` vs `__HIPCC__`**: nvcc defines `__CUDACC__`, hip-clang defines
  `__HIPCC__`. Every kernel-syntax guard (`__global__`, `__device__`, `<<<>>>`,
  `__host__ __device__`) must read `__CUDACC__ || __HIPCC__` — see `Macros.h`
  (`ZT_HOST_DEVICE`), `ParallelFor.h` (kernel template + launch + `ParallelFor`
  branch), `Tensor.h` (`record_stream`/`set_stream`), and `Half.h`/`BFloat16.h`.
  HIP supports `<<<>>>` natively, so the single launch site (`ParallelFor.h`)
  needs no `#ifdef` body change — only the guard.
- **device `__bf16` is hip-clang-only, not g++**: `Vendor.h`'s HIP branch
  includes `<hip/hip_runtime.h>` but **deliberately omits** `<hip/hip_fp16.h>`
  and `<hip/hip_bf16.h>`. Those headers use the `__bf16` builtin, which
  clang/hip-clang provides but g++ 11.4 (the host `.cpp` compiler in the ROCm
  image) does not — so including them breaks every host TU that pulls `Vendor.h`
  (`CudaMemoryPool.cpp`, etc.). Device half/bf16 types are pulled in only inside
  kernel TUs (under `__HIPCC__`) via `Half.h`/`BFloat16.h`. Do not re-add those
  includes to `Vendor.h`.
- **synthesize `CUDART_VERSION` under HIP**: several host sources
  (`CudaMemoryPool.cpp`, …) guard on `CUDART_VERSION`, which nvcc defines but
  HIP does not. `Vendor.h` defines `CUDART_VERSION 12000` in its HIP branch
  (HIP ≥ 6.5 ≈ CUDA 12). Don't remove it.
- **hipBLAS rejects cuBLAS fast compute types**: `CUBLAS_COMPUTE_32F_FAST_16F`
  / `_FAST_16BF` have no hipBLAS equivalent and return
  `HIPBLAS_STATUS_NOT_SUPPORTED` (=7) at runtime — so the Half/BFloat16 GEMM
  tests fail with "cuBLAS error 7" under HIP. `Vendor.h` maps both `_FAST_*`
  variants (and plain `_32F`) to `HIPBLAS_COMPUTE_32F`. (HIP ≥ 6.5 exposes real
  `HIPBLAS_COMPUTE_*` enums; the older `R_*` fallback form is kept but
  untested.)
- **link-time optimization must be OFF for HIP**: hip-clang adds `-flto=auto`
  for the device-offload link by default; LTO's internalize pass then strips
  entry points nothing inside the link references — most importantly the
  pybind11 module init `PyInit_ztensor` (only the Python dynamic loader calls
  it), and `import ztensor` fails with "does not define module export
  function". Target-level fixes (per-target IPO property, `-fno-lto`,
  `-Wl,-u,PyInit_ztensor`) do not work — the internalize pass ignores them.
  The clean lever is global `CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF` in the HIP
  block of the top-level `CMakeLists.txt`. The CPU/CUDA builds add no `-flto` and
  are unaffected.
- **ROCm libs are not on the loader path in base containers**: `libamdhip64` /
  `libhipblas` / `librocblas` live under `/opt/rocm/lib`, which the base ROCm
  image does **not** add to `ld.so.conf`. The top-level `CMakeLists.txt` bakes
  that dir into `CMAKE_BUILD_RPATH` so the `gtest_discover_tests` build-time
  probe and `ctest` load the libs without a manual `LD_LIBRARY_PATH` (the wheel's
  smoke test still sets `LD_LIBRARY_PATH=/opt/rocm/lib` to mimic a real install,
  whose `ldconfig` does include it).
- **CUDA cache allocator (`CudaMemoryPool`, DESIGN §8.5.E)**: `CUDA_Malloc`/
  `CUDA_Free` in `MemoryManagerCUDA.cpp` are thin shims over
  `CudaMemoryPool::allocate/deallocate(bytes, stream)` — the four-tier
  dispatcher (slab ≤256KB → bucketed ≤16GB → `cudaMallocAsync` → `cudaMalloc`).
  `cudaMemcpyAsync` is **not** pooled (only alloc/free are). Transparency is
  load-bearing: `Blob`/`Tensor`/`MemoryManager` are unchanged, so the existing
  CUDA tests double as the regression gate. Env `ZT_DISABLE_CUDA_CACHE=1`
  bypasses the pool and falls back to direct `cudaMalloc`/`cudaFree` (use this
  under ASan or for baseline benchmarks — pooled reuse otherwise triggers
  use-after-free false positives). `cuda::GetStream()` now reads a
  **thread-local** current stream (declared in public `zt/cuda/Stream.h`,
  implemented in `CUDAStreamContext.cpp`; default = legacy default stream 0, so
  existing single-stream behavior is preserved); the 4
  call sites (`MemoryManagerCUDA.cpp`×3, `ParallelFor.h`×1, `MatMulCUDA.cu`×1)
  pick this up with zero source changes. **Never** call `cudaStreamDestroy`
  without first calling `CudaMemoryPool::release_stream(s)` (or
  `Tensor::ShutdownMemoryPool()` at program end) — live allocations tagged to
  that stream would otherwise leave dangling handles. Cross-stream block reuse
  goes through `bridgeStreams(from, to)` (pooled `cudaEventDisableTiming` edge
  → `cudaStreamWaitEvent`, host-sync fallback), never a raw reuse — same-stream
  reuse is the only fast path.
- **CUDA copy synchronization contract** (was previously mis-documented here as
  a "KNOWN BUG — slab/bucketed pool aliases"; that bug did **not** exist — the
  repro was a use-after-free in the test's `read_back` helper, see the
  `.cpu()`-lifetime note below). The actual contract, which mirrors PyTorch
  (`aten/src/ATen/native/cuda/Copy.cu` + `c10/cuda/CUDAFunctions.h`
  `memcpy_and_sync`) and LichtFeld-Studio's `Tensor::to(Device)`:
  - **H2D / D2H synchronize before returning** (`MemoryManagerCUDA.cpp`:
    `cudaMemcpyAsync` + `cudaStreamSynchronize`). This is load-bearing for host
    buffer lifetime — the factory path `t.to(dst_device)`
    (`TensorFactories.cpp`, arange/linspace/eye/...) returns `t.to(cuda)`,
    where the CPU source `t` dies at the return statement; only the
    synchronized H2D keeps that safe.
  - **D2D is async / stream-ordered** with **no** host sync. Same-device
    ordering comes from CUDA stream ordering; cross-stream reuse is serialized
    by the caching allocator's `bridgeStreams` / `record_stream` (event
    barriers), not by a host sync here. Do **not** add a `cudaStreamSynchronize`
    to `CUDA_MemcpyD2D` — it would serialize D2D chains (e.g. `cat`'s internal
    `narrow().copy_()` loop) for no correctness benefit.
- **Never `cuda -> cpu` + host loop just to validate (performance first)**:
  pulling a CUDA tensor to the host (`t.to(Device(kCPU))` / `.cpu()`) to scan
  it costs an O(numel) D2H copy, a stream sync, and a serial host scan on
  every call — the old `check_index_bounds` did exactly this before every
  `scatter_` / `scatter_add_` / `gather`. Validation of tensor *values* must
  be **debug-only** (`#ifndef NDEBUG`; see `Tensor.cpp::check_index_bounds`,
  since `87ed5a1`) and, on CUDA, run **on the device** in a kernel that
  reports through a tiny flag buffer (`kernel/CheckIndexBoundsCUDA.cu`), never
  by shipping the operand to the host. Release builds compile the check out
  entirely: the kernels trust the caller.

- **`.cpu()` returns a NEW tensor (lifetime rule for test code)**:
  `Tensor::cpu()` / `.cuda()` are **not** in-place — they return a fresh
  tensor (a D2H/H2D copy), exactly like PyTorch's `Tensor::cpu()`
  (`TensorBody.h:333`). So `t.cpu().data_ptr<T>()` is a **use-after-free**: the
  temporary dies at the semicolon and the pointer dangles. When reading a CUDA
  tensor back to host in tests, bind the copy to a named local first
  (`auto h = t.cpu(); const float* p = h.data_ptr<float>();`). The inline form
  `EXPECT_EQ(x.cpu().data_ptr<T>()[i], v)` is safe (the temp lives to the end
  of the full expression); only `const auto* p = x.cpu().data_ptr<T>();`
  followed by separate-statement `p[...]` reads is a UAF. The H2D/D2H sync
  above is what makes the returned temp fully populated at construction, so
  its lifetime is the only thing the caller must manage.

## Testing

Tests live under `tests/`, split by module into per-module `.cpp` files
(currently 21 in `tests/CMakeLists.txt`, plus 2 CUDA-only) that all compile
into a single `zt_sanity_test` binary (GoogleTest, pulled in via
`find_package(GTest CONFIG REQUIRED)` against the system install — there is
**no** FetchContent/vendored copy).

`tests/test_main.cpp` provides the custom `main()` that calls
`zt::Logger::Init()` before `RUN_ALL_TESTS()`; every other file contains
`TEST(Suite, Case)` blocks for its module. `gtest_discover_tests` registers
each case as its own ctest entry.

| File | Coverage |
|---|---|
| `test_main.cpp` | shared entry point |
| `test_core_types.cpp` | ScalarType, Device, SmallVector, ArrayRef, Scalar, TensorKey, SliceSpec, TensorOptions |
| `test_tensor_creation.cpp` | factories: empty, zeros, ones, full, eye, arange, from_blob, `*_like` |
| `test_tensor_views.cpp` | view, reshape, transpose, permute, squeeze, unsqueeze, flatten, slice, expand |
| `test_tensor_copy.cpp` | clone, copy_, to() |
| `test_tensor_assignment.cpp` | shallow lvalue, move, rvalue deep, default ctor |
| `test_element_wise.cpp` | BinaryEW (+,-,*,/), UnaryEW (neg), comparisons (==,!=,<,<=,>,>=,>=,<=), broadcasting, type promotion, true division, inplace/compound |
| `test_reduction.cpp` | sum, mean, max, min (full + per-axis), keepdim, negative dim, multi-axis |
| `test_index.cpp` | basic (int + slice + mixed), advanced (int64 tensor, bool mask, broadcast), index_put_, operator[] |
| `test_half.cpp` | Half (float16): round-trip, special values, numeric_limits, arithmetic, tensor ops, reductions |
| `test_bfloat16.cpp` | BFloat16: round-trip, special values, numeric_limits, arithmetic, tensor ops, reductions |
| `test_matmul.cpp` | matmul/mm/bmm/addmm: 2D GEMM, non-contiguous, Half, batched, batch-broadcast, 1D operands, addmm beta/alpha, error paths, free functions |
| `test_cuda.cpp` | CUDA backend (`#ifdef BUILD_CUDA_MODULE`): device transfer, factories, arithmetic, fill, copy cast, reductions, CUDA indexing, CUDA Half/BFloat16, CUDA matmul (mm/bmm/matmul/addmm, native Half) |
| `test_cuda_memory_pool.cpp` | CUDA cache allocator (§8.5.E, `#ifdef BUILD_CUDA_MODULE`): `CudaStream.*`, `CudaEventPool.*`, `CudaMemPool.*` (hit-rate, slab/bucket routing, multi-stream reuse, release_stream lifecycle, env disable, PrintStats) |
| `test_cuda_stream.cpp` | CUDA per-thread stream + event pool (§8.5.E E-1/E-2, `#ifdef BUILD_CUDA_MODULE`): `CudaStream.*` (default stream, guard RAII, nested guards), `CudaEventPool.*` (reuse, bridgeStreams, shutdown) |
| `test_eigen_convert.cpp` | Optional Eigen interop (`zt::eigen`, links `zt::ztensor_eigen`): vector `from_vector`/`to_vector` round-trips (Vec2f/3f/2d/3d), zero-copy view vs owning-move, `Vec2d` over-alignment stride adaptation; matrix `from_matrix` (ColMajor/RowMajor/Dynamic/Transpose/Block/strided-Map views) + `to_matrix` round-trips (fixed/dynamic, size/dim rejection); batch `std::vector<Matrix>` ↔ 3-D round-trips (incl. RowMajor element); `to_vector`/`to_matrix` CUDA-tensor rejection (host-only); dtype/shape rejection (26 cases) |

Add new tests in the file that matches the module being tested. Run via
`ctest --test-dir build` or directly with `./build/tests/zt_sanity_test`.
Every phase's acceptance test from DESIGN.md §8/§11 should have a
corresponding test case.

To run individual tests or suites:
```bash
./build/tests/zt_sanity_test --gtest_filter='TensorCreation.*'
./build/tests/zt_sanity_test --gtest_filter='ReductionTest.FullSum:IndexTest.*'
```

## When extending the library

Follow DESIGN.md §4.6.3 (the "op quartet") for new operators in phase 3+:
```
src/kernel/Op.h        # public entry + OpCPU (+ OpCUDA under #ifdef)
src/kernel/Op.cpp      # device dispatch (if IsCPU/IsCUDA)
src/kernel/cpu/OpCPU.cpp   # OpenMP implementation
src/kernel/cuda/OpCUDA.cu  # CUDA implementation (BUILD_CUDA_MODULE only)
```
Validate device consistency + shape broadcastability with `ZT_CHECK_*` at the
`Op.cpp` entry, then dispatch. CPU path uses `ParallelFor` (phase 3); CUDA
uses the grid-stride `ElementWiseKernel_` with `ZT_HOST_DEVICE` lambdas.

**Performance first.** This is a hot-path tensor library: never add per-call
work that scales with tensor size (O(numel) scans, full D2H copies, host loops
over device data) for validation or diagnostics. Value-level checks (e.g. index
bounds) are **debug-only** (`#ifndef NDEBUG`) and run **on the device** for
CUDA — the canonical pattern is `kernel/CheckIndexBounds` (CPU: parallel
`ParallelFor` scan; CUDA: grid-stride kernel + O(1) `{flag, bad_value}` D2H;
see the pitfall above). Release builds trust the caller. O(1) shape / dtype /
device contract checks stay in `ZT_CHECK_*` in every build.

Before finishing work on a phase:
1. Build with **clang first** (`-DCMAKE_CXX_COMPILER=clang++`), `-Werror` clean
   (CPU only) **and** with `-DBUILD_CUDA_MODULE=ON` (when the phase touches
   CUDA); then spot-check GCC. A clang-only failure must be fixed, not worked
   around.
2. `clang-format -i` on all changed sources; `clang-format --dry-run -Werror`
   must pass.
3. Extend the matching test file under `tests/` to cover the new behavior;
   `ctest` green.
4. Commit with a Conventional Commit message scoped to the area
   (`feat(kernel): ...`).
5. If the phase is a release milestone, regenerate `CHANGELOG.md` with
   git-cliff.
