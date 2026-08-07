#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# In-container MUSA backend builder for ztensor. Normally invoked by
# scripts/ci/build_musa.sh (via podman); can also be run directly inside the
# ztensor-musa:rc4.3.0 image for debugging.
#
# Configures ztensor with BUILD_MUSA_MODULE=ON using Moore Threads' clang
# (mcc) as the CXX compiler, then builds the library, tests, and examples.
# MUSA device code compiles for the configured mp_<N> targets without a GPU,
# so this is a pure compile check — the goal is "it builds". Set ZT_RUN_TESTS=1
# to additionally run the CPU-only ctest subset (GPU-op tests need a device).
#
# Base image: Ubuntu 22.04, MUSA 4.3.0 under /usr/local/musa.
# ----------------------------------------------------------------------------
set -euo pipefail

SRC="/src"
BUILD="$SRC/build-musa"
# Default Moore Threads arch: mp_21 (MTT S80 / S80 / S4000). Override with a
# bare-number semicolon list, e.g. ZT_MUSA_ARCHITECTURES="21;22;31".
ZT_MUSA_ARCHITECTURES="${ZT_MUSA_ARCHITECTURES:-21}"
MUSA_PATH="${MUSA_PATH:-/usr/local/musa}"
MUSA_CXX="$MUSA_PATH/bin/clang++"

log()  { printf '\n\033[1;36m[ci]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[ci] error:\033[0m %s\n' "$*" >&2; exit 1; }

[[ -f "$SRC/CMakeLists.txt" ]] || die "$SRC/CMakeLists.txt not found (run from repo root)"
[[ -x "$MUSA_CXX" ]]           || die "$MUSA_CXX not found — this image is not a MUSA base"
command -v cmake >/dev/null    || die "cmake missing — bake into the CI image"
# Eigen backs the CPU matmul GEMM and is always required.
pkg-config --exists eigen3 2>/dev/null \
    || dpkg -s libeigen3-dev >/dev/null 2>&1 \
    || [[ -d /usr/include/eigen3 ]] \
    || die "Eigen3 not found — bake into the CI image (apt-get install libeigen3-dev)"

# --- 1. Configure ----------------------------------------------------------
# BUILD_MUSA_MODULE drives the .cu-as-CXX `-x musa -mtgpu` compilation (see the
# top-level CMakeLists). The CXX compiler must be MUSA's clang++ (validated in
# CMake): it is the only driver that accepts -x musa, and CMake uses a single
# CXX compiler for the whole project. Warnings-as-errors is left at its default
# (ON) so the MUSA build is held to the same standard as CUDA/HIP; flip it off
# with -DZT_WARNINGS_AS_ERRORS=OFF if a MUSA header emits an unfixable warning.
log "configuring MUSA backend (arches: mp_${ZT_MUSA_ARCHITECTURES}, CXX: $MUSA_CXX)"
cmake -S "$SRC" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$MUSA_CXX" \
    -DMUSA_PATH="$MUSA_PATH" \
    -DBUILD_MUSA_MODULE=ON \
    -DZT_MUSA_ARCHITECTURES="$ZT_MUSA_ARCHITECTURES"

# --- 2. Build (the compile check) -----------------------------------------
# Build every target — library + tests + examples. This is the proof that the
# MUSA backend compiles end-to-end (device kernels for mp_<N> + host runtime +
# muBLAS GEMM). No GPU is needed to compile.
log "building (library + tests + examples)"
cmake --build "$BUILD" -j"$(nproc)"

# --- 3. Optional CPU-only test smoke --------------------------------------
# The GPU-op tests (test_cuda*, anything touching a device) need a Moore Threads
# GPU and are skipped here. gtest_discover_tests already ran the binary at build
# time to enumerate tests (it loads libmusart via the build RPATH — no device
# touched for --gtest_list_tests), so ctest is populated. Filter to the CPU
# suites only; GPU suites are excluded by name keyword.
if [[ "${ZT_RUN_TESTS:-0}" == "1" ]]; then
    log "running CPU-only ctest subset (GPU-op tests need a device; excluded)"
    ( cd "$BUILD" \
      && ctest --output-on-failure -E 'Cuda|GPU|Stream|MemoryPool|Pool' ) \
        || log "ctest reported failures (non-fatal for the compile check)"
fi

log "done. MUSA backend built successfully in $BUILD"
