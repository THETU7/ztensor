#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# In-container wheel builder for ztensor. Normally invoked by
# scripts/ci/build_wheels.sh (via podman); can also be run directly inside the
# manylinux-cu118 image for debugging.
#
#   build_inner.sh [cpu|cuda|both]   (default: both)
#
# Produces repaired manylinux wheels in /src/wheelhouse and smoke-tests
# each by installing it into a throwaway venv. test_basic.py is CPU-only, so it
# runs fine for both the CPU and CUDA wheels even without a GPU in this
# container (CUDA-op tests are exercised separately on the GPU box).
# ----------------------------------------------------------------------------
set -euo pipefail

WHAT="${1:-both}"
SRC="/src"
WHEELHOUSE="$SRC/wheelhouse"
RAW="$WHEELHOUSE/raw"
# CUDA 11.8 caps at sm_90; the build container has no GPU, so 'native' would
# fail nvcc auto-detection. Cover Volta..Hopper.
CUDA_ARCHS="70;75;80;86;90"
# Target wheel policy: AlmaLinux 8 ships glibc 2.28. auditwheel requires the
# arch-suffixed tag (the bare "manylinux_2_28" is not a valid --plat choice).
PLAT="manylinux_2_28_x86_64"

log()  { printf '\n\033[1;36m[ci]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[ci] error:\033[0m %s\n' "$*" >&2; exit 1; }

[[ "$WHAT" =~ ^(cpu|cuda|both)$ ]] || die "usage: build_inner.sh [cpu|cuda|both]"
[[ -f "$SRC/pyproject.toml" ]]     || die "$SRC/pyproject.toml not found (run from repo root)"

# Start clean so the smoke-test loop and final listing reflect only this run.
rm -rf "$RAW"
rm -f "$WHEELHOUSE"/ztensor-*.whl
mkdir -p "$RAW"

# --- 1. Verify pre-installed deps (baked into the CI image) -----------------
# The image is expected to ship spdlog-devel + eigen3-devel (dnf) and
# scikit-build-core + pybind11 + pytest + numpy (pip) so the build runs fully
# offline via --no-build-isolation. Fail fast with a clear pointer if missing.
rpm -q spdlog-devel eigen3-devel >/dev/null 2>&1 \
    || die "spdlog-devel/eigen3-devel missing — bake into the CI image (dnf)"
python -c "import scikit_build_core, pybind11, pytest, numpy" 2>/dev/null \
    || die "scikit-build-core/pybind11/pytest/numpy missing — bake into the CI image (pip)"
# auditwheel >= 6 needs patchelf >= 0.14, but AlmaLinux 8 / EPEL only ships 0.12.
# The pip `patchelf` package bundles a modern binary and lands ahead of /usr/bin
# on PATH, so this unconditionally fixes a stock image (idempotent otherwise).
# Baking patchelf into the base image turns this into a satisfied no-op.
pip install -q 'patchelf>=0.14'

# --- helper: build one wheel into $RAW -------------------------------------
build_wheel() {
    local cuda="$1"
    # Use an array so the semicolon-list in CUDA_ARCHS survives as one value.
    local cfg=(--config-settings="cmake.define.BUILD_CUDA_MODULE=$cuda")
    # The CI image's system spdlog/fmt are too old for Log.h; vendor a recent
    # spdlog (bundled fmt) via FetchContent.
    cfg+=(--config-settings="cmake.define.ZT_USE_VENDORED_SPDLOG=ON")
    [[ "$cuda" == ON ]] && cfg+=(--config-settings="cmake.define.CMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS")
    log "pip wheel (BUILD_CUDA_MODULE=$cuda)"
    pip wheel "$SRC" --no-deps --no-build-isolation -w "$RAW" "${cfg[@]}"
}

# --- 2. CPU wheel (version 0.1.0) -------------------------------------------
if [[ "$WHAT" == cpu || "$WHAT" == both ]]; then
    build_wheel OFF
fi

# --- 3. CUDA wheel (version 0.1.0+cu118) -----------------------------------
# Patch the single-source VERSION file to inject a PEP 440 local-version tag so
# the CUDA wheel is distinguishable from the CPU one. Restored on exit (even on
# failure) via a trap.
if [[ "$WHAT" == cuda || "$WHAT" == both ]]; then
    log "building CUDA wheel (version -> 0.1.0+cu118)"
    cp "$SRC/VERSION" "$SRC/VERSION.orig"
    trap 'mv -f "$SRC/VERSION.orig" "$SRC/VERSION"' EXIT
    printf '0.1.0+cu118\n' > "$SRC/VERSION"
    build_wheel ON
    mv -f "$SRC/VERSION.orig" "$SRC/VERSION"
    trap - EXIT
fi

shopt -s nullglob
raw_wheels=("$RAW"/ztensor-*.whl)
((${#raw_wheels[@]})) || die "no raw wheels were produced"

# --- 4. auditwheel repair -> manylinux_2_28 --------------------------------
# Bundles the external .so closure (libspdlog, libgomp, and for the CUDA wheel
# libcudart/libcublas/libcublasLt) into <pkg>.libs and rewrites RPATH.
log "auditwheel repair -> $PLAT"
for whl in "${raw_wheels[@]}"; do
    auditwheel repair --plat "$PLAT" -w "$WHEELHOUSE" "$whl"
done
rm -rf "$RAW"

# --- 5. smoke test each repaired wheel -------------------------------------
# auditwheel emits the full compatibility range as the wheel tag (e.g.
# manylinux_2_27_x86_64.manylinux_2_28_x86_64), so match by prefix only: after
# raw/ is removed every ztensor-*.whl in $WHEELHOUSE is a repaired wheel.
for whl in "$WHEELHOUSE"/ztensor-*.whl; do
    log "smoke test: $(basename "$whl")"
    rm -rf /tmp/zt-venv
    # --system-site-packages inherits the image's baked-in pytest + numpy so the
    # throwaway venv can run the tests without a network install.
    python -m venv --system-site-packages /tmp/zt-venv
    /tmp/zt-venv/bin/pip install -q --disable-pip-version-check "$whl"
    /tmp/zt-venv/bin/python -c \
        "import ztensor; print('ztensor', ztensor.__version__); t=ztensor.zeros(3); print(type(t), tuple(t.shape))"
    /tmp/zt-venv/bin/python -m pytest "$SRC/python/tests/test_basic.py" -q
    rm -rf /tmp/zt-venv
done

log "done. wheels in $WHEELHOUSE:"
ls -lh "$WHEELHOUSE"/ztensor-*.whl
