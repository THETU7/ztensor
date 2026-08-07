#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# In-container ROCm wheel builder for ztensor. Normally invoked by
# scripts/ci/build_wheels_rocm.sh (via podman); can also be run directly inside
# the ztensor-rocm:7.14 image for debugging.
#
# Produces a repaired manylinux_2_35 wheel in /src/wheelhouse and smoke-tests it
# by installing into a throwaway venv. test_basic.py is CPU-only, so it runs
# without a GPU in this container (HIP-op tests are run separately on the GPU
# box). The wheel itself is built for a set of gfx targets — no GPU is needed to
# COMPILE HIP kernels, only to run them.
#
# Base image: Ubuntu 22.04 (glibc 2.35), apt — NOT manylinux/rpm. So the dep
# check is dpkg-based and the auditwheel policy is manylinux_2_35_x86_64.
# ----------------------------------------------------------------------------
set -euo pipefail

SRC="/src"
WHEELHOUSE="$SRC/wheelhouse"
RAW="$WHEELHOUSE/raw"
# Default mixed-usage target set: MI200/MI300 (gfx90a/gfx942) + RDNA2/3 consumer
# dGPUs (gfx1030/gfx1100). Override via the GPU_TARGETS env. For a local dev
# build on a specific card pass e.g. GPU_TARGETS=gfx1103.
GPU_TARGETS="${GPU_TARGETS:-gfx90a;gfx942;gfx1030;gfx1100}"
# Ubuntu 22.04 base ships glibc 2.35.
PLAT="manylinux_2_35_x86_64"
VERSION_TAG="0.1.0+rocm714"

log()  { printf '\n\033[1;36m[ci]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[ci] error:\033[0m %s\n' "$*" >&2; exit 1; }

[[ -f "$SRC/pyproject.toml" ]] || die "$SRC/pyproject.toml not found (run from repo root)"

# Start clean so the smoke-test loop and final listing reflect only this run.
rm -rf "$RAW"
rm -f "$WHEELHOUSE"/ztensor-*rocm*.whl
mkdir -p "$RAW"

# --- 1. Verify pre-installed deps (baked into the CI image) -----------------
# Ubuntu/apt base (not manylinux/rpm). Eigen via apt; python build deps via pip.
# spdlog is vendored via FetchContent (ZT_USE_VENDORED_SPDLOG=ON, default in
# pyproject.toml), so no system spdlog is required.
dpkg -s libeigen3-dev >/dev/null 2>&1 \
    || die "libeigen3-dev missing — bake into the CI image (apt-get install libeigen3-dev)"
python -c "import scikit_build_core, pybind11, pytest, numpy" 2>/dev/null \
    || die "scikit-build-core/pybind11/pytest/numpy missing — bake into the CI image (pip)"
[[ -d /opt/rocm ]] || die "/opt/rocm not found — this image is not a ROCm base"
# auditwheel >= 6 needs patchelf to rewrite the bundled libs' RPATH. Pin >= 0.17:
# the patchelf ≤ 0.16 RPATH rewrite corrupts large ROCm ELFs (librocblas et al.)
# with "the PHDR segment is not covered by a LOAD segment", producing a wheel
# whose libs fail to load at import time. The pip package bundles its own binary
# and lands ahead of /usr/bin on PATH (the Ubuntu 22.04 base ships 0.14.3).
# Baking a >= 0.17 patchelf into the base image turns this into a satisfied no-op.
pip install -q 'patchelf>=0.17'

# --- 2. Build the HIP wheel (version 0.1.0+rocm714) -------------------------
# Patch the single-source VERSION file to inject a PEP 440 local-version tag so
# the ROCm wheel is distinguishable from the CPU/CUDA ones. Restored on exit
# (even on failure) via a trap.
log "building ROCm wheel (version -> $VERSION_TAG, targets: $GPU_TARGETS)"
cp "$SRC/VERSION" "$SRC/VERSION.orig"
trap 'mv -f "$SRC/VERSION.orig" "$SRC/VERSION"' EXIT
printf '%s\n' "$VERSION_TAG" > "$SRC/VERSION"

# Use arrays so the semicolon-list in GPU_TARGETS survives as one value. These
# cmake.define keys ride on top of the defaults in pyproject.toml
# (BUILD_PYTHON_MODULE=ON, BUILD_TESTS/OFF, vendored spdlog, warnings off).
cfg=(
    --config-settings="cmake.define.BUILD_HIP_MODULE=ON"
    --config-settings="cmake.define.GPU_TARGETS=$GPU_TARGETS"
    --config-settings="cmake.define.ROCM_PATH=/opt/rocm"
)
pip wheel "$SRC" --no-deps --no-build-isolation -w "$RAW" "${cfg[@]}"
mv -f "$SRC/VERSION.orig" "$SRC/VERSION"
trap - EXIT

shopt -s nullglob
raw_wheels=("$RAW"/ztensor-*.whl)
((${#raw_wheels[@]})) || die "no raw wheel was produced"

# --- 3. auditwheel repair -> manylinux_2_35 --------------------------------
# Unlike the CUDA wheel (which self-contains libcudart/libcublas), the ROCm
# wheel EXPECTS a matching system ROCm install and bundles none of it:
#
#   * auditwheel's soname-renaming step runs `patchelf --set-soname` on every
#     bundled lib. patchelf ≤ 0.18 (every pip-installable version) corrupts the
#     large ROCm ELFs (librocblas et al.): "the PHDR segment is not covered by a
#     LOAD segment", and the resulting libs fail to load at import. The fix
#     (patchelf ≥ 0.18) is not on PyPI.
#   * Bundling is also wasteful: the transitive closure pulled in by libamdhip64
#     includes the JIT chain — 143 MB libLLVM + 102 MB libclang-cpp + libamd_comgr
#     — that ztensor never uses at runtime (kernels are pre-compiled for the gfx
#     targets, not JIT'd). A bundled wheel would be ~800 MB.
#
# So: enumerate the ROCm-provided sonames the module links, --exclude each from
# auditwheel (leave external), and ship a small wheel that requires system ROCm
# — the convention PyTorch/JAX ROCm wheels follow. Only the non-ROCm external
# deps (vendored libspdlog/libfmt are static; libgomp is the one bundled lib)
# ride along in ztensor.libs.
#
# The module .so keeps its RPATH to /opt/rocm/lib from the dev build, but
# auditwheel rewrites it; at install time the loader resolves the ROCm sonames
# via the user's ldconfig (the official ROCm install adds /opt/rocm/lib to it).
EXCLUDE_ARGS=()
exclude_tmp="$(mktemp -d)"
for whl in "${raw_wheels[@]}"; do
    mod_so="$(python -c "import zipfile,sys
z=zipfile.ZipFile(sys.argv[1])
print(next(n for n in z.namelist() if n.endswith('.so') and '.libs' not in n))" "$whl")"
    python -c "import zipfile; zipfile.ZipFile('$whl').extract('$mod_so','$exclude_tmp')"
    # ldd resolves via the module's build RPATH (/opt/rocm/lib), so this lists
    # exactly the ROCm sonames auditwheel would otherwise bundle.
    while read -r soname; do
        EXCLUDE_ARGS+=(--exclude "$soname")
    done < <(ldd "$exclude_tmp/$mod_so" 2>/dev/null \
             | grep -oE '/opt/rocm/lib/[^ :]+' \
             | xargs -r -n1 basename 2>/dev/null | sort -u)
done
rm -rf "$exclude_tmp"
# Each exclude contributes two array slots (--exclude + its soname); report the
# lib count. ${EXCLUDE_ARGS[@]} remains the authoritative set passed below.
n_excludes=$(( ${#EXCLUDE_ARGS[@]} / 2 ))
log "auditwheel repair -> $PLAT (excluding ${n_excludes} ROCm libs; system ROCm required at runtime)"
for whl in "${raw_wheels[@]}"; do
    auditwheel repair --plat "$PLAT" -w "$WHEELHOUSE" "${EXCLUDE_ARGS[@]}" "$whl"
done
rm -rf "$RAW"

# --- 4. smoke test the repaired wheel --------------------------------------
# CPU-only import + test_basic.py. The build container's ROCm lives in
# /opt/rocm/lib but is NOT in ldconfig, so set LD_LIBRARY_PATH to mimic a real
# install (the official ROCm packages put it on the loader path). Running an
# actual HIP op needs a GPU and is done out-of-band on a GPU box (the wheel's gfx
# targets may not match the build host's card anyway).
for whl in "$WHEELHOUSE"/ztensor-*rocm*.whl; do
    log "smoke test: $(basename "$whl")"
    rm -rf /tmp/zt-venv
    # --system-site-packages inherits the image's baked-in pytest + numpy so the
    # throwaway venv can run the tests without a network install.
    python -m venv --system-site-packages /tmp/zt-venv
    /tmp/zt-venv/bin/pip install -q --disable-pip-version-check "$whl"
    LD_LIBRARY_PATH=/opt/rocm/lib /tmp/zt-venv/bin/python -c \
        "import ztensor; print('ztensor', ztensor.__version__); t=ztensor.zeros(3); print(type(t), tuple(t.shape))"
    LD_LIBRARY_PATH=/opt/rocm/lib /tmp/zt-venv/bin/python -m pytest "$SRC/python/tests/test_basic.py" -q
    rm -rf /tmp/zt-venv
done

log "done. wheel in $WHEELHOUSE (system ROCm required at runtime):"
ls -lh "$WHEELHOUSE"/ztensor-*rocm*.whl
