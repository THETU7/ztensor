#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Build the ztensor ROCm (HIP) wheel inside the local ztensor-rocm:7.14 image.
#
# Usage:   scripts/ci/build_wheels_rocm.sh
# Wheel:   wheelhouse/ztensor-<ver>+rocm714-cp312-cp312-manylinux_2_35_x86_64.whl
#
# Overrides:
#   ZT_CI_IMAGE=localhost/ztensor-rocm:7.14   podman image to build in
#   GPU_TARGETS=gfx90a;gfx942;gfx1030;gfx1100 AMD GPU targets (gfxNNNN;...)
#
# The ROCm runtime/BLAS libs live in /opt/rocm inside the image, and HIP kernels
# compile for any listed gfx target without a GPU present, so BUILDING the wheel
# needs no device passthrough. (HIP-op run-time tests are run separately on a GPU
# box — see build_inner_rocm.sh's smoke test, which is CPU-only.)
# ----------------------------------------------------------------------------
set -euo pipefail

IMAGE="${ZT_CI_IMAGE:-localhost/ztensor-rocm:7.14}"

# Resolve repo root regardless of the current working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [[ ! -d "$REPO/.git" ]]; then
    echo "[ci] error: could not locate repo root above $SCRIPT_DIR" >&2
    exit 1
fi

# :Z lets podman relabel the bind-mount for SELinux (needed on Fedora hosts).
exec podman run --rm \
    -v "$REPO:/src:Z" \
    -w /src \
    "$IMAGE" \
    /src/scripts/ci/build_inner_rocm.sh
