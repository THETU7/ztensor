#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Build ztensor wheels (CPU + CUDA 11.8) inside the local manylinux-cu118 image.
#
# Usage:   scripts/ci/build_wheels.sh [cpu|cuda|both]   (default: both)
# Wheels:  wheelhouse/ztensor-<ver>-cp312-cp312-manylinux_2_28_x86_64.whl
#
# Override the image with ZT_CI_IMAGE=... if you tagged it differently.
# ----------------------------------------------------------------------------
set -euo pipefail

IMAGE="${ZT_CI_IMAGE:-localhost/manylinux-cu118:8.10}"
WHAT="${1:-both}"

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
    /src/scripts/ci/build_inner.sh "$WHAT"
