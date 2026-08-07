#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Build ztensor's MUSA (Moore Threads) backend inside the local
# ztensor-musa:rc4.3.0 image — a compile check (no Moore Threads device needed).
#
# Usage:   scripts/ci/build_musa.sh
# Output:  configures + compiles the ztensor library, tests, and examples with
#          BUILD_MUSA_MODULE=ON under Moore Threads' clang (mcc). MUSA kernels
#          compile to device code for the listed mp_<N> targets without a GPU
#          present, so this proves the backend builds end-to-end. Running the
#          GPU-op tests needs a real device and is done out-of-band.
#
# Overrides:
#   ZT_CI_IMAGE=localhost/ztensor-musa:rc4.3.0   podman image to build in
#   ZT_MUSA_ARCHITECTURES=21                      bare Moore Threads arch numbers
#                                                 (semicolon-separated, e.g. 21;22;31)
#   ZT_RUN_TESTS=1                                also run the CPU-only ctest subset
# ----------------------------------------------------------------------------
set -euo pipefail

IMAGE="${ZT_CI_IMAGE:-localhost/ztensor-musa:rc4.3.0}"

# Resolve repo root regardless of the current working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [[ ! -d "$REPO/.git" ]]; then
    echo "[ci] error: could not locate repo root above $SCRIPT_DIR" >&2
    exit 1
fi

# :Z lets podman relabel the bind-mount for SELinux (needed on Fedora hosts).
# Forward ZT_MUSA_ARCHITECTURES / ZT_RUN_TESTS so the inner builder honors them.
exec podman run --rm \
    -e ZT_MUSA_ARCHITECTURES \
    -e ZT_RUN_TESTS \
    -v "$REPO:/src:Z" \
    -w /src \
    "$IMAGE" \
    /src/scripts/ci/build_inner_musa.sh
