# ----------------------------------------------------------------------------
# GPU/HIP smoke test for the ROCm wheel. NOT part of the default pytest run:
# the wheel build container has no GPU, so this is run out-of-band on a GPU box
# against a wheel whose gfx targets include the card. Inside the
# ztensor-rocm:7.14 container with device passthrough:
#
#   LD_LIBRARY_PATH=/opt/rocm/lib python -m pytest python/tests/test_hip_gpu.py -q
#
# Exercises all three GPU kernel families the wheel ships:
#   * elementwise  — Fill + BinaryEW through ParallelFor (the single <<<>>> launch point)
#   * hipBLAS GEMM — MatMulCUDA (column-major trick over hipblasGemmEx)
#   * reduction    — the atomicAdd path (ReductionCUDA)
# Each GPU result is compared against a CPU computation over the SAME source
# tensor, so there is no numpy<->ztensor data-copy dependency: data is built with
# ztensor factories (arange/ones) and moved to the GPU with .cuda().
# ----------------------------------------------------------------------------
import pytest

import ztensor as zt


def _cpu(x):
    """Pull a tensor back to the host as a NumPy array for assertion."""
    return x.cpu().numpy()


def test_elementwise_binary():
    # Source data is built on the CPU, mirrored to the GPU, and the op is run on
    # both: (a + b) * b exercises BinaryEW add then mul through ParallelFor.
    a = zt.arange(512 * 512, dtype=zt.float32).reshape(512, 512)
    b = zt.ones((512, 512), dtype=zt.float32) * 2.0

    cpu_out = (a + b) * b
    gpu_out = (a.cuda() + b.cuda()) * b.cuda()
    assert gpu_out.is_cuda

    # Exact: integer-valued float32 products stay bit-exact across backends.
    import numpy as np
    np.testing.assert_array_equal(_cpu(gpu_out), _cpu(cpu_out))


def test_reduction_sum():
    # Large reduction so the kernel fans through many thread blocks -> atomicAdd.
    a = zt.arange(1024 * 1024, dtype=zt.float32)
    cpu_sum = a.sum().item()              # a is CPU -> 0-d CPU Tensor -> float
    # .cpu() FIRST: Tensor::item<T>() reads data_ptr() directly with no D2H
    # copy/sync, so calling .item() on a *device* 0-d tensor dereferences a
    # device pointer on the host (segfault on NVIDIA; garbage on HIP/ROCm's
    # large-BAR mapping). The ctests always go .sum().cpu().item(...).
    gpu_sum = a.cuda().sum().cpu().item()
    assert a.cuda().sum().is_cuda

    import numpy as np
    # Summing ~1M float32 values accumulates rounding error that grows roughly
    # as sqrt(N)*eps; the CPU (ordered) and GPU (atomicAdd, unordered) paths also
    # sum in different orders, so a few-ULP divergence is expected — compare to
    # float32 precision, not bit-exactly.
    np.testing.assert_allclose(gpu_sum, cpu_sum, rtol=1e-3)


@pytest.mark.parametrize("dtype,rtol", [(zt.float32, 1e-4), (zt.float64, 1e-8)])
def test_hipblas_gemm(dtype, rtol):
    # Distinct prime-ish dims to catch any transpose / leading-dimension mistake
    # in the column-major GEMM adapter (MatMulCUDA).
    m, n, k = 128, 256, 64
    a = zt.arange(m * k, dtype=zt.float64).reshape(m, k)
    b = zt.arange(k * n, dtype=zt.float64).reshape(k, n)
    ref = zt.mm(a, b).cpu().numpy()

    a = a.to(dtype).cuda()
    b = b.to(dtype).cuda()
    c = zt.mm(a, b)
    assert c.is_cuda

    import numpy as np
    np.testing.assert_allclose(_cpu(c), ref, rtol=rtol, atol=1e-2)


def test_host_device_roundtrip():
    # H2D then D2H copy must preserve data exactly (cudaMemcpy paths).
    a = zt.arange(24, dtype=zt.float32).reshape(2, 3, 4)
    import numpy as np
    np.testing.assert_array_equal(_cpu(a.cuda()), _cpu(a))
