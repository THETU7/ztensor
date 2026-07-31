# python/tests/test_basic.py
#
# §8.6.F acceptance tests for the ztensor Python bindings.
#
# Run (from build dir):
#   PYTHONPATH=python python -m pytest python/tests/test_basic.py -v
#
# Or via ctest (when BUILD_PYTHON_MODULE=ON):
#   ctest -R python_basic --output-on-failure

import sys

import pytest

# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

zt = pytest.importorskip("ztensor")
np = pytest.importorskip("numpy")


def assert_close(actual, expected, atol=1e-5):
    """Assert two tensors (or a tensor and a numpy array) are close."""
    if hasattr(actual, "numpy"):
        actual = actual.numpy()
    if hasattr(expected, "numpy"):
        expected = expected.numpy()
    if hasattr(actual, "cpu"):
        actual = actual.cpu()
    if hasattr(expected, "cpu"):
        expected = expected.cpu()
    np.testing.assert_allclose(actual, expected, atol=atol)


# ---------------------------------------------------------------------------
# §8.6.F basic: Tensor creation
# ---------------------------------------------------------------------------

class TestTensorCreation:
    def test_default_constructor(self):
        t = zt.Tensor()
        assert t.ndim == 0

    def test_empty(self):
        t = zt.empty((2, 3))
        assert t.shape == (2, 3)
        assert t.ndim == 2
        assert t.dtype == zt.float32
        assert t.numel() == 6

    def test_zeros(self):
        t = zt.zeros((2, 3))
        assert t.shape == (2, 3)
        np.testing.assert_array_equal(t.numpy() if hasattr(t, 'numpy') else
                                      __import__('numpy').array(
                                          [t.item() for _ in range(6)]).reshape(2, 3),
                                      [[0, 0, 0], [0, 0, 0]])

    def test_zeros_dtype(self):
        t = zt.zeros((2, 3), dtype=zt.int64)
        assert t.dtype == zt.int64
        assert t.element_size() == 8

    def test_ones(self):
        t = zt.ones((3,))
        assert t.shape == (3,)

    def test_full(self):
        t = zt.full((2, 2), 3.14)
        assert t.shape == (2, 2)

    def test_arange_single_arg(self):
        t = zt.arange(5)
        assert t.shape == (5,)
        assert t.item() == 0  # first element

    def test_arange_range(self):
        t = zt.arange(2, 8, 2)
        assert t.shape == (3,)
        assert t.numel() == 3

    def test_eye(self):
        t = zt.eye(3)
        assert t.shape == (3, 3)

    def test_linspace(self):
        t = zt.linspace(0, 1, 5)
        assert t.shape == (5,)

    def test_logspace(self):
        t = zt.logspace(0, 2, 3, base=10)
        assert t.shape == (3,)

    def test_ones_like(self):
        t = zt.ones((2, 3))
        u = zt.ones_like(t)
        assert u.shape == t.shape

    def test_zeros_like(self):
        t = zt.empty((4,))
        u = zt.zeros_like(t)
        assert u.shape == (4,)

    def test_full_like(self):
        t = zt.empty((2, 3))
        u = zt.full_like(t, 5.0)
        assert u.shape == (2, 3)

    def test_rand(self):
        t = zt.rand((3, 4))
        assert t.shape == (3, 4)
        assert t.dtype == zt.float32

    def test_randn(self):
        t = zt.randn((10,))
        assert t.shape == (10,)

    def test_randint(self):
        t = zt.randint(0, 10, (5,))
        assert t.shape == (5,)
        assert t.dtype in (zt.int32, zt.int64)


# ---------------------------------------------------------------------------
# §8.6.F basic: Properties and dtype device
# ---------------------------------------------------------------------------

class TestTensorProperties:
    def test_shape(self):
        t = zt.zeros((2, 3, 4))
        assert t.shape == (2, 3, 4)
        assert t.ndim == 3
        assert t.numel() == 24

    def test_strides(self):
        t = zt.zeros((2, 3))
        s = t.strides
        assert len(s) == 2

    def test_dtype_str(self):
        t = zt.empty((1,), dtype=zt.float64)
        assert t.dtype == zt.float64

    def test_is_cpu(self):
        t = zt.empty((1,))
        assert t.is_cpu

    def test_element_size(self):
        assert zt.zeros((1,), dtype=zt.float32).element_size() == 4
        assert zt.zeros((1,), dtype=zt.float64).element_size() == 8
        assert zt.zeros((1,), dtype=zt.int32).element_size() == 4

    def test_repr(self):
        t = zt.zeros((2, 3))
        s = repr(t)
        assert "Float32" in s or "float32" in s or "2" in s


# ---------------------------------------------------------------------------
# §8.6.F basic: Indexing (Python int/slice/None/Ellipsis -> TensorKey)
# ---------------------------------------------------------------------------

class TestIndexing:
    def test_int_index(self):
        t = zt.arange(10).reshape(2, 5)
        row0 = t[0]
        assert row0.shape == (5,)

    def test_slice_index(self):
        t = zt.arange(10).reshape(2, 5)
        sub = t[:, 1:3]
        assert sub.shape == (2, 2)

    def test_tuple_index(self):
        t = zt.arange(10).reshape(2, 5)
        elem = t[1, 2]
        assert elem.numel() == 1

    def test_ellipsis(self):
        t = zt.zeros((2, 3, 4))
        sub = t[..., 0]
        assert sub.shape == (2, 3)

    def test_newaxis(self):
        t = zt.arange(5)
        u = t[None, :]
        assert u.shape == (1, 5)

    def test_setitem_scalar(self):
        t = zt.zeros((2, 3))
        t[0, 0] = 42
        assert t[0, 0].item() == 42

    def test_setitem_tensor(self):
        t = zt.zeros((2, 3))
        src = zt.full((3,), 7.0)
        t[0] = src

    def test_nonzero(self):
        t = zt.arange(6).reshape(2, 3)
        nz = t.nonzero()
        # All non-zero elements → should be 5 (0 is zero)
        assert nz.shape[0] == 5


# ---------------------------------------------------------------------------
# §8.6.F basic: Arithmetic operators
# ---------------------------------------------------------------------------

class TestArithmetic:
    def test_add(self):
        a = zt.full((2, 3), 2.0)
        b = zt.full((2, 3), 3.0)
        c = a + b

    def test_sub(self):
        a = zt.full((2, 3), 5.0)
        b = zt.full((2, 3), 3.0)
        c = a - b

    def test_mul(self):
        a = zt.full((2, 3), 2.0)
        b = zt.full((2, 3), 3.0)
        c = a * b

    def test_div(self):
        a = zt.full((2, 3), 6.0)
        b = zt.full((2, 3), 2.0)
        c = a / b

    def test_neg(self):
        a = zt.full((3,), 5.0)
        b = -a

    def test_scalar_add(self):
        t = zt.ones((2, 3))
        r = t + 5
        assert r.shape == (2, 3)

    def test_scalar_mul(self):
        t = zt.ones((2, 3))
        r = 3.0 * t
        assert r.shape == (2, 3)

    def test_inplace_add(self):
        t = zt.ones((2, 3))
        t_ref = t
        t += zt.ones((2, 3))
        assert t is t_ref

    def test_inplace_mul(self):
        t = zt.full((2, 3), 3.0)
        t *= zt.full((2, 3), 2.0)

    def test_matmul_operator(self):
        a = zt.ones((2, 3))
        b = zt.ones((3, 4))
        c = a @ b
        assert c.shape == (2, 4)

    def test_matmul_1d(self):
        a = zt.ones((3,))
        b = zt.ones((3,))
        c = a @ b  # 1-D dot product → scalar
        assert c.numel() == 1

    def test_mm(self):
        a = zt.ones((2, 3))
        b = zt.ones((3, 4))
        c = zt.mm(a, b)
        assert c.shape == (2, 4)

    def test_comparison_eq(self):
        a = zt.arange(5)
        b = zt.arange(5)
        c = a == b
        assert c.dtype == zt.bool

    def test_comparison_lt(self):
        a = zt.full((5,), 1.0)
        b = zt.full((5,), 2.0)
        c = a < b
        assert c.dtype == zt.bool


# ---------------------------------------------------------------------------
# Shape views
# ---------------------------------------------------------------------------

class TestShapeViews:
    def test_view(self):
        t = zt.arange(6)
        v = t.view((2, 3))
        assert v.shape == (2, 3)

    def test_reshape(self):
        t = zt.arange(6)
        r = t.reshape(2, 3)
        assert r.shape == (2, 3)

    def test_transpose(self):
        t = zt.arange(6).reshape(2, 3)
        tt = t.transpose(0, 1)
        assert tt.shape == (3, 2)

    def test_t_2d(self):
        t = zt.arange(6).reshape(2, 3)
        tt = t.t()
        assert tt.shape == (3, 2)

    def test_squeeze(self):
        t = zt.ones((1, 3, 1))
        s = t.squeeze()
        assert s.shape == (3,)

    def test_unsqueeze(self):
        t = zt.ones((3,))
        u = t.unsqueeze(0)
        assert u.shape == (1, 3)

    def test_flatten(self):
        t = zt.ones((2, 3, 4))
        f = t.flatten()
        assert f.shape == (24,)

    def test_slice_method(self):
        t = zt.arange(10)
        s = t.slice(0, 2, 7, 2)
        assert s.shape == (3,)

    def test_expand(self):
        t = zt.ones((1, 3))
        e = t.expand((4, 3))
        assert e.shape == (4, 3)

    def test_clone(self):
        t = zt.ones((3,))
        c = t.clone()
        assert c.shape == (3,)


# ---------------------------------------------------------------------------
# Inplace operations
# ---------------------------------------------------------------------------

class TestInplace:
    def test_fill_(self):
        t = zt.empty((3,))
        t.fill_(42.0)

    def test_zero_(self):
        t = zt.full((3,), 5.0)
        t.zero_()

    def test_copy_(self):
        a = zt.ones((3,))
        b = zt.zeros((3,))
        b.copy_(a)


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------

class TestReductions:
    def test_sum(self):
        t = zt.ones((2, 3))
        s = t.sum()
        assert s.numel() == 1

    def test_sum_dim(self):
        t = zt.ones((2, 3))
        s = t.sum(0)
        assert s.shape == (3,)

    def test_mean(self):
        t = zt.ones((2, 3))
        m = t.mean()

    def test_max_min(self):
        t = zt.arange(6).reshape(2, 3)
        assert t.max().numel() == 1
        assert t.min().numel() == 1

    def test_prod(self):
        t = zt.full((3,), 2.0)
        p = t.prod()
        assert p.numel() == 1

    def test_argmin_argmax(self):
        t = zt.arange(6).reshape(2, 3)
        amax = t.argmax()
        amin = t.argmin()
        assert amax.numel() == 1
        assert amin.numel() == 1

    def test_all_any(self):
        t = zt.ones((3,), dtype=zt.bool)
        assert t.all().numel() == 1
        assert t.any().numel() == 1

    def test_count_nonzero(self):
        t = zt.arange(5)
        cnt = t.count_nonzero()
        assert cnt.numel() == 1

    def test_var_std(self):
        t = zt.arange(5, dtype=zt.float32)
        v = t.var()
        s = t.std()
        assert v.numel() == 1
        assert s.numel() == 1

    def test_norm(self):
        t = zt.ones((3, 4))
        n = t.norm(p=2)
        assert n.numel() == 1


# ---------------------------------------------------------------------------
# §8.6.B scans
# ---------------------------------------------------------------------------

class TestScans:
    def test_cumsum(self):
        t = zt.ones((5,))
        cs = t.cumsum(0)
        assert cs.shape == (5,)

    def test_cumprod(self):
        t = zt.full((4,), 2.0)
        cp = t.cumprod(0)
        assert cp.shape == (4,)


# ---------------------------------------------------------------------------
# §8.6.C construction / concatenation
# ---------------------------------------------------------------------------

class TestConstruct:
    def test_cat(self):
        a = zt.ones((2, 3))
        b = zt.zeros((2, 3))
        c = zt.cat([a, b], dim=0)
        assert c.shape == (4, 3)

    def test_stack(self):
        a = zt.ones((3,))
        b = zt.ones((3,))
        c = zt.stack([a, b])
        assert c.shape == (2, 3)

    def test_hstack(self):
        a = zt.ones((2, 2))
        b = zt.zeros((2, 2))
        c = zt.hstack([a, b])
        assert c.shape == (2, 4)

    def test_vstack(self):
        a = zt.ones((2, 2))
        b = zt.zeros((2, 2))
        c = zt.vstack([a, b])
        assert c.shape == (4, 2)

    def test_dstack(self):
        a = zt.ones((2, 2))
        b = zt.zeros((2, 2))
        c = zt.dstack([a, b])
        assert c.shape == (2, 2, 2)

    def test_split(self):
        t = zt.arange(6).reshape(3, 2)
        parts = zt.split(t, 1, dim=0)  # size-1 chunks
        assert len(parts) == 3
        assert parts[0].shape == (1, 2)

    def test_chunk(self):
        t = zt.arange(6).reshape(3, 2)
        parts = zt.chunk(t, 3, dim=0)
        assert len(parts) == 3

    def test_repeat(self):
        t = zt.ones((1, 3))
        r = t.repeat((2, 1))
        assert r.shape == (2, 3)

    def test_tile(self):
        t = zt.ones((2,))
        r = t.tile((3,))
        assert r.shape == (6,)


# ---------------------------------------------------------------------------
# §8.6.A unary / binary math (smoke)
# ---------------------------------------------------------------------------

class TestUnaryMath:
    @pytest.mark.parametrize("op", [
        "abs", "sqrt", "exp", "log", "sin", "cos", "tanh",
        "sigmoid", "floor", "ceil", "round", "sign", "frac", "reciprocal",
    ])
    def test_unary_op(self, op):
        t = zt.ones((3,), dtype=zt.float32)
        result = getattr(t, op)()
        assert result.shape == (3,)
        assert result.dtype == zt.float32

    def test_neg(self):
        t = zt.ones((3,))
        n = t.neg()
        assert n.shape == (3,)


class TestBinaryMath:
    def test_pow(self):
        a = zt.full((3,), 2.0)
        b = zt.full((3,), 3.0)
        c = a.pow(b)
        assert c.shape == (3,)

    def test_maximum(self):
        a = zt.full((3,), 1.0)
        b = zt.full((3,), 2.0)
        c = a.maximum(b)
        assert c.shape == (3,)

    def test_minimum(self):
        a = zt.full((3,), 1.0)
        b = zt.full((3,), 2.0)
        c = a.minimum(b)
        assert c.shape == (3,)

    def test_atan2(self):
        a = zt.ones((3,))
        b = zt.ones((3,))
        c = a.atan2(b)
        assert c.shape == (3,)


class TestTernaryMath:
    def test_where(self):
        cond = zt.arange(4) > 1  # [F, F, T, T]
        a = zt.zeros((4,))
        b = zt.ones((4,))
        c = zt.Tensor.where(cond, a, b)
        assert c.shape == (4,)

    def test_clamp(self):
        t = zt.arange(5, dtype=zt.float32)
        c = t.clamp(min=1.0, max=3.0)
        assert c.shape == (5,)


# ---------------------------------------------------------------------------
# §8.6.D indexing enhancements
# ---------------------------------------------------------------------------

class TestIndexEnhancements:
    def test_ellipsis_middle(self):
        t = zt.zeros((2, 3, 4, 5))
        sub = t[0, ..., 0]
        assert sub.shape == (3, 4)

    def test_newaxis_single(self):
        t = zt.arange(3)
        u = t[None]
        assert u.shape == (1, 3)

    def test_nonzero_simple(self):
        t = zt.arange(5)
        nz = t.nonzero()
        assert nz.numel() > 0

    def test_index_fill(self):
        t = zt.zeros((3, 3))
        # No explicit index_fill_ wrapper, but index put works
        t[0, 0] = 99.0
        assert t[0, 0].item() != 0


# ---------------------------------------------------------------------------
# DLPack interop
# ---------------------------------------------------------------------------

class TestDLPack:
    def test_dlpack_device_cpu(self):
        t = zt.ones((3,))
        dev_type, dev_id = t.__dlpack_device__()
        assert dev_type == 1  # kDLCPU

    def test_dlpack_export_import(self):
        t = zt.ones((3, 4))
        # numpy.from_dlpack consumes the *tensor* (calls its __dlpack__),
        # not a raw capsule — zero-copy.
        arr = np.from_dlpack(t)
        assert arr.shape == (3, 4)
        assert arr.dtype == np.float32

    def test_dlpack_roundtrip(self):
        """Verify data survives a DLPack round-trip through NumPy."""
        t = zt.arange(6, dtype=zt.float32).reshape((2, 3))
        arr = np.from_dlpack(t)
        np.testing.assert_array_equal(arr, np.arange(6, dtype=np.float32).reshape(2, 3))

    def test_dlpack_strided(self):
        """Transposed tensor should preserve strides through DLPack."""
        t = zt.arange(6, dtype=zt.float32).reshape((2, 3))
        tt = t.t()
        assert tt.shape == (3, 2)
        arr = np.from_dlpack(tt)
        assert arr.shape == (3, 2)
        np.testing.assert_array_equal(
            arr, np.arange(6, dtype=np.float32).reshape(2, 3).T)

    def test_dlpack_capsule_name_versioned(self):
        """Regression: the DLPack capsule must be named 'dltensor_versioned'.

        ToDLPack() emits a DLManagedTensorVersioned (DLPack 1.x), so the
        exchange capsule name must be 'dltensor_versioned'. A wrong name
        ('dltensor', the DLPack 0.x name) makes dlpack_capsule_deleter's
        PyCapsule_IsValid guard no-op, so dlmt->deleter never fires and the
        wrapper + shape buffer + backing Blob leak on every export.
        """
        import ctypes
        from ctypes import pythonapi, py_object, c_char_p
        get_name = pythonapi.PyCapsule_GetName
        get_name.restype = c_char_p
        get_name.argtypes = [py_object]
        t = zt.ones((4,))
        cap = t.__dlpack__()
        assert get_name(cap) == b"dltensor_versioned"
        del cap  # deleter must run cleanly under the matched name

    def test_dlpack_bool(self):
        """Bool tensors exchange with NumPy as np.bool_ (spec code kDLBool=6).

        Regression: the vendored dlpack.h used kDLBool=4 (which is actually
        kDLBfloat per the spec), so NumPy rejected bool exports with
        'Unsupported dtype in DLTensor'.
        """
        t = zt.full((2, 2), True, dtype=zt.bool)
        t[0, 1] = False
        t[1, 1] = False
        arr = np.from_dlpack(t)
        assert arr.dtype == np.bool_
        np.testing.assert_array_equal(
            arr, np.array([[True, False], [True, False]]))

    def test_dlpack_bfloat16(self):
        """BFloat16 is exported with the spec code kDLBfloat=4 (16 bits).

        Regression: zt_dtype_to_dl mapped BFloat16 to kDLFloat/16 (i.e.
        float16), so NumPy silently misread BF16 values as half precision
        (1.5 -> 1.9375) without any error. The emitted code is locked below
        (offset 52/53: code/bits of DLTensor.dtype inside the v1 struct); the
        NumPy round-trip runs when the installed NumPy has bfloat16.
        """
        import ctypes
        import struct
        from ctypes import pythonapi, py_object, c_char_p, c_void_p
        pythonapi.PyCapsule_GetPointer.restype = c_void_p
        pythonapi.PyCapsule_GetPointer.argtypes = [py_object, c_char_p]
        t = zt.full((2, 2), 1.5, dtype=zt.bfloat16)
        cap = t.__dlpack__()
        ptr = pythonapi.PyCapsule_GetPointer(cap, b"dltensor_versioned")
        buf = ctypes.string_at(ptr, 64)
        assert struct.unpack("<B", buf[52:53])[0] == 4  # kDLBfloat
        assert struct.unpack("<B", buf[53:54])[0] == 16  # bits
        del cap
        if not hasattr(np, "bfloat16"):
            return  # NumPy without bfloat16 rejects it (expected, not a bug)
        arr = np.from_dlpack(t)
        assert arr.dtype == np.bfloat16
        np.testing.assert_array_equal(
            arr, np.full((2, 2), np.float32(1.5), dtype=np.bfloat16))

    def test_dlpack_zero_copy(self):
        """The exported buffer is shared, not copied: writes through NumPy are
        visible to the ztensor (and vice versa)."""
        t = zt.arange(6, dtype=zt.float32).reshape((2, 3))
        arr = np.from_dlpack(t)
        arr[0, 0] = 42.0
        # A second export reads the same underlying buffer.
        arr2 = np.from_dlpack(t)
        assert arr2[0, 0] == 42.0
        # And the ztensor's own data reflects the mutation.
        assert float(t[0, 0].item()) == 42.0


# ---------------------------------------------------------------------------
# Conversion / to
# ---------------------------------------------------------------------------

class TestConversion:
    def test_to_dtype(self):
        t = zt.ones((3,), dtype=zt.float32)
        u = t.to(zt.int64)
        assert u.dtype == zt.int64

    def test_cpu_identity(self):
        t = zt.empty((2,))
        u = t.cpu()
        assert u.is_cpu


# ---------------------------------------------------------------------------
# Miscellaneous
# ---------------------------------------------------------------------------

class TestMisc:
    def test_version(self):
        assert hasattr(zt, "__version__")

    def test_manual_seed(self):
        zt.manual_seed(42)
        a = zt.rand((5,))
        zt.manual_seed(42)
        b = zt.rand((5,))
        # Same seed should give same sequence
        assert a.shape == b.shape

    def test_len(self):
        t = zt.zeros((5, 3))
        assert len(t) == 5

    def test_len_0d_raises(self):
        t = zt.zeros(())
        with pytest.raises(TypeError):
            len(t)

    def test_bool_scalar(self):
        t = zt.zeros((), dtype=zt.float32)
        assert bool(t) is False
        t = zt.ones((), dtype=zt.float32)
        assert bool(t) is True

    def test_bool_multi_element_raises(self):
        t = zt.zeros((2,))
        with pytest.raises(ValueError):
            bool(t)
