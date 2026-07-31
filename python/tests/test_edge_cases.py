# python/tests/test_edge_cases.py
#
# Edge-case unit tests for the ztensor Python bindings.
#
# The cases are mined from the PyTorch test suite
# (/home/thetu/git/pytorch/test): zero-size and 0-d tensors, negative and
# out-of-range indices/dims, division-by-zero, NaN/Inf math, empty-set
# reductions, matmul edge shapes, concatenation errors, and DLPack edge
# exports. Each test asserts ztensor's *actual* semantics; where they
# deliberately diverge from PyTorch (IEEE remainder vs. Python modulo, round
# half-away-from-zero vs. banker's rounding, empty-mean raising instead of
# NaN, RuntimeError instead of IndexError for out-of-range indices) the
# difference is called out in a comment.
#
# Run (from build dir):
#   PYTHONPATH=python python -m pytest python/tests/test_edge_cases.py -v
#
# Or via ctest (when BUILD_PYTHON_MODULE=ON):
#   ctest -R python_edge_cases --output-on-failure

import math

import pytest

zt = pytest.importorskip("ztensor")
np = pytest.importorskip("numpy")


def assert_close(actual, expected, atol=1e-5):
    """Assert a tensor and a numpy array (or two tensors) are close."""
    if hasattr(actual, "numpy"):
        actual = actual.numpy()
    if hasattr(expected, "numpy"):
        expected = expected.numpy()
    np.testing.assert_allclose(actual, expected, atol=atol)


# ---------------------------------------------------------------------------
# Creation / factories: zero-size, 0-d, negative dims, arange/linspace edges
# ---------------------------------------------------------------------------

class TestCreationEdges:
    def test_arange_default_is_float32(self):
        # ztensor's arange defaults to float32 (not int64 like torch).
        t = zt.arange(5)
        assert t.dtype == zt.float32
        assert_close(t, [0, 1, 2, 3, 4])

    def test_arange_negative_step(self):
        assert_close(zt.arange(1, -1, -1), [1, 0])
        assert_close(zt.arange(1, 0, -1), [1])
        assert_close(zt.arange(0, -5, -2), [0, -2, -4])

    def test_arange_step_zero_raises(self):
        with pytest.raises(RuntimeError):
            zt.arange(0, 5, 0)

    def test_arange_equal_bounds_empty(self):
        assert zt.arange(2, 2).numel() == 0

    def test_arange_float(self):
        # PyTorch test_arange: torch.arange(0.6, 0.89, 0.1) == [0.6, 0.7, 0.8]
        assert_close(zt.arange(0.6, 0.89, 0.1), [0.6, 0.7, 0.8], atol=1e-6)

    def test_arange_int_dtype(self):
        t = zt.arange(5, dtype=zt.int64)
        assert t.dtype == zt.int64
        assert_close(t, [0, 1, 2, 3, 4])

    def test_linspace_single_step(self):
        # torch.linspace(0, 1, 1) == [0]
        assert_close(zt.linspace(0, 1, 1), [0.0])

    def test_linspace_zero_steps_empty(self):
        assert zt.linspace(0, 1, 0).numel() == 0

    def test_linspace_negative_steps_raises(self):
        with pytest.raises(RuntimeError):
            zt.linspace(0, 1, -1)

    def test_linspace_descending(self):
        assert_close(zt.linspace(1, 0, 5), [1.0, 0.75, 0.5, 0.25, 0.0])

    def test_logspace_base(self):
        assert_close(zt.logspace(0, 2, 3, base=10), [1.0, 10.0, 100.0])

    def test_zero_size_tensor(self):
        t = zt.zeros((0, 3))
        assert t.shape == (0, 3)
        assert t.numel() == 0
        assert_close(t, np.zeros((0, 3)))

    def test_zero_dim_tensor(self):
        t = zt.zeros(())
        assert t.ndim == 0
        assert t.numel() == 1
        assert_close(t, np.array(0.0))

    def test_negative_dim_raises(self):
        with pytest.raises(RuntimeError):
            zt.zeros((2, -3))

    def test_eye_zero(self):
        assert zt.eye(0).shape == (0, 0)

    def test_full_with_inf(self):
        assert_close(zt.full((2,), float("inf")), [math.inf, math.inf])

    def test_randint_equal_bounds_raises(self):
        with pytest.raises(RuntimeError):
            zt.randint(5, 5, (3,))

    def test_randint_dtype(self):
        assert zt.randint(0, 10, (5,), dtype=zt.int64).dtype == zt.int64


# ---------------------------------------------------------------------------
# Shape views: -1 wildcards, invalid dims, expand/broadcast contracts
# ---------------------------------------------------------------------------

class TestViewEdges:
    def test_view_minus_one(self):
        # torch.view(-1) flattens; the single-int form is supported.
        assert zt.arange(6).view(-1).shape == (6,)
        assert zt.arange(6).view(6).shape == (6,)
        assert zt.arange(6).reshape(-1).shape == (6,)
        assert zt.arange(6).reshape(2, -1).shape == (2, 3)

    def test_view_incompatible_raises(self):
        with pytest.raises(RuntimeError):
            zt.arange(6).view(2, 2)

    def test_reshape_incompatible_raises(self):
        with pytest.raises(RuntimeError):
            zt.arange(6).reshape(3, 3)

    def test_view_on_non_contiguous_raises(self):
        t = zt.arange(6).reshape(2, 3).transpose(0, 1)
        assert not t.is_contiguous()
        with pytest.raises(RuntimeError):
            t.view(6)
        # reshape copies on demand instead of erroring.
        assert t.reshape(6).shape == (6,)

    def test_transpose_negative_dim(self):
        t = zt.arange(6).reshape(2, 3).transpose(-1, 0)
        assert t.shape == (3, 2)
        assert_close(t, np.arange(6).reshape(2, 3).T)

    def test_transpose_out_of_range_raises(self):
        with pytest.raises(RuntimeError):
            zt.arange(6).reshape(2, 3).transpose(0, 2)

    def test_t_requires_2d(self):
        with pytest.raises(RuntimeError):
            zt.arange(3).t()

    def test_squeeze_out_of_range_raises(self):
        with pytest.raises(RuntimeError):
            zt.zeros((1, 3)).squeeze(5)

    def test_squeeze_non_unit_noop(self):
        assert zt.zeros((2, 3)).squeeze().shape == (2, 3)

    def test_unsqueeze_negative_dim(self):
        assert zt.zeros((3,)).unsqueeze(-1).shape == (3, 1)

    def test_unsqueeze_out_of_range_raises(self):
        with pytest.raises(RuntimeError):
            zt.zeros((3,)).unsqueeze(5)

    def test_flatten_start_gt_end_raises(self):
        with pytest.raises(RuntimeError):
            zt.zeros((2, 3)).flatten(1, 0)

    def test_flatten_0d(self):
        assert zt.zeros(()).flatten().shape == ()

    def test_permute_positional(self):
        t = zt.zeros((2, 3, 4))
        assert t.permute(2, 0, 1).shape == (4, 2, 3)
        assert t.permute((2, 0, 1)).shape == (4, 2, 3)

    def test_expand_incompatible_raises(self):
        with pytest.raises(RuntimeError):
            zt.zeros((1, 3)).expand((3, 2))

    def test_expand_keep_dim(self):
        # -1 keeps the existing extent (torch.expand contract). Regression:
        # expand used to keep a literal -1 in the shape.
        assert zt.zeros((1, 3)).expand((-1, 3)).shape == (1, 3)
        assert zt.zeros((1, 3)).expand((2, -1)).shape == (2, 3)

    def test_broadcast_to_fewer_dims(self):
        # Leading dims are prepended as size-1 (torch.broadcast_to).
        assert zt.zeros((3,)).broadcast_to((2, 1, 3)).shape == (2, 1, 3)

    def test_broadcast_to_incompatible_raises(self):
        with pytest.raises(RuntimeError):
            zt.zeros((1, 3)).broadcast_to((2, 2))

    def test_narrow_out_of_range_raises(self):
        with pytest.raises(RuntimeError):
            zt.arange(6).narrow(0, 2, 10)

    def test_narrow_zero_length(self):
        assert zt.arange(6).narrow(0, 2, 0).shape == (0,)

    def test_slice_clamps_high_end(self):
        # Slices clamp out-of-range bounds instead of erroring (torch parity).
        assert_close(zt.arange(5)[0:100], [0, 1, 2, 3, 4])

    def test_slice_negative_step(self):
        assert_close(zt.arange(5)[::-1], [4, 3, 2, 1, 0])
        assert_close(zt.arange(10)[5:1:-2], [5, 3])
        assert zt.arange(5)[0:3:-1].shape == (0,)

    def test_repeat_zero(self):
        assert zt.ones((2,)).repeat((0,)).shape == (0,)

    def test_tile_multi_dim(self):
        assert zt.ones((1, 2)).tile((2, 3)).shape == (2, 6)

    def test_negative_stride_view(self):
        rev = zt.arange(5)[::-1]
        assert rev.strides == (-1,)
        assert_close(rev, [4, 3, 2, 1, 0])


# ---------------------------------------------------------------------------
# Indexing: negative / out-of-range, ellipsis / newaxis, bool masks
# ---------------------------------------------------------------------------

class TestIndexEdges:
    def test_negative_int_index(self):
        t = zt.arange(10).reshape(2, 5)
        assert t[-1].shape == (5,)
        assert t[-1, -1].item() == 9

    def test_int_index_out_of_range_raises(self):
        t = zt.arange(10).reshape(2, 5)
        # NOTE: torch raises IndexError; ztensor raises RuntimeError.
        with pytest.raises(RuntimeError):
            t[5]
        with pytest.raises(RuntimeError):
            t[0, 5]
        with pytest.raises(RuntimeError):
            t[-3]

    def test_negative_slice_bounds(self):
        t = zt.arange(10).reshape(2, 5)
        assert_close(t[:, -2:], [[3, 4], [8, 9]])

    def test_ellipsis_leading_and_trailing(self):
        t = zt.zeros((2, 3, 4))
        assert t[..., 0].shape == (2, 3)
        assert t[0, ...].shape == (3, 4)

    def test_multiple_ellipsis_raises(self):
        with pytest.raises(RuntimeError):
            zt.zeros((2, 3, 4))[..., ..., 0]

    def test_newaxis_multiple(self):
        assert zt.arange(3)[None, None].shape == (1, 1, 3)

    def test_bool_mask_1d(self):
        t = zt.arange(5)
        assert_close(t[t > 2], [3, 4])

    def test_bool_mask_nd(self):
        t = zt.arange(6, dtype=zt.float32).reshape(2, 3)
        mask = t > 3  # [[F,F,F],[F,T,T]]
        assert_close(t[mask], [4.0, 5.0])

    def test_bool_mask_wrong_shape_raises(self):
        # Regression: a wrong-shape mask used to silently feed NonZero coords
        # (offsets into the *mask* shape) to the gather kernel as offsets into
        # the *tensor* shape. torch raises IndexError; ztensor raises
        # RuntimeError.
        t = zt.arange(24, dtype=zt.float32).reshape(2, 3, 4)
        bad = zt.ones((3, 4), dtype=zt.bool)  # dim 0: 3 != 2
        with pytest.raises(RuntimeError):
            t[bad]
        with pytest.raises(RuntimeError):
            t[0, zt.ones((4,), dtype=zt.bool)]  # dim 1 is 3, not 4

    def test_bool_mask_prefix_match(self):
        # A mask with fewer dims matches the leading dims (torch parity).
        t = zt.arange(24, dtype=zt.float32).reshape(2, 3, 4)
        mask = (zt.arange(6, dtype=zt.float32).reshape(2, 3) >= 4)
        r = t[mask]
        assert r.shape == (2, 4)
        assert_close(r, [[16, 17, 18, 19], [20, 21, 22, 23]])

    def test_advanced_tensor_key(self):
        t = zt.arange(10, dtype=zt.float32).reshape(2, 5)
        idx = zt.zeros((2,), dtype=zt.int64)
        idx[0] = 1
        idx[1] = 0
        assert t[idx].shape == (2, 5)
        assert_close(t[idx], [[5, 6, 7, 8, 9], [0, 1, 2, 3, 4]])

    def test_setitem_out_of_range_raises(self):
        t = zt.zeros((2, 5))
        with pytest.raises(RuntimeError):
            t[5, 0] = 1.0

    def test_setitem_wrong_shape_raises(self):
        t = zt.zeros((2, 5))
        with pytest.raises(RuntimeError):
            t[0] = zt.zeros((2, 2))

    def test_getitem_unsupported_key_raises(self):
        with pytest.raises(IndexError):
            zt.arange(5)[1.5]
        with pytest.raises(IndexError):
            zt.arange(5)["x"]

    def test_index_empty_tensor(self):
        assert zt.zeros((0, 3))[:, 1].shape == (0,)

    def test_masked_select_wrong_mask_shape_raises(self):
        with pytest.raises(RuntimeError):
            zt.arange(5).masked_select(zt.zeros((3,), dtype=zt.bool))

    def test_masked_select_0d_mask(self):
        assert_close(zt.arange(5).masked_select(zt.ones((), dtype=zt.bool)),
                     [0, 1, 2, 3, 4])


# ---------------------------------------------------------------------------
# Arithmetic: scalars, division-by-zero, promotion, broadcasting errors
# ---------------------------------------------------------------------------

class TestArithmeticEdges:
    def test_reverse_scalar_ops(self):
        t = zt.full((2,), 2.0)
        assert_close(1 + t, [3.0, 3.0])
        assert_close(5 - t, [3.0, 3.0])
        assert_close(3.0 * t, [6.0, 6.0])
        assert_close(1.0 / t, [0.5, 0.5])

    def test_div_by_zero_float(self):
        ones = zt.ones((2,))
        zeros = zt.zeros((2,))
        r = ones / zeros
        arr = r.numpy()
        assert np.all(np.isinf(arr))
        assert_close(zeros / zeros, [np.nan, np.nan])

    def test_div_by_zero_int_promotes_to_float(self):
        num = zt.ones((2,), dtype=zt.int32)
        den = zt.zeros((2,), dtype=zt.int32)
        r = num / den
        assert r.dtype == zt.float32
        assert np.all(np.isinf(r.numpy()))

    def test_type_promotion_int_float(self):
        a = zt.ones((2,), dtype=zt.int32)
        b = zt.ones((2,), dtype=zt.float32)
        assert (a + b).dtype == zt.float32

    def test_bool_add_raises(self):
        # torch also rejects add on Bool tensors (add_cpu not implemented).
        with pytest.raises(RuntimeError):
            zt.ones((2,), dtype=zt.bool) + zt.ones((2,), dtype=zt.bool)

    def test_broadcasting(self):
        a = zt.ones((3, 1))
        b = zt.ones((1, 4))
        assert (a + b).shape == (3, 4)

    def test_broadcast_mismatch_raises(self):
        with pytest.raises(RuntimeError):
            zt.ones((2, 3)) + zt.ones((4,))

    def test_inplace_dtype_cast(self):
        # torch allows inplace with a wider dtype (casts down).
        t = zt.ones((2,), dtype=zt.float32)
        t.add_(zt.ones((2,), dtype=zt.float64))
        assert_close(t, [2.0, 2.0])

    def test_add_alpha(self):
        t = zt.ones((2,))
        assert_close(t.add(t, alpha=2), [3.0, 3.0])
        assert_close(t.sub(t, alpha=2), [-1.0, -1.0])

    def test_comparison_across_dtypes(self):
        a = zt.arange(3)
        b = zt.arange(3, dtype=zt.float32)
        assert (a == b).dtype == zt.bool
        assert (a == b).numpy().all()

    def test_comparison_nan_is_false(self):
        nan = zt.full((2,), float("nan"))
        assert not (nan == nan).numpy().any()

    def test_pow(self):
        assert_close(zt.full((2,), 2.0).pow(zt.full((2,), 3.0)), [8.0, 8.0])

    def test_pow_negative_base_fractional_exponent_nan(self):
        a = zt.full((2,), -1.0)
        b = zt.full((2,), 0.5)
        assert np.all(np.isnan(a.pow(b).numpy()))

    def test_fmod_vs_remainder(self):
        # fmod matches C semantics (sign of dividend); remainder is IEEE 754
        # round-to-nearest — NOT Python/torch modulo. Both are intentional.
        a = zt.full((4,), -7.0)
        b = zt.full((4,), 3.0)
        assert_close(a.fmod(b), [-1.0, -1.0, -1.0, -1.0])
        assert_close(a.remainder(b), [-1.0, -1.0, -1.0, -1.0])

    def test_maximum_minimum(self):
        a = zt.full((3,), 1.0)
        b = zt.full((3,), 2.0)
        assert_close(a.maximum(b), [2.0, 2.0, 2.0])
        assert_close(a.minimum(b), [1.0, 1.0, 1.0])

    def test_atan2_zero_zero(self):
        assert_close(zt.zeros((1,)).atan2(zt.zeros((1,))), [0.0])

    def test_clamp_one_sided(self):
        t = zt.arange(5, dtype=zt.float32)
        assert_close(t.clamp(min=2), [2, 2, 2, 3, 4])
        assert_close(t.clamp(max=2), [0, 1, 2, 2, 2])

    def test_clamp_min_gt_max(self):
        # torch.clamp(x, min=3, max=1) clamps to max for every element.
        assert_close(zt.arange(5, dtype=zt.float32).clamp(min=3, max=1),
                     [1, 1, 1, 1, 1])

    def test_where_broadcast(self):
        cond = zt.arange(4, dtype=zt.float32).reshape(2, 2) > 1
        a = zt.zeros((1, 2))
        b = zt.ones((2, 1))
        assert zt.Tensor.where(cond, a, b).shape == (2, 2)


# ---------------------------------------------------------------------------
# Unary math: NaN/Inf domain and range edges
# ---------------------------------------------------------------------------

class TestUnaryEdges:
    def test_sqrt_negative_nan(self):
        assert np.all(np.isnan(zt.full((2,), -1.0).sqrt().numpy()))

    def test_log_zero_neg_inf(self):
        assert np.all(np.isneginf(zt.zeros((2,)).log().numpy()))

    def test_log_negative_nan(self):
        assert np.all(np.isnan(zt.full((2,), -1.0).log().numpy()))

    def test_exp_overflow_inf(self):
        assert np.all(np.isinf(zt.full((2,), 1000.0).exp().numpy()))

    def test_abs(self):
        assert_close(zt.full((2,), -5.0).abs(), [5.0, 5.0])

    def test_sign_zero(self):
        assert_close(zt.zeros((2,)).sign(), [0.0, 0.0])

    def test_floor_ceil_trunc(self):
        assert_close(zt.full((2,), 2.7).floor(), [2.0, 2.0])
        assert_close(zt.full((2,), 2.1).ceil(), [3.0, 3.0])
        assert_close(zt.full((2,), -2.7).trunc(), [-2.0, -2.0])

    def test_round_half_away(self):
        # NOTE: torch.round uses banker's rounding (round(2.5) == 2); ztensor
        # rounds half away from zero (std::round), giving 3. Intentional.
        assert_close(zt.full((2,), 2.5).round(), [3.0, 3.0])
        assert_close(zt.full((2,), 3.5).round(), [4.0, 4.0])

    def test_frac(self):
        # NOTE: torch.frac(-2.7) == -0.7; ztensor computes x - floor(x), so
        # the fractional part is always >= 0. Intentional.
        assert_close(zt.full((2,), -2.7).frac(), [0.3, 0.3], atol=1e-6)

    def test_reciprocal_and_rsqrt_zero_inf(self):
        z = zt.zeros((2,))
        assert np.all(np.isinf(z.reciprocal().numpy()))
        assert np.all(np.isinf(z.rsqrt().numpy()))

    def test_asin_acos_out_of_domain_nan(self):
        assert np.all(np.isnan(zt.full((2,), 2.0).asin().numpy()))
        assert np.all(np.isnan(zt.full((2,), 2.0).acos().numpy()))

    def test_log2_log10(self):
        assert_close(zt.full((2,), 8.0).log2(), [3.0, 3.0])
        assert_close(zt.full((2,), 100.0).log10(), [2.0, 2.0])

    def test_tanh_saturates(self):
        assert_close(zt.full((2,), 1000.0).tanh(), [1.0, 1.0])

    def test_unary_math_requires_float(self):
        with pytest.raises(RuntimeError):
            zt.full((2,), 2, dtype=zt.int32).sqrt()


# ---------------------------------------------------------------------------
# Reductions: empty sets, keepdim, ties, dim validation
# ---------------------------------------------------------------------------

class TestReductionEdges:
    def test_sum_empty_is_zero(self):
        assert zt.zeros((0,)).sum().item() == 0.0
        assert zt.zeros((0, 4)).sum().item() == 0.0

    def test_sum_empty_keepdim(self):
        assert zt.zeros((0,)).sum(0, keepdim=True).shape == (1,)

    def test_mean_empty_raises(self):
        # NOTE: torch.mean(empty) == NaN; ztensor rejects the empty set.
        with pytest.raises(RuntimeError):
            zt.zeros((0,)).mean()

    def test_max_min_empty_raise(self):
        with pytest.raises(RuntimeError):
            zt.zeros((0,)).max()
        with pytest.raises(RuntimeError):
            zt.zeros((0,)).min()

    def test_prod_empty_is_one(self):
        assert zt.zeros((0,)).prod().item() == 1.0

    def test_negative_dim(self):
        assert_close(zt.ones((2, 3)).sum(-1), [3.0, 3.0])

    def test_dim_out_of_range_raises(self):
        with pytest.raises(RuntimeError):
            zt.ones((2, 3)).sum(5)

    def test_multi_axis(self):
        assert zt.ones((2, 3, 4)).sum((0, 2)).shape == (3,)

    def test_argmax_argmin_ties_first(self):
        t = zt.full((3,), 5.0)
        assert t.argmax().item() == 0
        assert t.argmin().item() == 0

    def test_var_std_single_element(self):
        # NOTE: torch.var(ones(1)) is NaN (unbiased); ztensor returns 0.
        t = zt.ones((1,))
        assert t.var().item() == 0.0
        assert t.std().item() == 0.0

    def test_count_nonzero(self):
        assert zt.arange(5).count_nonzero().item() == 4

    def test_all_any_empty(self):
        assert zt.zeros((0,), dtype=zt.bool).all().item() is True
        assert zt.zeros((0,), dtype=zt.bool).any().item() is False

    def test_norm(self):
        t = zt.full((3,), 5.0)
        assert_close(t.norm(p=0), [3.0])  # L0 counts nonzeros
        assert_close(t.norm(p=2), [math.sqrt(75.0)])
        assert_close(t.norm(p=float("inf")), [5.0])

    def test_cumsum_cumprod(self):
        assert_close(zt.ones((5,)).cumsum(0), [1, 2, 3, 4, 5])
        assert_close(zt.arange(1, 5).cumprod(0), [1, 2, 6, 24])

    def test_cumsum_negative_dim(self):
        assert_close(zt.ones((2, 3)).cumsum(-1), [[1, 2, 3], [1, 2, 3]])

    def test_cumsum_empty(self):
        assert zt.zeros((0,)).cumsum(0).shape == (0,)

    def test_cumsum_dim_out_of_range_raises(self):
        with pytest.raises(RuntimeError):
            zt.ones((2, 3)).cumsum(5)


# ---------------------------------------------------------------------------
# Matmul: 1-D operands, empty, batch broadcast, dtype errors
# ---------------------------------------------------------------------------

class TestMatmulEdges:
    def test_vec_vec_dot(self):
        a = zt.arange(3, dtype=zt.float32)
        b = zt.arange(3, dtype=zt.float32)
        assert (a @ b).item() == 5.0

    def test_vec_mat(self):
        v = zt.arange(3, dtype=zt.float32)
        m = zt.ones((3, 2))
        assert (v @ m).shape == (2,)

    def test_mat_vec(self):
        m = zt.ones((2, 3))
        v = zt.arange(3, dtype=zt.float32)
        assert (m @ v).shape == (2,)

    def test_empty_matmul(self):
        a = zt.zeros((0, 3))
        b = zt.zeros((3, 2))
        assert (a @ b).shape == (0, 2)

    def test_mm_rejects_1d(self):
        with pytest.raises(RuntimeError):
            zt.mm(zt.arange(3), zt.ones((3, 2)))

    def test_mm_rejects_integer_dtype(self):
        with pytest.raises(RuntimeError):
            zt.mm(zt.ones((2, 3), dtype=zt.int64), zt.ones((3, 2), dtype=zt.int64))

    def test_mm_half(self):
        a = zt.ones((2, 3), dtype=zt.float16)
        b = zt.ones((3, 2), dtype=zt.float16)
        assert zt.mm(a, b).dtype == zt.float16

    def test_bmm(self):
        a = zt.ones((4, 2, 3))
        b = zt.ones((4, 3, 5))
        assert zt.bmm(a, b).shape == (4, 2, 5)

    def test_bmm_rejects_2d(self):
        with pytest.raises(RuntimeError):
            zt.bmm(zt.ones((2, 3)), zt.ones((3, 5)))

    def test_matmul_batch_broadcast(self):
        a = zt.ones((2, 1, 2, 3))
        b = zt.ones((3, 3, 5))
        assert zt.matmul(a, b).shape == (2, 3, 2, 5)

    def test_matmul_batch_mismatch_raises(self):
        with pytest.raises(RuntimeError):
            zt.matmul(zt.ones((2, 2, 3)), zt.ones((3, 3, 5)))

    def test_addmm_beta_alpha(self):
        C = zt.ones((2, 4))
        A = zt.ones((2, 3))
        B = zt.ones((3, 4))
        r = zt.addmm(C, A, B, beta=0, alpha=2)  # 0*C + 2*(A@B)
        assert_close(r, np.full((2, 4), 6.0))

    def test_addmm_shape_mismatch_raises(self):
        with pytest.raises(RuntimeError):
            zt.addmm(zt.ones((2, 2)), zt.ones((2, 3)), zt.ones((3, 4)))


# ---------------------------------------------------------------------------
# Construction / concatenation: empty inputs, dim validation
# ---------------------------------------------------------------------------

class TestConstructEdges:
    def test_cat_empty_list_raises(self):
        with pytest.raises(RuntimeError):
            zt.cat([])

    def test_cat_dim_out_of_range_raises(self):
        with pytest.raises(RuntimeError):
            zt.cat([zt.ones((2, 3))], dim=5)

    def test_cat_shape_mismatch_raises(self):
        with pytest.raises(RuntimeError):
            zt.cat([zt.ones((2, 3)), zt.ones((2, 4))], dim=0)

    def test_cat_negative_dim(self):
        a = zt.ones((2, 3))
        assert zt.cat([a, a], dim=-1).shape == (2, 6)

    def test_stack_empty_list_raises(self):
        with pytest.raises(RuntimeError):
            zt.stack([])

    def test_stack_shape_mismatch_raises(self):
        with pytest.raises(RuntimeError):
            zt.stack([zt.ones((2, 3)), zt.ones((4, 3))])

    def test_stack_dim_out_of_range_raises(self):
        with pytest.raises(RuntimeError):
            zt.stack([zt.ones((2, 3)), zt.ones((2, 3))], dim=5)

    def test_hstack_vstack_dstack(self):
        a = zt.ones((2, 2))
        b = zt.zeros((2, 2))
        assert zt.hstack([a, b]).shape == (2, 4)
        assert zt.vstack([a, b]).shape == (4, 2)
        assert zt.dstack([a, b]).shape == (2, 2, 2)
        # 1-D hstack/dstack follow torch's broadcast rules.
        assert zt.hstack([zt.ones((2,)), zt.ones((3,))]).shape == (5,)
        assert zt.dstack([zt.ones((2,)), zt.ones((2,))]).shape == (1, 2, 2)

    def test_split_zero_size_raises(self):
        with pytest.raises(RuntimeError):
            zt.split(zt.arange(6), 0)

    def test_split_uneven(self):
        parts = zt.split(zt.arange(7), 3)
        assert [p.shape for p in parts] == [(3,), (3,), (1,)]

    def test_split_negative_dim(self):
        t = zt.arange(6).reshape(3, 2)
        assert [p.shape for p in zt.split(t, 1, dim=-1)] == [(3, 1), (3, 1)]

    def test_chunk_more_chunks_than_elements(self):
        parts = zt.chunk(zt.arange(6), 10)
        assert len(parts) == 6
        assert all(p.shape == (1,) for p in parts)

    def test_chunk_zero_raises(self):
        with pytest.raises(RuntimeError):
            zt.chunk(zt.arange(6), 0)


# ---------------------------------------------------------------------------
# DLPack / numpy interop: 0-d, empty, non-contiguous, negative strides
# ---------------------------------------------------------------------------

class TestDLPackEdges:
    def test_dlpack_0d(self):
        t = zt.zeros(())
        arr = np.from_dlpack(t)
        assert arr.shape == ()
        assert arr == 0.0

    def test_dlpack_empty(self):
        arr = np.from_dlpack(zt.zeros((0, 3)))
        assert arr.shape == (0, 3)

    def test_dlpack_transpose(self):
        t = zt.arange(6, dtype=zt.float32).reshape(2, 3).transpose(0, 1)
        arr = np.from_dlpack(t)
        np.testing.assert_array_equal(arr, np.arange(6).reshape(2, 3).T)

    def test_dlpack_negative_stride(self):
        rev = zt.arange(5)[::-1]
        arr = np.from_dlpack(rev)
        np.testing.assert_array_equal(arr, [4, 3, 2, 1, 0])

    def test_numpy_non_contiguous(self):
        t = zt.arange(6).reshape(2, 3).transpose(0, 1)
        np.testing.assert_array_equal(t.numpy(), np.arange(6).reshape(2, 3).T)

    def test_dlpack_zero_copy(self):
        t = zt.arange(6, dtype=zt.float32).reshape(2, 3)
        arr = np.from_dlpack(t)
        arr[0, 0] = 42.0
        assert t[0, 0].item() == 42.0

    def test_dlpack_device_cpu(self):
        assert zt.ones((2,)).__dlpack_device__() == (1, 0)


# ---------------------------------------------------------------------------
# Misc: item/bool/len contracts on multi-element and 0-d tensors
# ---------------------------------------------------------------------------

class TestMiscEdges:
    def test_item_multi_element_raises(self):
        with pytest.raises(RuntimeError):
            zt.ones((3,)).item()

    def test_item_0d(self):
        assert zt.full((), 7.0).item() == 7.0

    def test_len_0d_raises(self):
        with pytest.raises(TypeError):
            len(zt.zeros(()))

    def test_bool_multi_element_raises(self):
        with pytest.raises(ValueError):
            bool(zt.zeros((2,)))

    def test_bool_0d(self):
        assert bool(zt.zeros(())) is False
        assert bool(zt.ones(())) is True
        assert bool(zt.full((), 5, dtype=zt.int32)) is True

    def test_numel_nbytes(self):
        t = zt.zeros((2, 3), dtype=zt.float32)
        assert t.numel() == 6
        assert t.nbytes() == 24
        assert t.element_size() == 4

    def test_to_dtype_copy(self):
        t = zt.ones((2,))
        u = t.to(zt.float64, copy=True)
        assert u.dtype == zt.float64
        assert_close(u, [1.0, 1.0])

    def test_reshape_scalar_shape(self):
        # reshape to a 0-d scalar via an empty shape.
        assert zt.arange(1).reshape(()).ndim == 0
