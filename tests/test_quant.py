# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import numpy as np
import pytest

from w4 import quant


def random_w(n: int, k: int, seed: int = 0, std: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, k), dtype=np.float32) * std).astype(np.float16)


@pytest.mark.parametrize("shape", [(1, 8), (3, 64), (16, 256), (7, 1024)])
def test_pack_unpack_round_trip(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(1)
    q = rng.integers(0, 16, size=shape, dtype=np.uint8)
    packed = quant.pack(q)
    assert packed.dtype == np.int32
    assert packed.shape == (shape[0], shape[1] // 8)
    np.testing.assert_array_equal(quant.unpack(packed), q)


def test_zero_point_pack_unpack_round_trip() -> None:
    # One 4-bit zero point per group, packed with the same nibble order as the weights.
    # The weight words stay the symmetric layout. The GPU kernels do not read the zero point.
    rng = np.random.default_rng(22)
    n, k, g = 4, 11008, 128  # 86 groups, not a multiple of 8, so packing pads
    groups = k // g
    assert groups % 8 != 0
    q = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    zp = rng.integers(0, 16, size=(n, groups), dtype=np.uint8)
    zp[0, 0] = np.uint8(0)
    zp[0, -1] = np.uint8(15)
    packed_q, packed_z = quant.pack(q, zp)
    np.testing.assert_array_equal(packed_q, quant.pack(q))
    q2, zp2 = quant.unpack(packed_q, packed_z, groups)
    np.testing.assert_array_equal(q2, q)
    np.testing.assert_array_equal(zp2, zp)

    q8 = np.zeros((2, 8), dtype=np.uint8)
    zp8 = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]], dtype=np.uint8)
    _, words = quant.pack(q8, zp8)
    assert words.view(np.uint32)[0, 0] == 0x76543210
    assert words.view(np.uint32)[1, 0] == 0xFEDCBA98
    _, zp8_out = quant.unpack(quant.pack(q8), words, 8)
    np.testing.assert_array_equal(zp8_out, zp8)


def test_cpu_pack_unpack_exact_at_timed_group_and_one_other() -> None:
    # 128 is the group size of the published kernels. 64 packs and unpacks exactly
    # on the CPU and is not written into the Blackwell or T4 timing tables.
    assert quant.TIMED_GROUP_SIZE == 128
    assert quant.CHECKED_GROUP_SIZES == (128, 64)
    rng = np.random.default_rng(21)
    for g in quant.CHECKED_GROUP_SIZES:
        n, groups = 4, 3
        k = groups * g
        s = np.float16(2.0**-7)
        codes = rng.integers(-7, 8, size=(n, k))
        codes[:, ::g] = 7  # every group reaches 7 * s, so its scale is s
        w = (codes * np.float32(s)).astype(np.float16)
        q, scales = quant.quantize(w, g)
        assert scales.shape == (n, groups)
        assert np.all(scales == s)
        np.testing.assert_array_equal(q.astype(int) - 8, codes)
        unpacked = quant.unpack(quant.pack(q))
        np.testing.assert_array_equal(unpacked, q)
        exact = (unpacked.astype(np.float64) - 8) * np.repeat(scales.astype(np.float64), g, axis=1)
        np.testing.assert_array_equal(quant.dequantize(unpacked, scales, g).astype(np.float64), exact)


def test_nibble_order() -> None:
    # column 8 * j + i sits in bits 4 * i .. 4 * i + 3 of word j
    q = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 15, 0, 0, 0, 0, 0, 0, 9]], dtype=np.uint8)
    words = quant.pack(q).view(np.uint32)
    assert words[0, 0] == 0x87654321
    assert words[0, 1] == 0x9000000F


def test_pack_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        quant.pack(np.full((1, 8), 16, dtype=np.uint8))
    with pytest.raises(ValueError):
        quant.pack(np.zeros((1, 12), dtype=np.uint8))
    with pytest.raises(TypeError):
        quant.pack(np.zeros((1, 8), dtype=np.int32))
    with pytest.raises(TypeError):
        quant.pack(np.zeros((8,), dtype=np.uint8))


def test_zero_point_pack_rejects_bad_input() -> None:
    q = np.zeros((2, 16), dtype=np.uint8)
    with pytest.raises(ValueError, match="4-bit values"):
        quant.pack(q, np.full((2, 3), 16, dtype=np.uint8))
    with pytest.raises(TypeError, match="2-D uint8"):
        quant.pack(q, np.zeros((2, 3), dtype=np.int32))
    with pytest.raises(TypeError, match="2-D uint8"):
        quant.pack(q, np.zeros((2, 3), dtype=np.float16))
    with pytest.raises(TypeError, match="2-D uint8"):
        quant.pack(q, np.zeros((3,), dtype=np.uint8))
    with pytest.raises(TypeError, match="2-D uint8"):
        quant.pack(q, np.zeros((2, 1, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="rows"):
        quant.pack(q, np.zeros((3, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="rows"):
        quant.pack(q, np.zeros((1, 2), dtype=np.uint8))


def test_zero_point_unpack_rejects_bad_input() -> None:
    q = np.zeros((2, 16), dtype=np.uint8)
    zp = np.zeros((2, 3), dtype=np.uint8)
    packed_q, packed_z = quant.pack(q, zp)

    with pytest.raises(ValueError, match="both packed_zero_points and zero_groups"):
        quant.unpack(packed_q, packed_z)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="both packed_zero_points and zero_groups"):
        quant.unpack(packed_q, packed_z, None)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="both packed_zero_points and zero_groups"):
        quant.unpack(packed_q, zero_groups=3)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="both packed_zero_points and zero_groups"):
        quant.unpack(packed_q, None, 0)  # type: ignore[call-overload]

    with pytest.raises(ValueError, match="non-negative"):
        quant.unpack(packed_q, packed_z, -1)

    # One packed word holds 8 nibbles, so 8 fits and 9 exceeds the packed width.
    _, zp_full = quant.unpack(packed_q, packed_z, 8)
    assert zp_full.shape == (2, 8)
    with pytest.raises(ValueError, match="wider than the packed zero points"):
        quant.unpack(packed_q, packed_z, 9)

    # Zero groups round-trip as an empty (N, 0) array and still reject positive counts.
    packed_q_empty, packed_z_empty = quant.pack(q, np.zeros((2, 0), dtype=np.uint8))
    assert packed_z_empty.shape == (2, 0)
    _, zp_empty = quant.unpack(packed_q_empty, packed_z_empty, 0)
    assert zp_empty.shape == (2, 0)
    assert zp_empty.dtype == np.uint8
    with pytest.raises(ValueError, match="wider than the packed zero points"):
        quant.unpack(packed_q_empty, packed_z_empty, 1)


def test_group_scales_are_absmax_over_7_per_group() -> None:
    w = random_w(4, 512, seed=2)
    q, scales = quant.quantize(w, 128)
    assert scales.dtype == np.float16
    assert scales.shape == (4, 4)
    absmax = np.abs(w.astype(np.float32)).reshape(4, 4, 128).max(axis=-1)
    np.testing.assert_array_equal(scales, (absmax / np.float32(7)).astype(np.float16))
    assert q.min() >= 0 and q.max() <= 15


def test_an_outlier_changes_only_its_own_group() -> None:
    w = random_w(2, 384, seed=3)
    _, before = quant.quantize(w, 128)
    w2 = w.copy()
    w2[1, 200] = np.float16(1.0)  # group 1 of row 1
    _, after = quant.quantize(w2, 128)
    changed = before != after
    assert changed[1, 1]
    assert changed.sum() == 1
    assert after[1, 1] == (np.float32(1.0) / np.float32(7)).astype(np.float16)


def test_dequantize_error_is_at_most_half_a_step() -> None:
    w = random_w(8, 1024, seed=4)
    q, scales = quant.quantize(w, 128)
    wdq = quant.dequantize(q, scales, 128)
    step = np.repeat(scales.astype(np.float32), 128, axis=1)
    err = np.abs(wdq - w.astype(np.float32))
    # half a step, plus the float16 rounding of the scale stretched over up to 7.5 steps
    assert np.all(err <= 0.5 * step + 7.5 * step * 2.0**-11 + 1e-12)


def test_dequantize_is_exact_in_float32() -> None:
    w = random_w(8, 256, seed=5)
    q, scales = quant.quantize(w, 128)
    exact = (q.astype(np.float64) - 8) * np.repeat(scales.astype(np.float64), 128, axis=1)
    np.testing.assert_array_equal(quant.dequantize(q, scales, 128).astype(np.float64), exact)


def test_zero_group_gives_zero_weights() -> None:
    w = random_w(2, 256, seed=6)
    w[0, :128] = 0
    q, scales = quant.quantize(w, 128)
    assert scales[0, 0] == 0
    assert np.all(q[0, :128] == 8)
    assert np.all(quant.dequantize(q, scales, 128)[0, :128] == 0)


def test_round_trip_of_representable_weights_is_exact() -> None:
    rng = np.random.default_rng(7)
    s = np.float16(2.0**-7)
    qs = rng.integers(-7, 8, size=(4, 256))
    qs[:, ::128] = 7  # every group reaches 7 * s, so its scale is s
    w = (qs * np.float32(s)).astype(np.float16)
    q, scales = quant.quantize(w, 128)
    assert np.all(scales == s)
    np.testing.assert_array_equal(q.astype(int) - 8, qs)


def test_gaussian_quantization_error_is_in_the_expected_range() -> None:
    # absmax of 128 normal values is about 2.9 sigma, so a step is about 0.41 sigma and the
    # rounding error about 0.12 sigma.
    w = random_w(64, 4096, seed=8)
    q, scales = quant.quantize(w, 128)
    wdq = quant.dequantize(q, scales, 128)
    wf = w.astype(np.float64)
    rel = np.linalg.norm(wdq - wf) / np.linalg.norm(wf)
    assert 0.10 < rel < 0.13


def test_check_shape() -> None:
    with pytest.raises(ValueError):
        quant.check_shape(256, 48)
    with pytest.raises(ValueError):
        quant.check_shape(200, 128)
    quant.check_shape(11008, 128)


def test_reference_gemv_equals_explicit_loops() -> None:
    rng = np.random.default_rng(9)
    n, k, m = 5, 256, 3
    w = random_w(n, k, seed=10)
    q, scales = quant.quantize(w, 128)
    packed = quant.pack(q)
    x = rng.standard_normal((m, k)).astype(np.float16)
    ref = quant.reference_gemv(x, packed, scales, 128)
    q2 = quant.unpack(packed)
    for i in range(m):
        for j in range(n):
            total = 0.0
            for kk in range(k):
                total += float(x[i, kk]) * (int(q2[j, kk]) - 8) * float(scales[j, kk // 128])
            assert ref[i, j] == pytest.approx(total, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize(("n", "k", "m", "g"), [(6, 256, 1, 128), (4, 512, 5, 64), (3, 8192, 2, 128)])
def test_kernel_order_matches_reference(n: int, k: int, m: int, g: int) -> None:
    # 8192 = 2 x 128 threads x 32 weights, so every thread handles two chunks
    rng = np.random.default_rng(11)
    w = random_w(n, k, seed=12)
    q, scales = quant.quantize(w, g)
    packed = quant.pack(q)
    x = rng.standard_normal((m, k)).astype(np.float16)
    ref = quant.reference_gemv(x, packed, scales, g)
    y = quant.kernel_order_gemv(x, packed, scales, g)
    e = quant.error_stats(y, ref)
    assert e["rel_fro_err"] < 1e-6
    # after rounding to float16, as the kernel does, the error is the float16 rounding
    e16 = quant.error_stats(y.astype(np.float16), ref)
    assert e16["rel_fro_err"] < 1e-3


def test_kernel_order_covers_every_column_once() -> None:
    # a one-hot x picks one column of W; the result must be exactly that column
    n, k = 4, 1024
    w = random_w(n, k, seed=13)
    q, scales = quant.quantize(w, 128)
    packed = quant.pack(q)
    wdq = quant.dequantize(q, scales, 128)
    for col in (0, 7, 8, 31, 32, 511, 1023):
        x = np.zeros((1, k), np.float16)
        x[0, col] = 1
        y = quant.kernel_order_gemv(x, packed, scales, 128)
        np.testing.assert_array_equal(y[0], wdq[:, col])


def test_naive_fp16_dequant_is_within_half_an_ulp() -> None:
    w = random_w(8, 512, seed=14)
    q, scales = quant.quantize(w, 128)
    exact = quant.dequantize(q, scales, 128)
    w16 = quant.dequantize_fp16(q, scales, 128)
    assert w16.dtype == np.float16
    ulp = np.spacing(np.abs(w16).astype(np.float16)).astype(np.float32)
    assert np.all(np.abs(w16.astype(np.float32) - exact) <= 0.5 * ulp + 1e-12)


def test_error_stats_zero_reference_is_infinite() -> None:
    ref = np.zeros((1, 2))
    y = np.ones((1, 2))
    stats = quant.error_stats(y, ref)
    assert stats["max_abs_err"] == 1.0
    assert stats["max_abs_err_normalized"] == float("inf")
    assert stats["rel_fro_err"] == float("inf")


def test_error_stats() -> None:
    ref = np.array([[3.0, -4.0]])
    y = np.array([[3.0, -3.0]])
    e = quant.error_stats(y, ref)
    assert e["max_abs_err"] == 1.0
    assert e["max_abs_err_normalized"] == 0.25
    assert e["rel_fro_err"] == pytest.approx(0.2)
