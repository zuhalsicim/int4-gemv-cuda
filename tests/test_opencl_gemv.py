# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""OpenCL device selection, validation, and small-shape checks.

CPU-only unit tests run with a mocked pyopencl module. The hardware check is
skipped when pyopencl is missing, no OpenCL ICD is present, or the RX 6950 XT
is not the selected device.
"""

from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from w4 import quant


class _FakeCLError(Exception):
    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


class _FakeCLLogicError(_FakeCLError):
    pass


def _make_fake_pyopencl(get_platforms: Callable[[], list[Any]]) -> types.ModuleType:
    fake_cl = types.ModuleType("pyopencl")
    fake_cl.Error = _FakeCLError  # type: ignore[attr-defined]
    fake_cl.LogicError = _FakeCLLogicError  # type: ignore[attr-defined]
    fake_cl.status_code = types.SimpleNamespace(PLATFORM_NOT_FOUND_KHR=-1001)  # type: ignore[attr-defined]
    fake_cl.device_info = types.SimpleNamespace(BOARD_NAME_AMD=0x4038)  # type: ignore[attr-defined]
    fake_cl.get_platforms = get_platforms  # type: ignore[attr-defined]
    assert fake_cl.Error is _FakeCLError
    assert fake_cl.LogicError is _FakeCLLogicError
    assert fake_cl.status_code.PLATFORM_NOT_FOUND_KHR == -1001
    return fake_cl


def _load_opencl_modules(monkeypatch: pytest.MonkeyPatch, get_platforms: Callable[[], list[Any]]) -> tuple[Any, Any]:
    fake_cl = _make_fake_pyopencl(get_platforms)
    monkeypatch.setitem(sys.modules, "pyopencl", fake_cl)
    for name in ("opencl.bench", "opencl.gemv", "opencl"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    gemv: Any = importlib.import_module("opencl.gemv")
    bench: Any = importlib.import_module("opencl.bench")
    pkg: Any = sys.modules["opencl"]
    for name, mod in (("opencl", pkg), ("opencl.gemv", gemv), ("opencl.bench", bench)):
        sys.modules.pop(name, None)
        monkeypatch.setitem(sys.modules, name, mod)
    return gemv, bench


def test_find_rx6950xt_returns_none_on_platform_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_icd() -> list[Any]:
        raise _FakeCLLogicError("clGetPlatformIDs failed: PLATFORM_NOT_FOUND_KHR", -1001)

    gemv, _bench = _load_opencl_modules(monkeypatch, _no_icd)
    assert gemv.find_rx6950xt() is None
    assert gemv.list_devices() == []


def test_find_rx6950xt_propagates_other_opencl_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def _other_error() -> list[Any]:
        raise _FakeCLLogicError("clGetPlatformIDs failed: INVALID_VALUE", -30)

    gemv, _bench = _load_opencl_modules(monkeypatch, _other_error)
    with pytest.raises(_FakeCLLogicError, match="INVALID_VALUE"):
        gemv.find_rx6950xt()


def test_find_rx6950xt_skips_devices_without_amd_board_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    class _OtherVendorDevice:
        name = "Other GPU"
        extensions = "cl_khr_fp16"
        max_compute_units = 16

        def get_info(self, _info: int) -> Any:
            raise AssertionError("BOARD_NAME_AMD must not be queried without cl_amd_device_attribute_query")

    class _RadeonDevice:
        name = "gfx1030"
        extensions = "cl_khr_fp16 cl_amd_device_attribute_query"
        max_compute_units = 40

        def get_info(self, info: int) -> str:
            assert info == 0x4038
            return "AMD Radeon RX 6950 XT\x00"

    other_device = _OtherVendorDevice()
    rx6950xt = _RadeonDevice()
    assert "cl_khr_fp16" in other_device.extensions
    assert other_device.max_compute_units == 16
    assert callable(other_device.get_info)
    assert "cl_amd_device_attribute_query" in rx6950xt.extensions
    assert rx6950xt.max_compute_units == 40
    assert callable(rx6950xt.get_info)
    platform = types.SimpleNamespace(
        name="Mixed Platform",
        get_devices=lambda: [other_device, rx6950xt],
    )

    gemv, _bench = _load_opencl_modules(monkeypatch, lambda: [platform])
    assert gemv.board_name(other_device) == ""
    assert gemv.board_name(rx6950xt) == "AMD Radeon RX 6950 XT"
    found = gemv.find_rx6950xt()
    assert found == (platform, rx6950xt)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_check_large_rejects_non_finite_outputs(monkeypatch: pytest.MonkeyPatch, bad_value: float) -> None:
    _gemv, bench = _load_opencl_modules(monkeypatch, list)

    class _FakeSession:
        def run(
            self,
            _kind: str,
            _x: np.ndarray,
            _packed: np.ndarray,
            _scales: np.ndarray,
            _group_size: int,
        ) -> np.ndarray:
            return np.full((1, 2), np.float16(bad_value), dtype=np.float16)

    def _unexpected_reference(*_args: Any, **_kwargs: Any) -> np.ndarray:
        raise AssertionError("reference_gemv should not run after non-finite output is detected")

    monkeypatch.setattr(quant, "reference_gemv", _unexpected_reference)
    x = np.ones((1, 128), dtype=np.float16)
    packed = quant.pack(np.full((2, 128), 15, dtype=np.uint8))
    scales = np.ones((2, 1), dtype=np.float16)

    with pytest.raises(AssertionError, match="non-finite"):
        bench._check_large(_FakeSession(), "fused", x, packed, scales)


def test_small_shape_opencl_matches_numpy() -> None:
    pytest.importorskip("pyopencl")
    gemv: Any = importlib.import_module("opencl.gemv")
    found = gemv.find_rx6950xt()
    if found is None:
        pytest.skip("AMD Radeon RX 6950 XT is not available")
    platform, device = found
    if gemv.board_name(device) != "AMD Radeon RX 6950 XT" or device.name == "gfx1036":
        pytest.fail("device selection did not return the RX 6950 XT")
    session = gemv.Session(platform, device)

    x = np.ones((1, 128), dtype=np.float16)
    packed = quant.pack(np.full((1, 128), 15, dtype=np.uint8))
    scales = np.ones((1, 1), dtype=np.float16)
    ref = quant.reference_gemv(x, packed, scales, 128)
    for kind in ("fused", "naive"):
        y = session.run(kind, x, packed, scales, 128)
        np.testing.assert_array_equal(y, np.full((1, 1), np.float16(896)))
        stats = quant.error_stats(y.astype(np.float64), ref)
        assert stats["max_abs_err"] == 0.0
        assert stats["rel_fro_err"] == 0.0

    report = gemv.compare_small(session)
    assert report["passed"] is True
    random_cases = [case for case in report["cases"] if str(case["label"]).startswith("random")]
    exact_cases = [case for case in report["cases"] if str(case["label"]).startswith("exact")]
    assert {case["kernel"] for case in random_cases} == {"fused", "naive"}
    assert exact_cases
    for case in random_cases:
        assert case["rel_fro_err"] <= gemv.TOL_REL_FRO
        assert case["max_abs_err_normalized"] <= gemv.TOL_MAX_NORM
    for case in exact_cases:
        assert case["exact_match"] is True
        assert case["max_abs_err"] == 0.0
