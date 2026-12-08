# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""OpenCL GEMV for the same 4-bit format as w4/quant.py.

The device is chosen by the OpenCL board name, never by device index. On this
machine index 0 is the one-compute-unit iGPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyopencl as cl

from w4 import quant

BOARD_NAME = "AMD Radeon RX 6950 XT"
CL_DEVICE_BOARD_NAME_AMD = 0x4038
CL_PLATFORM_NOT_FOUND_KHR = -1001
FUSED_LOCAL = 128
NAIVE_LOCAL = 64
# Same pass bar as run_bench.py for the fused CUDA kernel.
TOL_REL_FRO = 1e-3
TOL_MAX_NORM = 2e-3
_SOURCE = (Path(__file__).with_name("w4_gemv.cl")).read_text(encoding="utf-8")
BUILD_OPTIONS = "-cl-std=CL1.2"


def _has_extension(device: cl.Device, extension: str) -> bool:
    try:
        extensions = str(device.extensions).split()
    except cl.Error:
        return False
    return extension in extensions


def _is_platform_not_found(err: cl.Error) -> bool:
    not_found: Any = getattr(getattr(cl, "status_code", None), "PLATFORM_NOT_FOUND_KHR", CL_PLATFORM_NOT_FOUND_KHR)
    return bool(getattr(err, "code", None) == not_found)


def _get_platforms() -> list[cl.Platform]:
    try:
        return list(cl.get_platforms())
    except cl.Error as err:
        if _is_platform_not_found(err):
            return []
        raise


def board_name(device: cl.Device) -> str:
    if not _has_extension(device, "cl_amd_device_attribute_query"):
        return ""
    info: Any = getattr(cl.device_info, "BOARD_NAME_AMD", CL_DEVICE_BOARD_NAME_AMD)
    try:
        raw: Any = device.get_info(info)
    except cl.Error:
        return ""
    if isinstance(raw, bytes):
        raw = raw.split(b"\x00", 1)[0].decode("utf-8", "replace")
    return str(raw).replace("\x00", "").strip()


def list_devices() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for platform in _get_platforms():
        for index, device in enumerate(platform.get_devices()):
            name = board_name(device)
            found.append(
                {
                    "platform": platform.name,
                    "index": index,
                    "board_name": name,
                    "name": device.name,
                    "max_compute_units": int(device.max_compute_units),
                    "selected": name == BOARD_NAME,
                }
            )
    return found


def find_rx6950xt() -> tuple[cl.Platform, cl.Device] | None:
    """The device whose board name is exactly AMD Radeon RX 6950 XT."""
    matches: list[tuple[cl.Platform, cl.Device]] = []
    for platform in _get_platforms():
        for device in platform.get_devices():
            if board_name(device) == BOARD_NAME:
                matches.append((platform, device))
    if len(matches) != 1:
        return None
    return matches[0]


def device_facts(platform: cl.Platform, device: cl.Device) -> dict[str, Any]:
    return {
        "board_name": board_name(device),
        "name": device.name,
        "vendor": device.vendor,
        "driver_version": device.driver_version,
        "device_version": device.version.strip(),
        "opencl_c_version": device.opencl_c_version.strip(),
        "platform_name": platform.name,
        "platform_version": platform.version,
        "max_compute_units": int(device.max_compute_units),
        "max_clock_frequency_mhz": int(device.max_clock_frequency),
        "global_mem_size_bytes": int(device.global_mem_size),
        "global_mem_cache_size_bytes": int(device.global_mem_cache_size),
        "max_work_group_size": int(device.max_work_group_size),
        "cl_khr_fp16": _has_extension(device, "cl_khr_fp16"),
    }


def _prepare(
    x: np.ndarray, packed: np.ndarray, scales: np.ndarray, group_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    activations = np.ascontiguousarray(x, dtype=np.float16)
    words = np.ascontiguousarray(packed)
    group_scales = np.ascontiguousarray(scales, dtype=np.float16)
    if activations.ndim != 2 or words.ndim != 2 or group_scales.ndim != 2:
        raise ValueError("x, packed weights and scales must be 2-D")
    if words.dtype != np.int32:
        raise TypeError(f"packed weights must be int32, got {words.dtype}")
    m, k = (int(activations.shape[0]), int(activations.shape[1]))
    n, width = (int(words.shape[0]), int(words.shape[1]))
    quant.check_shape(k, group_size)
    if width != k // 8:
        raise ValueError(f"packed width {width} does not match K {k}")
    if group_scales.shape != (n, k // group_size):
        raise ValueError(f"scales shape {group_scales.shape} does not match {(n, k // group_size)}")
    if m <= 0 or n <= 0:
        raise ValueError("M and N must be positive")
    return activations, words, group_scales, m, n, k


def _grid(kind: str, m: int, n: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if kind == "fused":
        groups = (n + 1) // 2
        return (groups * FUSED_LOCAL,), (FUSED_LOCAL,)
    if kind == "naive":
        total = m * n
        padded = ((total + NAIVE_LOCAL - 1) // NAIVE_LOCAL) * NAIVE_LOCAL
        return (padded,), (NAIVE_LOCAL,)
    raise ValueError(f"unknown kernel {kind!r}")


class Session:
    def __init__(self, platform: cl.Platform, device: cl.Device) -> None:
        if board_name(device) != BOARD_NAME:
            raise RuntimeError(f"refusing device board {board_name(device)!r}")
        if device.name == "gfx1036":
            raise RuntimeError("refusing gfx1036")
        if not _has_extension(device, "cl_khr_fp16"):
            raise RuntimeError("device has no cl_khr_fp16")
        if int(device.max_work_group_size) < FUSED_LOCAL:
            raise RuntimeError("work-group size 128 is not supported")
        self.platform = platform
        self.device = device
        self.ctx = cl.Context([device])
        self.queue = cl.CommandQueue(self.ctx, device=device, properties=cl.command_queue_properties.PROFILING_ENABLE)
        program = cl.Program(self.ctx, _SOURCE)
        try:
            program.build(devices=[device], options=BUILD_OPTIONS)
        except cl.Error as exc:
            log = ""
            try:
                log = program.get_build_info(device, cl.program_build_info.LOG)
            except cl.Error:
                log = ""
            raise RuntimeError(f"OpenCL build failed:\n{log}") from exc
        self.fused = program.w4_gemv_fused
        self.naive = program.w4_gemv_naive

    def run(self, kind: str, x: np.ndarray, packed: np.ndarray, scales: np.ndarray, group_size: int) -> np.ndarray:
        activations, words, group_scales, m, n, k = _prepare(x, packed, scales, group_size)
        y, _elapsed = self._once(kind, activations, words, group_scales, m, n, k, group_size)
        return y

    def time_us(
        self,
        kind: str,
        x: np.ndarray,
        packed: np.ndarray,
        scales: np.ndarray,
        group_size: int,
        warmup: int,
        reps: int,
    ) -> np.ndarray:
        if warmup < 1 or reps < 1:
            raise ValueError("warmup and reps must be positive")
        activations, words, group_scales, m, n, k = _prepare(x, packed, scales, group_size)
        buffers = self._buffers(activations, words, group_scales, m, n)
        global_size, local_size = _grid(kind, m, n)
        for _ in range(warmup):
            self._enqueue(kind, buffers, m, n, k, group_size, global_size, local_size).wait()
        samples = np.empty(reps, dtype=np.float64)
        for i in range(reps):
            event = self._enqueue(kind, buffers, m, n, k, group_size, global_size, local_size)
            event.wait()
            samples[i] = _elapsed_us(event)
        return samples

    def _once(
        self,
        kind: str,
        activations: np.ndarray,
        words: np.ndarray,
        group_scales: np.ndarray,
        m: int,
        n: int,
        k: int,
        group_size: int,
    ) -> tuple[np.ndarray, float]:
        buffers = self._buffers(activations, words, group_scales, m, n)
        global_size, local_size = _grid(kind, m, n)
        event = self._enqueue(kind, buffers, m, n, k, group_size, global_size, local_size)
        event.wait()
        y = np.empty((m, n), dtype=np.float16)
        cl.enqueue_copy(self.queue, y, buffers[3]).wait()
        return y, _elapsed_us(event)

    def _buffers(
        self, activations: np.ndarray, words: np.ndarray, group_scales: np.ndarray, m: int, n: int
    ) -> tuple[cl.Buffer, cl.Buffer, cl.Buffer, cl.Buffer]:
        flags = cl.mem_flags
        y = np.full((m, n), np.float16(np.nan), dtype=np.float16)
        return (
            cl.Buffer(self.ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=activations),
            cl.Buffer(self.ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=words),
            cl.Buffer(self.ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=group_scales),
            cl.Buffer(self.ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=y),
        )

    def _enqueue(
        self,
        kind: str,
        buffers: tuple[cl.Buffer, cl.Buffer, cl.Buffer, cl.Buffer],
        m: int,
        n: int,
        k: int,
        group_size: int,
        global_size: tuple[int, ...],
        local_size: tuple[int, ...],
    ) -> cl.Event:
        if kind == "fused":
            kernel = self.fused
        elif kind == "naive":
            kernel = self.naive
        else:
            raise ValueError(f"unknown kernel {kind!r}")
        return kernel(
            self.queue,
            global_size,
            local_size,
            buffers[0],
            buffers[1],
            buffers[2],
            buffers[3],
            np.int32(m),
            np.int32(n),
            np.int32(k),
            np.int32(group_size),
        )


def _elapsed_us(event: cl.Event) -> float:
    start = int(event.profile.start)
    end = int(event.profile.end)
    if end <= start:
        raise RuntimeError(f"OpenCL profiling timestamp was not usable: start={start} end={end}")
    return (end - start) / 1e3


def _finite_stats(kind: str, label: str, y: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    if not np.isfinite(y.astype(np.float64)).all():
        raise AssertionError(f"{kind} {label} produced a non-finite value")
    if not np.any(ref):
        if not np.array_equal(y, np.zeros(y.shape, dtype=np.float16)):
            raise AssertionError(f"{kind} {label} expected zeros, got {y.ravel()[:4]}")
        stats = {
            "max_abs_err": 0.0,
            "max_abs_ref": 0.0,
            "max_abs_err_normalized": 0.0,
            "rel_fro_err": 0.0,
        }
    else:
        stats = quant.error_stats(y.astype(np.float64), ref)
        if stats["rel_fro_err"] > TOL_REL_FRO or stats["max_abs_err_normalized"] > TOL_MAX_NORM:
            raise AssertionError(f"{kind} {label} {stats} y={y.ravel()[:4]} ref={ref.ravel()[:4]}")
    return {"kernel": kind, "label": label, "passed": True, **stats}


def _check_pair(
    session: Session,
    label: str,
    x: np.ndarray,
    packed: np.ndarray,
    scales: np.ndarray,
    group_size: int,
    exact: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    ref = quant.reference_gemv(x, packed, scales, group_size)
    cases: list[dict[str, Any]] = []
    for kind in ("fused", "naive"):
        y = session.run(kind, x, packed, scales, group_size)
        if exact is not None and not np.array_equal(y, exact):
            raise AssertionError(f"{kind} {label} expected {exact.ravel()[:4]}, got {y.ravel()[:4]}")
        case = _finite_stats(kind, label, y, ref)
        case.update(
            {
                "m": int(x.shape[0]),
                "n": int(packed.shape[0]),
                "k": int(x.shape[1]),
                "group_size": group_size,
                "exact_match": exact is not None,
            }
        )
        cases.append(case)
    return cases


def _constant_problem(
    n: int, k: int, m: int, q_value: int, scale: float, x_value: float, group_size: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q = np.full((n, k), q_value, dtype=np.uint8)
    scales = np.full((n, k // group_size), np.float16(scale), dtype=np.float16)
    x = np.full((m, k), np.float16(x_value), dtype=np.float16)
    return x, quant.pack(q), scales


def _random_problem(n: int, k: int, m: int, group_size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = (rng.standard_normal((n, k), dtype=np.float32) * np.float32(0.02)).astype(np.float16)
    x = rng.standard_normal((m, k), dtype=np.float32).astype(np.float16)
    q, scales = quant.quantize(weights, group_size)
    return x, quant.pack(q), scales


def compare_small(session: Session) -> dict[str, Any]:
    """Small shapes, both kernels, against w4.quant.reference_gemv. Raises if they disagree."""
    cases: list[dict[str, Any]] = []
    x, packed, scales = _constant_problem(1, 128, 1, 15, 1.0, 1.0)
    exact = np.full((1, 1), np.float16(7 * 128), dtype=np.float16)
    cases.extend(_check_pair(session, "exact-ones", x, packed, scales, 128, exact))

    x = np.zeros((1, 128), dtype=np.float16)
    x[0, ::2] = np.float16(1)
    packed_ones = quant.pack(np.full((1, 128), 15, dtype=np.uint8))
    scales_one = np.ones((1, 1), dtype=np.float16)
    exact = np.full((1, 1), np.float16(7 * 64), dtype=np.float16)
    cases.extend(_check_pair(session, "exact-alternating-x", x, packed_ones, scales_one, 128, exact))

    x, packed, scales = _constant_problem(2, 128, 1, 15, 0.0, 1.0)
    cases.extend(_check_pair(session, "exact-zero-scale", x, packed, scales, 128, np.zeros((1, 2), np.float16)))

    x, packed, scales = _random_problem(32, 512, 1, 128, seed=0)
    cases.extend(_check_pair(session, "random-32x512-m1", x, packed, scales, 128))

    x, packed, scales = _random_problem(7, 256, 2, 128, seed=1)
    cases.extend(_check_pair(session, "random-7x256-m2", x, packed, scales, 128))

    return {
        "passed": True,
        "tolerances": {"rel_fro": TOL_REL_FRO, "max_abs_err_normalized": TOL_MAX_NORM},
        "reference": "w4.quant.reference_gemv (float64)",
        "cases": cases,
    }
