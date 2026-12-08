# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The CUDA source cannot run here, but it can be checked against the Python side."""

import re
from pathlib import Path

from w4 import ops, quant

KERNELS = (ops.CSRC / "kernels.cuh").read_text(encoding="utf-8")
OPENCL = (Path(__file__).resolve().parents[1] / "opencl" / "w4_gemv.cl").read_text(encoding="utf-8")
BINDING_CU = (ops.CSRC / "binding.cu").read_text(encoding="utf-8")
BINDING_CPP = (ops.CSRC / "binding.cpp").read_text(encoding="utf-8")


def constant(name: str) -> int:
    match = re.search(rf"constexpr int {name} = (\d+);", KERNELS)
    assert match, name
    return int(match.group(1))


def test_kernel_constants_match_the_reference() -> None:
    assert constant("kChunk") == quant.CHUNK
    assert constant("kWarp") == quant.WARP
    assert constant("kFusedThreads") == quant.FUSED_THREADS
    assert constant("kWordsPerChunk") * 8 == quant.CHUNK
    assert constant("kMaxBatch") == max(ops.BATCH_TEMPLATES)


def test_magic_constants() -> None:
    # 0x4B000000 is 2^23 as a float; 8388616 = 2^23 + 8
    assert "0x4B000000u" in KERNELS
    assert "8388616.0f" in KERNELS
    assert "8388616.0f" in OPENCL
    assert 2**23 + quant.OFFSET == 8388616


def test_every_batch_template_is_dispatched() -> None:
    for m in ops.BATCH_TEMPLATES:
        assert f"w4_gemv_kernel<{m}><<<" in KERNELS
        assert f"w4::w4_gemv_kernel<{m}>" in BINDING_CU


def test_every_bound_function_is_declared_and_defined() -> None:
    for name in ops.FUNCTIONS:
        assert re.search(rf"\b{name}\(", BINDING_CPP), name
        assert re.search(rf"^(void|std::vector<int64_t>) {name}\(", BINDING_CU, re.M), name


def test_declarations_match_definitions() -> None:
    for line in BINDING_CPP.splitlines():
        if line.endswith(");") and "(" in line:
            assert line[:-1] + " {" in BINDING_CU, line


def test_kernel_info_lists_every_kernel() -> None:
    assert BINDING_CU.count("w4::kernel_attributes(") == len(ops.KERNEL_NAMES)


def test_sources_join_into_one_unit() -> None:
    _cpp, cuda, functions = ops.extension_sources()
    assert functions == ops.FUNCTIONS
    assert cuda.index("namespace w4 {") < cuda.index("void w4_gemv(")
    assert '#include "kernels.cuh"' not in cuda
    assert len(ops.source_hash()) == 12
