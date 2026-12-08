# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""How close to the memory-bandwidth limit does a 4-bit GEMV get on this GPU?

python run_bench.py --out results/t4               all shapes, batches 1 to 32
python run_bench.py --quick --out results/quick    two shapes, batches 1 and 8
python run_bench.py --dry-run --out dry-run-results   CPU stand-ins on tiny shapes (checks the runner in CI)

Writes OUT/results.json (layout in w4/schema.py) and prints the tables of w4/report.py.
"""

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from w4 import quant, report, roofline
from w4 import torch_quant as tq
from w4.bench import CpuTimer, CudaTimer, summarize
from w4.gpus import datasheet
from w4.ops import CpuOps, CudaOps
from w4.schema import SCHEMA_VERSION, assert_valid

ROOT = Path(__file__).resolve().parent

SHAPES = "4096x4096,11008x4096,4096x11008,8192x8192"  # N x K: out features x in features
BATCHES = "1,2,4,8,16,32"
QUICK_SHAPES = "4096x4096,4096x11008"
QUICK_BATCHES = "1,8"
DRY_SHAPES = "256x512,96x256"
DRY_BATCHES = "1,4"
# Correctness only: a batch that is not a template size, and one that needs two launches.
EXTRA_CORRECTNESS_BATCHES = [3, 40]
# Correctness only: an odd N (a block computes two rows) and the smallest K.
EDGE_SHAPES = [(1001, 384), (8, 128)]

# (relative Frobenius error, max error / max |reference|) for "passed". The output is float16
# (bfloat16 for tinygemm), and rounding it alone gives a relative error of about 3e-4 (2e-3).
TOLERANCES = {
    "w4_fused": (1e-3, 2e-3),
    "w4_naive": (1e-3, 3e-3),
    "fp16_cublas": (2e-3, 4e-3),
    "w4_torch_tinygemm": (5e-3, 1e-2),
}
REFERENCES = {
    "w4_fused": "float64, same 4-bit weights",
    "w4_naive": "float64, same 4-bit weights",
    "fp16_cublas": "float64, float16 weights",
    "w4_torch_tinygemm": "float64, same 4-bit weights, bfloat16 scales and x",
}
TIMING_KEYS = (
    "time_us_median",
    "time_us_p10",
    "time_us_p90",
    "time_us_min",
    "time_us_max",
    "reps",
    "launches_per_rep",
    "weight_copies",
    "timing_mode",
    "graph_error",
)


def parse_shapes(text: str) -> list[tuple[int, int]]:
    shapes = []
    for item in text.split(","):
        n, k = item.lower().split("x")
        shapes.append((int(n), int(k)))
    return shapes


def parse_ints(text: str) -> list[int]:
    return [int(v) for v in text.split(",") if v]


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=20, cwd=ROOT)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def software_info() -> dict[str, Any]:
    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "driver": driver.splitlines()[0] if driver else None,
        "numpy": np.__version__,
        "git_commit": _run(["git", "rev-parse", "--short", "HEAD"]),
    }


def gpu_info(ops: CpuOps | CudaOps, dry_run: bool) -> dict[str, Any]:
    if dry_run:
        return {
            "name": "cpu (dry run)",
            "compute_capability": None,
            "sm_count": None,
            "clock_khz": None,
            "memory_clock_khz": None,
            "bus_width_bits": None,
            "l2_bytes": 1 << 20,
            "peak_bandwidth_gbs": 50.0,
            "peak_bandwidth_source": "made-up value for the dry run",
            "datasheet_bandwidth_gbs": None,
            "fp32_lanes_per_sm": None,
            "fp32_peak_tflops": None,
            "fp16_tensor_peak_tflops": None,
        }
    name = torch.cuda.get_device_name(0)
    info = ops.device_info(0)
    assert info is not None
    sheet = datasheet(name)
    if info["memory_clock_khz"] and info["bus_width_bits"]:
        peak = roofline.peak_bandwidth_gbs(info["memory_clock_khz"], info["bus_width_bits"])
        source = "device attributes: 2 x memory clock x bus width"
    elif sheet:
        peak = float(sheet["bandwidth_gbs"])
        source = f"datasheet value for {sheet['match']} in w4/gpus.py"
    else:
        raise SystemExit(f"cannot tell the peak bandwidth of {name}; add it to w4/gpus.py")
    lanes = roofline.fp32_lanes_per_sm(info["cc_major"], info["cc_minor"])
    fp32 = None
    if lanes and info["sm_count"] and info["clock_khz"]:
        fp32 = roofline.fp32_peak_tflops(info["sm_count"], lanes, info["clock_khz"])
    l2 = info["l2_bytes"] or 50 * 2**20
    return {
        "name": name,
        "compute_capability": f"{info['cc_major']}.{info['cc_minor']}",
        "sm_count": info["sm_count"],
        "clock_khz": info["clock_khz"] or None,
        "memory_clock_khz": info["memory_clock_khz"] or None,
        "bus_width_bits": info["bus_width_bits"] or None,
        "max_threads_per_sm": info["max_threads_per_sm"],
        "l2_bytes": int(l2),
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "peak_bandwidth_gbs": peak,
        "peak_bandwidth_source": source,
        "datasheet_bandwidth_gbs": sheet["bandwidth_gbs"] if sheet else None,
        "fp32_lanes_per_sm": lanes,
        "fp32_peak_tflops": fp32,
        "fp16_tensor_peak_tflops": sheet["fp16_tensor_tflops"] if sheet else None,
    }


def read_bandwidth(ops: CpuOps | CudaOps, gpu: dict[str, Any]) -> dict[str, Any]:
    total = gpu["total_memory_bytes"]
    nbytes = min(1 << 30, total // 8)
    nbytes -= nbytes % 16
    blocks = gpu["sm_count"] * max(1, gpu["max_threads_per_sm"] // 256)
    s = summarize(ops.read_times(nbytes, blocks))
    gbs = nbytes / (s["time_us_median"] / 1e6) / 1e9
    return {
        "bytes": nbytes,
        "blocks": blocks,
        "threads": 256,
        "reps": s["reps"],
        "time_us_median": s["time_us_median"],
        "gbs_median": gbs,
        "gbs_best": nbytes / (s["time_us_min"] / 1e6) / 1e9,
        "pct_peak_bandwidth": 100 * gbs / gpu["peak_bandwidth_gbs"],
    }


def errors(y: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    # float64 before NumPy: bfloat16 has no NumPy scalar, and zero |ref| must match error_stats.
    y64 = y.detach().to(dtype=torch.float64).cpu().numpy()
    ref64 = ref.detach().to(dtype=torch.float64).cpu().numpy()
    return quant.error_stats(y64, ref64)


def correctness_record(kernel: str, n: int, k: int, m: int, y: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    e = errors(y, ref)
    tol_fro, tol_max = TOLERANCES[kernel]
    return {
        "kernel": kernel,
        "n": n,
        "k": k,
        "m": m,
        "reference": REFERENCES[kernel],
        **e,
        "tol_rel_fro": tol_fro,
        "tol_max_normalized": tol_max,
        "passed": bool(e["rel_fro_err"] <= tol_fro and e["max_abs_err_normalized"] <= tol_max),
    }


def perf_record(
    kernel: str,
    fmt: str,
    n: int,
    k: int,
    m: int,
    gs: int,
    timing: dict[str, Any],
    gpu: dict[str, Any],
    read_gbs: float | None,
) -> dict[str, Any]:
    t = timing["time_us_median"] / 1e6
    nbytes = roofline.min_bytes(fmt, n, k, m, gs)
    fl = roofline.flops(m, n, k)
    g = roofline.gbs(nbytes, t)
    rec: dict[str, Any] = {"kernel": kernel, "weight_format": fmt, "n": n, "k": k, "m": m, "group_size": gs}
    rec.update({key: timing[key] for key in TIMING_KEYS if key in timing})
    rec.update(
        {
            "bytes_min": nbytes,
            "gbs": g,
            "pct_peak_bandwidth": 100 * g / gpu["peak_bandwidth_gbs"],
            "pct_measured_read_bandwidth": 100 * g / read_gbs if read_gbs else None,
            "flops": fl,
            "tflops": fl / t / 1e12,
            "arithmetic_intensity": fl / nbytes,
            "bandwidth_limit_us": roofline.memory_time_s(nbytes, gpu["peak_bandwidth_gbs"]) * 1e6,
            "speedup_vs_fp16": None,
        }
    )
    return rec


class TinyGemm:
    """torch's own int4 kernel (aten._weight_int4pack_mm). On the GPU it needs compute capability 8.0+.
    In the dry run its CPU twin is used, which checks the scale and zero layout."""

    def __init__(self, on_cuda: bool) -> None:
        aten: Any = torch.ops.aten
        self.convert: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        self.mm: Callable[..., torch.Tensor]
        if on_cuda:
            self.convert = lambda _q32, q8: aten._convert_weight_to_int4pack(q8, 8)
            self.mm = aten._weight_int4pack_mm
        else:
            self.convert = lambda q32, _q8: aten._convert_weight_to_int4pack_for_cpu(q32, 8)
            self.mm = aten._weight_int4pack_mm_for_cpu

    def prepare(
        self, q: torch.Tensor, scales: torch.Tensor, gs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q32, q8, sz = tq.tinygemm_inputs(q, scales)
        packed = self.convert(q32, q8)
        n, k = q.shape
        s_bf16 = scales.to(torch.bfloat16).float().reshape(n, k // gs, 1)
        wdq = ((q.float() - quant.OFFSET).reshape(n, k // gs, gs) * s_bf16).reshape(n, k)
        return packed, sz, wdq.double()


def launchers(
    ops: CpuOps | CudaOps,
    tg: TinyGemm | None,
    gs: int,
    x: torch.Tensor,
    xb: torch.Tensor | None,
    outs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    wbuf: torch.Tensor,
    packed_c: list[torch.Tensor],
    scales_c: list[torch.Tensor],
    w16_c: list[torch.Tensor],
    tg_c: tuple[list[torch.Tensor], list[torch.Tensor]] | None,
) -> list[tuple[str, str, int, Callable[[int], None]]]:
    """(kernel, weight format, copies, fn) where fn(i) launches once on weight copy i."""
    y, y2, y3 = outs

    def fused(i: int) -> None:
        ops.gemv(x, packed_c[i], scales_c[i], gs, y)

    def naive(i: int) -> None:
        ops.dequant(packed_c[i], scales_c[i], gs, wbuf)
        torch.mm(x, wbuf.t(), out=y2)

    def fp16(i: int) -> None:
        torch.mm(x, w16_c[i].t(), out=y3)

    todo: list[tuple[str, str, int, Callable[[int], None]]] = [
        ("w4_fused", "int4", len(packed_c), fused),
        ("w4_naive", "int4", len(packed_c), naive),
        ("fp16_cublas", "fp16", len(w16_c), fp16),
    ]
    if tg_c is not None and tg is not None and xb is not None:

        def tinygemm(i: int) -> None:
            assert tg is not None and xb is not None and tg_c is not None
            tg.mm(xb, tg_c[0][i], gs, tg_c[1][i])

        todo.append(("w4_torch_tinygemm", "int4", len(tg_c[0]), tinygemm))
    return todo


def clones(t: torch.Tensor, copies: int) -> list[torch.Tensor]:
    return [t] + [t.clone() for _ in range(copies - 1)]


def run_shape(
    args: argparse.Namespace,
    ops: CpuOps | CudaOps,
    timer: CpuTimer | CudaTimer,
    gpu: dict[str, Any],
    read_gbs: float | None,
    n: int,
    k: int,
    first: bool,
    timed_batches: list[int],
    results: dict[str, Any],
    tg: TinyGemm | None,
) -> None:
    gs = args.group_size
    dev = "cuda" if ops.kind == "cuda" else "cpu"
    gen = torch.Generator(device=dev).manual_seed(args.seed * 1_000_003 + n * 31 + k)
    w16 = (torch.randn(n, k, generator=gen, device=dev) * args.weight_std).half()
    q, scales = tq.quantize(w16, gs)
    packed = tq.pack(q)
    wdq64 = tq.dequantize(q, scales, gs).double()
    w64 = w16.double()
    is_edge = (n, k) in EDGE_SHAPES

    if not is_edge:
        matches = None
        if first:
            q_np, s_np = quant.quantize(w16.cpu().numpy(), gs)
            matches = bool(
                np.array_equal(q_np, q.cpu().numpy())
                and np.array_equal(s_np.view(np.uint16), scales.cpu().numpy().view(np.uint16))
                and np.array_equal(quant.pack(q_np), packed.cpu().numpy())
            )
        mq = max(timed_batches)
        xq = torch.randn(mq, k, generator=gen, device=dev).half().double()
        yq, y16 = xq @ wdq64.t(), xq @ w64.t()
        results["quantization"].append(
            {
                "n": n,
                "k": k,
                "group_size": gs,
                "weight_rel_fro_err": (torch.linalg.vector_norm(wdq64 - w64) / torch.linalg.vector_norm(w64)).item(),
                "weight_max_abs_err": (wdq64 - w64).abs().max().item(),
                "weight_max_abs": w64.abs().max().item(),
                "output_m": mq,
                "output_rel_fro_err": (torch.linalg.vector_norm(yq - y16) / torch.linalg.vector_norm(y16)).item(),
                "matches_numpy": matches,
            }
        )
        del xq, yq, y16

    tg_state = None
    if tg is not None and not is_edge:
        try:
            tg_state = tg.prepare(q, scales, gs)
        except (RuntimeError, ValueError, TypeError) as exc:
            results["skipped"].append({"kernel": "w4_torch_tinygemm", "reason": f"{n}x{k}: {exc}"[:300]})

    l2 = gpu["l2_bytes"]
    c4 = roofline.weight_copies(roofline.weight_bytes("int4", n, k, gs), l2) if ops.kind == "cuda" else 1
    c16 = roofline.weight_copies(roofline.weight_bytes("fp16", n, k), l2) if ops.kind == "cuda" else 1
    packed_c, scales_c, w16_c, tg_c = [packed], [scales], [w16], None
    if not is_edge:
        packed_c, scales_c, w16_c = clones(packed, c4), clones(scales, c4), clones(w16, c16)
        if tg_state is not None:
            tg_c = (clones(tg_state[0], c4), clones(tg_state[1], c4))
    wbuf = torch.empty(n, k, dtype=torch.half, device=dev)

    batches = sorted(set(timed_batches) | set(EXTRA_CORRECTNESS_BATCHES)) if not is_edge else [1, 3, 32, 40]
    for m in batches:
        timed = m in timed_batches and not is_edge
        x = torch.randn(m, k, generator=gen, device=dev).half()
        x64 = x.double()
        ref_q = x64 @ wdq64.t()
        y = torch.empty(m, n, dtype=torch.half, device=dev)
        y2 = torch.empty_like(y)
        y3 = torch.empty_like(y)

        ops.gemv(x, packed, scales, gs, y)
        results["correctness"].append(correctness_record("w4_fused", n, k, m, y, ref_q))
        ops.dequant(packed, scales, gs, wbuf)
        torch.mm(x, wbuf.t(), out=y2)
        results["correctness"].append(correctness_record("w4_naive", n, k, m, y2, ref_q))
        if not is_edge:
            torch.mm(x, w16.t(), out=y3)
            results["correctness"].append(correctness_record("fp16_cublas", n, k, m, y3, x64 @ w64.t()))
        xb = None
        if tg_state is not None and tg is not None:
            xb = x.to(torch.bfloat16)
            try:
                y4 = tg.mm(xb, tg_state[0], gs, tg_state[1])
            except (RuntimeError, ValueError, TypeError) as exc:
                results["skipped"].append({"kernel": "w4_torch_tinygemm", "reason": f"{n}x{k}, m={m}: {exc}"[:300]})
                tg_state = tg_c = xb = None
            else:
                ref_tg = xb.double() @ tg_state[2].t()
                results["correctness"].append(correctness_record("w4_torch_tinygemm", n, k, m, y4, ref_tg))
                del ref_tg, y4

        if timed:
            todo = launchers(ops, tg, gs, x, xb, (y, y2, y3), wbuf, packed_c, scales_c, w16_c, tg_c)
            for kernel, fmt, copies, fn in todo:
                timing = timer.time(fn, copies)
                rec = perf_record(kernel, fmt, n, k, m, gs, timing, gpu, read_gbs)
                results["performance"].append(rec)
                print(
                    f"  {n:>5} x {k:<5} m={m:<3} {kernel:<18} {rec['time_us_median']:9.1f} us "
                    f"{rec['gbs']:8.1f} GB/s {rec['pct_peak_bandwidth']:6.1f}% of peak",
                    flush=True,
                )
        del x, x64, ref_q, y, y2, y3
    if ops.kind == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def fill_speedups(results: dict[str, Any]) -> None:
    base = {
        (r["n"], r["k"], r["m"]): r["time_us_median"] for r in results["performance"] if r["kernel"] == "fp16_cublas"
    }
    for r in results["performance"]:
        t16 = base.get((r["n"], r["k"], r["m"]))
        r["speedup_vs_fp16"] = t16 / r["time_us_median"] if t16 else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="directory for results.json")
    ap.add_argument("--shapes", help=f"N x K list, default {SHAPES}")
    ap.add_argument("--batches", help=f"default {BATCHES}")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--target-ms", type=float, default=3.0, help="GPU time per repetition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weight-std", type=float, default=0.02)
    ap.add_argument("--quick", action="store_true", help=f"shapes {QUICK_SHAPES}, batches {QUICK_BATCHES}")
    ap.add_argument("--no-tinygemm", action="store_true", help="skip torch's own int4 kernel")
    ap.add_argument("--no-edge-shapes", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="CPU stand-ins, tiny shapes, no GPU")
    ap.add_argument("--verbose-build", action="store_true")
    args = ap.parse_args(argv)

    if args.dry_run:
        shapes = parse_shapes(args.shapes or DRY_SHAPES)
        batches = parse_ints(args.batches or DRY_BATCHES)
        args.reps = min(args.reps, 3)
    else:
        if not torch.cuda.is_available():
            print("no CUDA GPU found; use --dry-run to check the runner on a CPU", file=sys.stderr)
            return 1
        shapes = parse_shapes(args.shapes or (QUICK_SHAPES if args.quick else SHAPES))
        batches = parse_ints(args.batches or (QUICK_BATCHES if args.quick else BATCHES))
    for _, k in shapes:
        quant.check_shape(k, args.group_size)

    started = time.time()
    ops: CpuOps | CudaOps
    timer: CpuTimer | CudaTimer
    if args.dry_run:
        ops, timer = CpuOps(), CpuTimer(reps=args.reps)
    else:
        print("building the CUDA extension (the first build takes a minute or two)", flush=True)
        ops = CudaOps(verbose=args.verbose_build)
        timer = CudaTimer(torch, reps=args.reps, target_ms=args.target_ms)
    print(f"ready after {time.time() - started:.0f} s", flush=True)

    gpu = gpu_info(ops, args.dry_run)
    print(f"GPU: {gpu['name']}, peak {gpu['peak_bandwidth_gbs']:.0f} GB/s ({gpu['peak_bandwidth_source']})", flush=True)
    rb = None if args.dry_run else read_bandwidth(ops, gpu)
    if rb:
        print(f"plain read kernel: {rb['gbs_median']:.0f} GB/s, {rb['pct_peak_bandwidth']:.1f}% of peak", flush=True)

    results: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run": bool(args.dry_run),
        "gpu": gpu,
        "software": software_info(),
        "config": {
            "shapes_n_x_k": [list(s) for s in shapes],
            "batches": batches,
            "extra_correctness_batches": EXTRA_CORRECTNESS_BATCHES,
            "edge_shapes": [] if args.no_edge_shapes else [list(s) for s in EDGE_SHAPES],
            "group_size": args.group_size,
            "reps": args.reps,
            "target_ms": args.target_ms,
            "seed": args.seed,
            "weight_std": args.weight_std,
            "weights": "normal(0, weight_std) in float32, rounded to float16; x normal(0, 1) in float16",
            "tolerances": {key: list(v) for key, v in TOLERANCES.items()},
        },
        "read_bandwidth": rb,
        "kernel_resources": ops.kernel_info(),
        "quantization": [],
        "correctness": [],
        "performance": [],
        "skipped": [],
    }

    tg = None
    if args.no_tinygemm:
        results["skipped"].append({"kernel": "w4_torch_tinygemm", "reason": "--no-tinygemm"})
    elif not args.dry_run and torch.cuda.get_device_capability(0) < (8, 0):
        results["skipped"].append(
            {"kernel": "w4_torch_tinygemm", "reason": "needs compute capability 8.0 or newer (bfloat16 tensor cores)"}
        )
    else:
        tg = TinyGemm(on_cuda=not args.dry_run)

    all_shapes = list(shapes) + ([] if args.no_edge_shapes else EDGE_SHAPES)
    for i, (n, k) in enumerate(all_shapes):
        print(f"layer {n} x {k}", flush=True)
        run_shape(args, ops, timer, gpu, rb["gbs_median"] if rb else None, n, k, i == 0, batches, results, tg)

    fill_speedups(results)
    results["wall_time_s"] = round(time.time() - started, 1)
    assert_valid(results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print()
    print(report.render(results, path.as_posix()))
    failed = [r for r in results["correctness"] if not r["passed"]]
    print(f"wrote {path} after {results['wall_time_s']:.0f} s; correctness: {len(failed)} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
