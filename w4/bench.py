# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Timing.

On the GPU: warm-up, then an estimate of one launch, then a CUDA graph of L launches that cycle
through C copies of the weight (C copies are at least three times the L2 cache, so each launch
reads its weight from DRAM, as it would in a model). Each repetition replays the graph between
two CUDA events and gives the mean time of one launch. The statistics are over repetitions.
If graph capture fails, the L launches are queued directly between the events instead.
"""

import math
import statistics
import time
from collections.abc import Callable
from typing import Any


def summarize(seconds: list[float]) -> dict[str, Any]:
    s = sorted(seconds)
    n = len(s)
    if n == 0:
        raise ValueError("no timings")

    def pct(p: float) -> float:
        # linear interpolation between closest ranks
        pos = (n - 1) * p
        lo = math.floor(pos)
        hi = min(lo + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)

    us = 1e6
    return {
        "time_us_median": statistics.median(s) * us,
        "time_us_p10": pct(0.10) * us,
        "time_us_p90": pct(0.90) * us,
        "time_us_min": s[0] * us,
        "time_us_max": s[-1] * us,
        "reps": n,
    }


def launches_per_rep(t_est_s: float, copies: int, target_s: float, max_launches: int) -> int:
    """Enough launches for about target_s per repetition, at least one per copy, a multiple of copies."""
    want = max(copies, math.ceil(target_s / max(t_est_s, 1e-9)))
    want = min(want, max(max_launches, copies))
    return math.ceil(want / copies) * copies


class CudaTimer:
    def __init__(
        self, torch: Any, reps: int = 50, target_ms: float = 3.0, warmup: int = 5, max_launches: int = 2000
    ) -> None:
        self.torch = torch
        self.reps = reps
        self.target_s = target_ms / 1e3
        self.warmup = warmup
        self.max_launches = max_launches
        self.last_graph_error: str | None = None

    def _events(self) -> tuple[Any, Any]:
        cuda = self.torch.cuda
        return cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)

    def _graph(self, fn: Callable[[int], Any], copies: int, launches: int) -> Any:
        torch = self.torch
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for i in range(3):
                    fn(i % copies)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(launches):
                    fn(i % copies)
            graph.replay()
            torch.cuda.synchronize()
            return graph
        except (RuntimeError, ValueError, TypeError) as exc:
            torch.cuda.synchronize()
            self.last_graph_error = f"{type(exc).__name__}: {exc}"[:300]
            return None

    def time(self, fn: Callable[[int], Any], copies: int) -> dict[str, Any]:
        """fn(i) launches the operation once on weight copy i."""
        torch = self.torch
        for i in range(max(self.warmup, copies)):
            fn(i % copies)
        torch.cuda.synchronize()

        start, end = self._events()
        n_est = max(10, copies)
        start.record()
        for i in range(n_est):
            fn(i % copies)
        end.record()
        end.synchronize()
        t_est = start.elapsed_time(end) / 1e3 / n_est
        launches = launches_per_rep(t_est, copies, self.target_s, self.max_launches)

        self.last_graph_error = None
        graph = self._graph(fn, copies, launches)
        if graph is not None:
            run, mode = graph.replay, "cuda_graph"
        else:

            def _eager_run() -> None:
                for i in range(launches):
                    fn(i % copies)

            run = _eager_run
            mode = "eager"
            run()
            torch.cuda.synchronize()

        times = []
        for _ in range(self.reps):
            start.record()
            run()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 1e3 / launches)
        del graph
        out = summarize(times)
        out.update({"launches_per_rep": launches, "weight_copies": copies, "timing_mode": mode})
        if self.last_graph_error:
            out["graph_error"] = self.last_graph_error
        return out


class CpuTimer:
    """perf_counter timing for the dry run. These numbers mean nothing about any GPU."""

    def __init__(self, reps: int = 3) -> None:
        self.reps = reps

    def time(self, fn: Callable[[int], Any], copies: int) -> dict[str, Any]:
        fn(0)
        times = []
        for r in range(self.reps):
            t0 = time.perf_counter()
            fn(r % copies)
            times.append(time.perf_counter() - t0)
        out = summarize(times)
        out.update({"launches_per_rep": 1, "weight_copies": copies, "timing_mode": "cpu_perf_counter"})
        return out
