# What to check on the first GPU run

The list below is for each new GPU. All three runs are done and recorded at the end: RTX 3050 Laptop
GPU (30 Nov 2026), Colab Tesla T4 (2 Dec 2026), and NVIDIA RTX PRO 6000 Blackwell Server Edition on
Colab G4 (2 Dec 2026).

## Build

- [ ] `load_inline` builds on Colab (needs nvcc and ninja; the notebook installs ninja). Note how long it takes.
- [ ] `kernel_resources` in results.json: registers per kernel and `local_bytes`. In the CI
      compile, `w4_gemv_kernel<2>` spills 4 bytes (48 registers; nvcc 12.8 on sm_80 and sm_90,
      nvcc 13.5 on sm_90). Every other
      kernel spills nothing. Check whether batch 2 looks out of line in the sweep; if it does,
      try `#pragma unroll 1` on the chunk loop or a register hint.

## GPU facts

- [ ] `gpu.memory_clock_khz` and `gpu.bus_width_bits` are not null. If they are, the driver no
      longer reports them and the peak came from the datasheet table (`peak_bandwidth_source`).
- [ ] `gpu.peak_bandwidth_gbs` agrees with `datasheet_bandwidth_gbs` (T4 320 GB/s; H100 SXM 3350 GB/s, PCIe 2000 GB/s).
- [ ] The plain read kernel (`read_bandwidth`) gives a plausible share of peak, clearly below 100%.

## Correctness

- [ ] Every case in `correctness` has `passed: true`.
- [ ] If the fused kernel fails and the naive path passes, the bug is in the fused kernel (index
      math or nibble order). If both fail, look at the packing on the GPU first.
- [ ] Batch 3 and batch 40 pass (runtime batch below the template size; the loop over slices of 32).
- [ ] The odd shape 1001 x 384 passes (the last block has one row past N) and 8 x 128 passes.
- [ ] `quantization[0].matches_numpy` is true: torch on the GPU quantizes to the same bits as NumPy.
- [ ] The tolerances in `run_bench.py` were set before the first run. Do not loosen them to make
      a case pass; find the cause.
- [ ] On the H100, tinygemm passes. If it fails, the first suspect is the byte order of its packer
      (`q[:, ::2] << 4 | q[:, 1::2]` in `w4/torch_quant.py`).

## Timing

- [ ] `timing_mode` is `cuda_graph` everywhere and no record has a `graph_error`.
- [ ] `weight_copies` is above 1 where the weights fit in L2, and `pct_peak_bandwidth` is never
      above 100. A value above 100 means the weights came from L2.
- [ ] fp16 cuBLAS at batch 1 lands near the read kernel's bandwidth. If not, the comparison is unfair to it.
- [ ] The p10 to p90 spread is small against the median. If not, rerun with `--reps 200`.
- [ ] The fused kernel's time is flat at small batches and rises after some batch. Compare that
      batch with the predicted one in the report.
- [ ] If the fused kernel is far below the read kernel at batch 1, profile it on the H100 with
      Nsight Compute (`ncu --set full`; Colab does not allow profiler counters) before changing it.

## After the run

- [ ] Copy `results.json` to `results/t4/` (later `results/h100/`) and commit it.
- [ ] `python -m w4.report results/t4/results.json --readme README.md --tag t4`, read the tables, then
      write the sentences about them in the README from the file, nothing from memory.
- [ ] Add a CI step `python -m w4.report results/t4/results.json --readme README.md --tag t4 --check`.
- [ ] Note `wall_time_s` and replace the run time estimate below with it.

## Measured run times

Colab T4 (measured 2 Dec 2026 with `TORCH_CUDA_ARCH_LIST=7.5`): 77.9 s total in `results.json`
(about 50 s for the `load_inline` build and 28 s for the benchmark). RTX 3050 Laptop GPU (measured
30 Nov 2026 with `TORCH_CUDA_ARCH_LIST=8.6`): 69 s total including a 39 s build. NVIDIA RTX PRO 6000
Blackwell Server Edition on Colab G4 (measured 2 Dec 2026 with `TORCH_CUDA_ARCH_LIST=12.0`): 35.4 s
total including build and `tinygemm`.

## What the laptop run showed (RTX 3050 Laptop GPU, 30 Nov 2026, `results/rtx3050-laptop/`)

- Build: `load_inline` built on Windows with MSVC 14.44 and nvcc 13.0 for sm_86 in about a minute
  (52.6 s in a separate build before the run; the run itself reported "ready after 39 s").
- `w4_gemv_kernel<2>` spills 8 bytes here (48 registers), against 4 bytes in the CI compile; every
  other kernel spills nothing. Batch 2 is not out of line in the sweep: it is between batch 1 and
  batch 4 on three layers and faster than batch 1 on 8192 x 8192, where the clock changed most.
- GPU facts: memory clock 5501 MHz and bus width 128 bits from the driver, so the peak (176 GB/s)
  came from the device attributes; there is no datasheet entry for this laptop part. The plain read
  kernel reached 167 GB/s, 94.6 % of peak.
- Correctness: all 144 cases passed, including batches 3 and 40 and the shapes 1001 x 384 and
  8 x 128. torch on the GPU quantized to the same bits as NumPy. tinygemm passed on sm_86.
- Timing: every record is `cuda_graph`, no `graph_error`. Every layer is larger than three times
  the 1.5 MB L2, so `weight_copies` is 1 everywhere, and no `pct_peak_bandwidth` is above 100.
- fp16 cuBLAS at batch 1 reached 153 GB/s on 4096 x 4096, near the read kernel; on the other three
  layers its medians are far lower (67 to 82 GB/s) while its fastest repetitions reach 95 to 157 GB/s.
- The spread is not small: p10 to p90 is up to 113 % of the median. The cause is the clock, not the
  number of repetitions: in `gpu-log.csv` the SM clock moved between 307 and 1867 MHz under load,
  with power capping and thermal slowdown reported. More repetitions (`--reps 200`) would keep the
  GPU busy longer and throttle it more, so they would not help on this machine.
- The fused kernel's time rises from batch 2 or 4 on, against a prediction of batch 5 at the
  driver's 1057 MHz clock rate; with the clock moving this much, the comparison is not a test.
- At batch 1 the fused kernel's medians are 38 to 65 % of the read kernel's bandwidth, its fastest
  repetitions 93 to 102 %. Profiling with Nsight Compute is still to do, preferably on a GPU that
  holds its clock.
- Run time: 69 s in all, including the build.

## What the Colab T4 run showed (Tesla T4, 2 Dec 2026, `results/t4/`)

- Build: `load_inline` built on Linux with nvcc 13.0 (`torch 2.14.1+cu130`, driver `580.82.07`) and
  `TORCH_CUDA_ARCH_LIST=7.5` in about 50 s; `wall_time_s` for build plus benchmark was 77.9 s.
- `kernel_resources`: every kernel spilled 0 bytes (`local_bytes: 0`), using 46 to 124 registers on
  `sm_75` (`w4_gemv_kernel<2>` used 55 registers with 0 spills).
- GPU facts: memory clock 5001 MHz and bus width 256 bits from the driver gave 320.064 GB/s peak,
  matching the 320.0 GB/s datasheet value in `w4/gpus.py`. The plain read kernel reached 269 GB/s
  (84.1 % of theoretical peak).
- Correctness: all 112 cases passed (40 fused, 40 naive, 32 fp16 cuBLAS; `tinygemm` was skipped as
  expected on `sm_75` because it requires `sm_80+`), including batches 3 and 40 and shapes 1001 x 384
  and 8 x 128. `quantization[0].matches_numpy` was `true`.
- Timing: every record used `cuda_graph` with no `graph_error`. On 4096 x 4096 (8.65 MB in 4-bit,
  below 3 x 4 MB L2) `weight_copies` was 2; no `pct_peak_bandwidth` exceeded 80.85 %.
- fp16 cuBLAS at batch 1 reached 253 to 259 GB/s across all four layers (79.0 to 80.8 % of peak,
  with tight p10 to p90 spreads of 1.5 to 4.1 us), right next to the 269 GB/s read kernel.
- At batch 1 the fused 4-bit kernel reached 182 to 199 GB/s median (67.6 to 74.1 % of read kernel
  bandwidth, 2.78x to 2.99x speedup over fp16 cuBLAS), and its fastest repetitions (`time_us_min`)
  reached 225 to 259 GB/s. In `results/t4/gpu-log.csv` temperature stayed at 48 to 62 C (no thermal
  throttling) and memory clock stayed at 5000 MHz across all 20 active (`P0`) samples, while software
  power capping (`0x4`) varied the SM clock from 585 to 1590 MHz (median 1252 MHz).
- Time passed 1.2x batch 1 at batch 2 on all four layers, earlier than the 1590 MHz pure-FP32
  prediction of batch 5 because of both the power-capped SM clock and the integer bit-unpacking
  instructions per weight.

## What the Blackwell server run showed (RTX PRO 6000 Blackwell Server Edition, 2 Dec 2026, `results/rtx-pro-6000-blackwell/`)

- Build: `load_inline` built on Linux with nvcc 13.0 (`torch 2.14.1+cu130`, driver `580.82.07`) and
  `TORCH_CUDA_ARCH_LIST=12.0` (`sm_120`); `wall_time_s` for build plus benchmark (including
  `tinygemm`) was 35.4 s.
- `kernel_resources`: `w4_gemv_kernel<2>` used 48 registers and spilled 16 bytes (`local_bytes: 16`);
  every other kernel spilled 0 bytes (`34` to `157` registers). Batch 2 was completely in line in the
  sweep (`10.2`, `20.6`, `22.6`, and `28.4` us, smoothly between batch 1 and batch 4).
- GPU facts: memory clock 12481 MHz and bus width 512 bits from the driver gave 1597.568 GB/s peak;
  the plain read kernel reached 1530 GB/s (95.7 % of theoretical peak).
- Correctness: all 144 cases passed (40 fused, 32 tinygemm bf16, 40 naive, 32 fp16 cuBLAS), including
  batches 3 and 40 and shapes 1001 x 384 and 8 x 128. `quantization[0].matches_numpy` was `true`.
- Timing: every record used `cuda_graph` with no `graph_error`. With the 128 MB L2 cache,
  `weight_copies` cycled through 47 copies on 4096 x 4096, 18 on 11008 x 4096 and 4096 x 11008, and
  12 on 8192 x 8192; no `pct_peak_bandwidth` exceeded 92.52 %.
- Clock and spread: in `results/rtx-pro-6000-blackwell/gpu-log.csv` temperature stayed at 28 to 48 C
  and memory clock stayed at 12481 MHz across all 19 active (`P0`) samples (median SM clock 2295 MHz,
  max 2422 MHz). The widest p10 to p90 spread across all 96 timed records was 5.9 % of the median
  (`w4_naive` on 4096 x 11008 at batch 32); at batch 1, the fused kernel stayed within 0.0 to 0.3 us
  while all four kernels reached up to 0.68 us (`w4_naive` on 4096 x 11008).
- At batch 1 fp16 cuBLAS reached 1301 to 1435 GB/s (81.5 to 89.8 % of peak). The fused 4-bit kernel
  reached 1030 to 1289 GB/s (64.5 to 80.7 % of peak, 67.4 to 84.3 % of the read kernel, 2.91x to
  3.57x speedup over fp16 cuBLAS), matching torch's `tinygemm` (1018 to 1347 GB/s) within 1 to 15 %
  at 10x lower relative error (`2.16e-04` vs `2.14e-03`), and remained 1.28x to 1.53x faster than
  fp16 cuBLAS at batch 8.
- Time passed 1.2x batch 1 at batch 2 on 4096 x 4096 and batch 4 on the three larger shapes, against
  an upper-bound pure-FP32 prediction of batch 17 (on `sm_120`, integer bit-shift/mask nibble
  unpacking shares execution bandwidth with FP32 instructions).
