# int4-gemv-cuda

[![ci](https://github.com/zuhalsicim/int4-gemv-cuda/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/int4-gemv-cuda/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%20%7C%20sm__86%20%7C%20sm__120-76B900)](src/)
[![HF Space](https://img.shields.io/badge/Hugging%20Face-GPU%20Inference%20Lab-yellow)](https://huggingface.co/spaces/ZuhalSicim/gpu-inference-lab)

**Interactive Roofline Lab:** [GPU Inference Lab](https://huggingface.co/spaces/ZuhalSicim/gpu-inference-lab) · **Technical Write-up:** [Hugging Face Blog](https://huggingface.co/blog/ZuhalSicim/speculative-decoding-under-load-a100) · **Project page & proof:** [zuhalsicimkaradavut.com/projects/int4-gemv-cuda](https://zuhalsicimkaradavut.com/projects/int4-gemv-cuda/) · **Author:** [Zuhal Karadavut (@zuhalsicim)](https://zuhalsicimkaradavut.com)

**Key results (hand-written fused W4A16 CUDA GEMV, group size 128, 128-bit coalesced loads, 0 register spills on every fused kernel except batch-2 `w4_gemv_kernel<2>` with 4 B on CI `sm_80`/`sm_90` under `nvcc 12.8`/`13.5`, 8 B on RTX 3050, and 16 B on Blackwell, cold-L2 CUDA graphs):**
- **RTX PRO 6000 Blackwell (`sm_120`, `1,530 GB/s` plain-read ceiling):** **`1,030` to `1,289 GB/s`** at batch 1 across 7B and 70B shapes (**`2.91x` to `3.57x`** faster than `fp16` cuBLAS). **`3.57x`** is the fused kernel at batch 1 on `8192 x 8192`. It stays ahead through **batch 8** before Tensor-Core fp16 cuBLAS overtakes at larger batch (batch 16).
- **Accuracy vs PyTorch `tinygemm`:** matches `bfloat16` `tinygemm` (`1,018` to `1,347 GB/s`) with **`10x` lower worst-case relative error** against `float64` (`2.16e-04` vs `2.14e-03`, `144/144` checks passed).
- **Why fusion matters:** unfused dequantize-to-`fp16` + cuBLAS collapses to **`215 GB/s` (`0.60x`)**.
- **Tesla T4 (`sm_75`, `269 GB/s` plain read):** **`182` to `199 GB/s`** median (**`2.78x` to `2.99x`** over `fp16` cuBLAS, peaking at `259 GB/s` before 70 W power throttling), ahead through batch 4.

![Fused 4-Bit CUDA GEMV on RTX PRO 6000 Blackwell and Tesla T4](https://huggingface.co/datasets/ZuhalSicim/spec-decode-under-load/resolve/main/assets/viral_chart_blackwell_int4.png)

How close to the memory-bandwidth limit can a CUDA kernel I write myself get for LLM decode with
4-bit weights?

When a language model generates one token for one user, every weight of a layer is read once and
used for one multiply and one add. The GPU spends its time waiting for memory, not computing. So
the speed limit of decode is the memory bandwidth, and 4-bit weights help because they are fewer
bytes. In [sql-under-compression](https://github.com/zuhalsicim/sql-under-compression) I measured
what 4-bit costs in accuracy (3.2 points on Spider for q4_k_m). This repository looks at the other
side, what 4-bit buys in speed, at the level of one kernel.

The kernel reads 4-bit weights with group-wise float16 scales, unpacks them in registers and
multiplies in float32. I compare it with the obvious way (dequantize to float16, then cuBLAS) and
with plain float16 cuBLAS, on the layer shapes of 7B and 70B class models, for batch sizes 1 to 32.
Every result is checked against a float64 reference.

## Results

The tables below are written by `python -m w4.report` from the result files. Three GPUs across
three NVIDIA generations have been measured with the default settings of `run_bench.py` (all four
shapes, batches 1 to 32, 50 repetitions of about 3 ms each):

1. **NVIDIA RTX PRO 6000 Blackwell Server Edition** (Colab G4, 2 Dec 2026): Blackwell `sm_120`,
   188 SMs, 96 GB GDDR7 ECC, 128 MB L2, 1598 GB/s peak from the driver's memory clock and bus width,
   driver 580.82.07, torch 2.14.1+cu130 with CUDA 13.0 on Linux. At batch 1 the fused 4-bit kernel
   reaches 1030 to 1289 GB/s (2.91x to 3.57x faster than fp16 cuBLAS at 1301 to 1435 GB/s, against a
   1530 GB/s plain read ceiling; 3.57x is the fused kernel at batch 1 on 8192 x 8192), matches torch's
   own `tinygemm` (`sm_80+`, 1018 to 1347 GB/s) with 10x lower numerical error, and stays ahead of
   fp16 cuBLAS through batch 8 (1.28x to 1.53x). Tensor-Core fp16 cuBLAS overtakes it at larger batch.
2. **Colab Tesla T4** (2 Dec 2026): Turing `sm_75`, 40 SMs, 16 GB GDDR6, 4 MB L2, 320 GB/s peak,
   driver 580.82.07, torch 2.14.1+cu130 with CUDA 13.0 on Linux. At batch 1 the fused 4-bit kernel
   reaches 182 to 199 GB/s median (2.78x to 2.99x faster than fp16 cuBLAS, which reaches 253 to
   259 GB/s against a 269 GB/s plain read ceiling) and 225 to 259 GB/s on its fastest repetitions
   before board power capping steps the SM clock down.
3. **RTX 3050 Laptop GPU** (30 Nov 2026): Ampere `sm_86`, 16 SMs, 4 GB GDDR6, 1.5 MB L2, 176 GB/s
   peak, driver 621.40, torch 2.12.0+cu130 with CUDA 13.0 on Windows 11.

Every kernel passed every correctness case across all four GPUs (the three NVIDIA CUDA runs above plus the AMD Radeon RX 6950 XT OpenCL run below).

### RTX 3050 Laptop GPU (a laptop GPU result)

The laptop GPU did not hold its clock. In the once-a-second log of the run
(`results/rtx3050-laptop/gpu-log.csv`) it heated from 65 to 88 C in the 30 s it was busy, its SM
clock ranged from 307 to 1867 MHz (median 896 MHz over those 30 samples) while the memory
clock stayed at 5621 MHz, and the driver reported power capping and thermal slowdown. That is why
many timings have a wide p10 to p90 spread, up to 113 % of the median. The medians mix clock states;
the log does not tie a clock to each repetition. At batch 1 the fastest repetition of the fused
kernel (`time_us_min`) reached 155 to 169 GB/s on the four layers, about what the plain read kernel
reached (167 GB/s median), against medians of 63 to 107 GB/s. The speedups over fp16 depend on
which clock state each measurement caught; on this GPU they say less than the fastest repetitions.
The predicted crossover batch uses the 1057 MHz the driver reports as the SM clock rate, so on this
GPU, whose clock moved between 307 and 1867 MHz, it is not a test of the prediction.

<!-- results:rtx3050-laptop:start -->

GPU: NVIDIA GeForce RTX 3050 Laptop GPU, peak DRAM bandwidth 176 GB/s (device attributes: 2 x memory clock x bus width), a plain read kernel reached 167 GB/s (94.6% of peak), torch 2.12.0+cu130, CUDA 13.0. File: `results/rtx3050-laptop/results.json`.

Batch 1 (one token, the decode case):

| Layer (N x K) | Kernel | Time, median (p10 to p90) | Achieved bandwidth | Share of peak | Speedup over fp16 |
|---|---|---|---|---|---|
| 4096 x 4096 | 4-bit fused (this repo) | 80.6 us (57.2 to 85.6) | 107 GB/s | 61.1% | 2.72x |
| 4096 x 4096 | 4-bit torch tinygemm (bf16) | 94.1 us (88.0 to 114.7) | 92 GB/s | 52.3% | 2.33x |
| 4096 x 4096 | 4-bit naive: dequantize, then cuBLAS | 579.1 us (567.1 to 628.7) | 15 GB/s | 8.5% | 0.38x |
| 4096 x 4096 | fp16 cuBLAS (torch.mm) | 219.6 us (198.4 to 229.8) | 153 GB/s | 86.8% | baseline |
| 11008 x 4096 | 4-bit fused (this repo) | 249.8 us (152.3 to 282.5) | 93 GB/s | 52.9% | 5.40x |
| 11008 x 4096 | 4-bit torch tinygemm (bf16) | 293.9 us (253.9 to 385.0) | 79 GB/s | 45.0% | 4.59x |
| 11008 x 4096 | 4-bit naive: dequantize, then cuBLAS | 1631.2 us (1615.8 to 1743.8) | 14 GB/s | 8.1% | 0.83x |
| 11008 x 4096 | fp16 cuBLAS (torch.mm) | 1350.1 us (579.7 to 1357.5) | 67 GB/s | 38.0% | baseline |
| 4096 x 11008 | 4-bit fused (this repo) | 263.9 us (151.5 to 274.4) | 88 GB/s | 50.1% | 4.18x |
| 4096 x 11008 | 4-bit torch tinygemm (bf16) | 327.7 us (310.9 to 409.1) | 71 GB/s | 40.4% | 3.37x |
| 4096 x 11008 | 4-bit naive: dequantize, then cuBLAS | 2141.7 us (2127.9 to 2157.0) | 11 GB/s | 6.2% | 0.52x |
| 4096 x 11008 | fp16 cuBLAS (torch.mm) | 1104.4 us (613.6 to 1213.1) | 82 GB/s | 46.4% | baseline |
| 8192 x 8192 | 4-bit fused (this repo) | 545.6 us (210.1 to 585.3) | 63 GB/s | 36.1% | 3.56x |
| 8192 x 8192 | 4-bit torch tinygemm (bf16) | 644.4 us (479.1 to 732.5) | 54 GB/s | 30.5% | 3.01x |
| 8192 x 8192 | 4-bit naive: dequantize, then cuBLAS | 3632.1 us (3338.2 to 3702.8) | 10 GB/s | 5.4% | 0.53x |
| 8192 x 8192 | fp16 cuBLAS (torch.mm) | 1941.0 us (1696.1 to 1947.7) | 69 GB/s | 39.3% | baseline |

Fused kernel over the batch (time, share of peak bandwidth, speedup over fp16):

| Batch | 4096 x 4096 | 11008 x 4096 | 4096 x 11008 | 8192 x 8192 |
|---|---|---|---|---|
| 1 | 80.6 us, 61%, 2.72x fp16 | 249.8 us, 53%, 5.40x fp16 | 263.9 us, 50%, 4.18x fp16 | 545.6 us, 36%, 3.56x fp16 |
| 2 | 116.3 us, 42%, 2.12x fp16 | 278.7 us, 48%, 2.68x fp16 | 327.7 us, 40%, 3.18x fp16 | 501.9 us, 39%, 3.29x fp16 |
| 4 | 154.0 us, 32%, 1.63x fp16 | 429.5 us, 31%, 1.72x fp16 | 436.5 us, 30%, 1.84x fp16 | 875.2 us, 23%, 1.89x fp16 |
| 8 | 271.2 us, 18%, 0.97x fp16 | 745.0 us, 18%, 1.03x fp16 | 841.2 us, 16%, 1.24x fp16 | 1789.2 us, 11%, 0.93x fp16 |
| 16 | 552.4 us, 9%, 0.47x fp16 | 1560.9 us, 9%, 0.51x fp16 | 1941.8 us, 7%, 0.54x fp16 | 4026.4 us, 5%, 0.41x fp16 |
| 32 | 1470.5 us, 4%, 0.22x fp16 | 4068.4 us, 3%, 0.22x fp16 | 4554.2 us, 3%, 0.25x fp16 | 8877.1 us, 2%, 0.18x fp16 |

Where the fused kernel stops being bandwidth bound:

| Layer (N x K) | Batch where time passes 1.2x batch 1 (measured) | Same, predicted from the FP32 instruction count |
|---|---|---|
| 4096 x 4096 | 2 | 5 |
| 11008 x 4096 | 4 | 5 |
| 4096 x 11008 | 2 | 5 |
| 8192 x 8192 | 4 | 5 |

Correctness against a float64 reference:

| Kernel | Reference | Cases | Passed | Worst relative error | Worst max error / max output |
|---|---|---|---|---|---|
| 4-bit fused (this repo) | float64, same 4-bit weights | 40 | 40 | 2.16e-04 | 4.45e-04 |
| 4-bit torch tinygemm (bf16) | float64, same 4-bit weights, bfloat16 scales and x | 32 | 32 | 2.15e-03 | 3.96e-03 |
| 4-bit naive: dequantize, then cuBLAS | float64, same 4-bit weights | 40 | 40 | 3.51e-04 | 6.48e-04 |
| fp16 cuBLAS (torch.mm) | float64, float16 weights | 32 | 32 | 3.06e-04 | 6.39e-04 |

Error of the 4-bit format itself, against the float16 weights:

| Layer (N x K) | Weight error, relative | Output error, relative | Same q and scales as NumPy |
|---|---|---|---|
| 4096 x 4096 | 0.1173 | 0.1173 | yes |
| 11008 x 4096 | 0.1173 | 0.1171 | not checked |
| 4096 x 11008 | 0.1172 | 0.1173 | not checked |
| 8192 x 8192 | 0.1173 | 0.1176 | not checked |

<!-- results:rtx3050-laptop:end -->

### Colab T4

Unlike the laptop GPU, the T4 stayed cool (`48` to `62` C in `results/t4/gpu-log.csv`, no thermal
slowdown) and held its memory clock at `5000` MHz throughout all 20 active (`P0`) samples. Its `fp16`
cuBLAS baseline at batch 1 reached `253` to `259` GB/s (`79.0%` to `80.8%` of theoretical peak, with
`p10` to `p90` spreads of `1.5` to `4.1` us), close to the `269` GB/s (`84.1%` of peak) plain read
kernel, so the baseline comparison is fair. Under sustained load the driver reported software power
capping (`0x4`, T4's 70 W board limit) and varied the SM clock between `585` and `1590` MHz (median
`1252` MHz). At batch 1 the fused 4-bit kernel reached `182` to `199` GB/s median (`67.6%` to `74.1%`
of the plain read kernel, `2.78x` to `2.99x` faster than `fp16` cuBLAS), and its fastest repetitions
(`time_us_min`) reached `225` to `259` GB/s before power capping lowered the SM clock. It stays ahead
of `fp16` cuBLAS through batch 4 (`1.24x` to `1.33x`), after which tensor-core `fp16` cuBLAS overtakes
the FP32 kernel (`0.64x` to `0.70x` at batch 8). Both the lower active SM clock (`585` to `1590` MHz
against the `1590` MHz boost clock in the model) and the integer bit-unpacking instructions per weight
contribute to crossing `1.2x` batch 1 time at batch 2 rather than the pure-FP32 estimate of batch 5.

<!-- results:t4:start -->

GPU: Tesla T4, peak DRAM bandwidth 320 GB/s (device attributes: 2 x memory clock x bus width), a plain read kernel reached 269 GB/s (84.1% of peak), torch 2.14.1+cu130, CUDA 13.0. File: `results/t4/results.json`.

Batch 1 (one token, the decode case):

| Layer (N x K) | Kernel | Time, median (p10 to p90) | Achieved bandwidth | Share of peak | Speedup over fp16 |
|---|---|---|---|---|---|
| 4096 x 4096 | 4-bit fused (this repo) | 47.6 us (38.6 to 48.8) | 182 GB/s | 56.9% | 2.79x |
| 4096 x 4096 | 4-bit naive: dequantize, then cuBLAS | 438.2 us (435.7 to 439.6) | 20 GB/s | 6.2% | 0.30x |
| 4096 x 4096 | fp16 cuBLAS (torch.mm) | 132.7 us (131.6 to 133.1) | 253 GB/s | 79.0% | baseline |
| 11008 x 4096 | 4-bit fused (this repo) | 125.6 us (91.7 to 136.9) | 185 GB/s | 57.9% | 2.78x |
| 11008 x 4096 | 4-bit naive: dequantize, then cuBLAS | 1184.2 us (1174.2 to 1187.8) | 20 GB/s | 6.1% | 0.29x |
| 11008 x 4096 | fp16 cuBLAS (torch.mm) | 348.6 us (346.8 to 349.1) | 259 GB/s | 80.8% | baseline |
| 4096 x 11008 | 4-bit fused (this repo) | 121.2 us (94.2 to 126.6) | 192 GB/s | 60.0% | 2.94x |
| 4096 x 11008 | 4-bit naive: dequantize, then cuBLAS | 1203.6 us (1194.6 to 1210.4) | 19 GB/s | 6.0% | 0.30x |
| 4096 x 11008 | fp16 cuBLAS (torch.mm) | 356.2 us (353.2 to 357.1) | 253 GB/s | 79.1% | baseline |
| 8192 x 8192 | 4-bit fused (this repo) | 173.7 us (143.6 to 179.6) | 199 GB/s | 62.3% | 2.99x |
| 8192 x 8192 | 4-bit naive: dequantize, then cuBLAS | 1790.2 us (1774.5 to 1798.2) | 19 GB/s | 6.0% | 0.29x |
| 8192 x 8192 | fp16 cuBLAS (torch.mm) | 519.2 us (516.8 to 520.9) | 259 GB/s | 80.8% | baseline |

Fused kernel over the batch (time, share of peak bandwidth, speedup over fp16):

| Batch | 4096 x 4096 | 11008 x 4096 | 4096 x 11008 | 8192 x 8192 |
|---|---|---|---|---|
| 1 | 47.6 us, 57%, 2.79x fp16 | 125.6 us, 58%, 2.78x fp16 | 121.2 us, 60%, 2.94x fp16 | 173.7 us, 62%, 2.99x fp16 |
| 2 | 69.4 us, 39%, 2.17x fp16 | 186.9 us, 39%, 1.98x fp16 | 172.6 us, 42%, 2.28x fp16 | 253.0 us, 43%, 2.19x fp16 |
| 4 | 113.3 us, 24%, 1.33x fp16 | 299.8 us, 24%, 1.24x fp16 | 314.2 us, 23%, 1.27x fp16 | 459.9 us, 24%, 1.24x fp16 |
| 8 | 217.1 us, 13%, 0.70x fp16 | 583.7 us, 13%, 0.64x fp16 | 593.1 us, 12%, 0.69x fp16 | 883.4 us, 12%, 0.65x fp16 |
| 16 | 415.4 us, 7%, 0.38x fp16 | 1212.1 us, 6%, 0.31x fp16 | 1112.9 us, 7%, 0.37x fp16 | 1808.2 us, 6%, 0.32x fp16 |
| 32 | 972.2 us, 3%, 0.18x fp16 | 2702.4 us, 3%, 0.19x fp16 | 2547.4 us, 3%, 0.19x fp16 | 3939.6 us, 3%, 0.17x fp16 |

Where the fused kernel stops being bandwidth bound:

| Layer (N x K) | Batch where time passes 1.2x batch 1 (measured) | Same, predicted from the FP32 instruction count |
|---|---|---|
| 4096 x 4096 | 2 | 5 |
| 11008 x 4096 | 2 | 5 |
| 4096 x 11008 | 2 | 5 |
| 8192 x 8192 | 2 | 5 |

Correctness against a float64 reference:

| Kernel | Reference | Cases | Passed | Worst relative error | Worst max error / max output |
|---|---|---|---|---|---|
| 4-bit fused (this repo) | float64, same 4-bit weights | 40 | 40 | 2.16e-04 | 4.04e-04 |
| 4-bit naive: dequantize, then cuBLAS | float64, same 4-bit weights | 40 | 40 | 4.03e-04 | 7.13e-04 |
| fp16 cuBLAS (torch.mm) | float64, float16 weights | 32 | 32 | 3.63e-04 | 6.43e-04 |

Error of the 4-bit format itself, against the float16 weights:

| Layer (N x K) | Weight error, relative | Output error, relative | Same q and scales as NumPy |
|---|---|---|---|
| 4096 x 4096 | 0.1172 | 0.1179 | yes |
| 11008 x 4096 | 0.1173 | 0.1172 | not checked |
| 4096 x 11008 | 0.1172 | 0.1171 | not checked |
| 8192 x 8192 | 0.1173 | 0.1173 | not checked |

- w4_torch_tinygemm was skipped: needs compute capability 8.0 or newer (bfloat16 tensor cores)

<!-- results:t4:end -->

### NVIDIA RTX PRO 6000 Blackwell Server Edition (Colab G4)

On the 96 GB server card (`sm_120`, 188 SMs, 128 MB L2, `results/rtx-pro-6000-blackwell/gpu-log.csv`),
temperature stayed between `28` and `48` C across all 19 active (`P0`) samples, memory clock stayed
at `12481` MHz (`1598` GB/s peak), SM clock had a median of `2295` MHz (up to `2422` MHz), and the widest `p10` to `p90` spread across
all 96 timed measurements was `5.9%` of the median (`w4_naive` on `4096 x 11008` at batch 32); at
batch 1, the fused kernel spread stayed within `0.0` to `0.3` us, while across all four kernels it
reached `0.68` us (`w4_naive` on `4096 x 11008`). Because the L2 cache is `128` MB, the timer cycled through `47` weight copies
on `4096 x 4096`, `18` on `11008 x 4096` and `4096 x 11008`, and `12` on `8192 x 8192` so every
launch read cold weights from GDDR7. At batch 1 `fp16` cuBLAS reached `1301` to `1435` GB/s (`81.5%`
to `89.8%` of peak) against `1530` GB/s (`95.7%` of peak) for the plain read kernel. The fused 4-bit
kernel reached `1030` to `1289` GB/s (`64.5%` to `80.7%` of peak, `67.4%` to `84.3%` of the plain
read kernel, `2.91x` to `3.57x` faster than `fp16` cuBLAS; `3.57x` is the fused kernel at batch 1
on `8192 x 8192`), slightly ahead of torch's `tinygemm` on
`4096 x 4096` (`1030` vs `1018` GB/s) and within `4%` to `15%` on the larger shapes (`1289` vs
`1347` GB/s on `8192 x 8192`) while keeping `float32` accumulation accuracy (`2.16e-04` worst
relative error vs `2.14e-03` for `bfloat16` `tinygemm`). It remained `1.28x` to `1.53x` faster than
`fp16` cuBLAS at batch 8 before tensor-core `fp16` cuBLAS overtook it at batch 16 (`0.50x` to `0.69x`).

<!-- results:rtx-pro-6000-blackwell:start -->

GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, peak DRAM bandwidth 1598 GB/s (device attributes: 2 x memory clock x bus width), a plain read kernel reached 1530 GB/s (95.7% of peak), torch 2.14.1+cu130, CUDA 13.0. File: `results/rtx-pro-6000-blackwell/results.json`.

Batch 1 (one token, the decode case):

| Layer (N x K) | Kernel | Time, median (p10 to p90) | Achieved bandwidth | Share of peak | Speedup over fp16 |
|---|---|---|---|---|---|
| 4096 x 4096 | 4-bit fused (this repo) | 8.4 us (8.4 to 8.4) | 1030 GB/s | 64.5% | 3.07x |
| 4096 x 4096 | 4-bit torch tinygemm (bf16) | 8.5 us (8.5 to 8.5) | 1018 GB/s | 63.7% | 3.03x |
| 4096 x 4096 | 4-bit naive: dequantize, then cuBLAS | 30.7 us (30.7 to 30.8) | 282 GB/s | 17.7% | 0.84x |
| 4096 x 4096 | fp16 cuBLAS (torch.mm) | 25.8 us (25.8 to 25.8) | 1301 GB/s | 81.5% | baseline |
| 11008 x 4096 | 4-bit fused (this repo) | 19.6 us (19.5 to 19.6) | 1190 GB/s | 74.5% | 3.21x |
| 11008 x 4096 | 4-bit torch tinygemm (bf16) | 18.1 us (18.0 to 18.1) | 1289 GB/s | 80.7% | 3.48x |
| 11008 x 4096 | 4-bit naive: dequantize, then cuBLAS | 72.2 us (72.1 to 72.3) | 322 GB/s | 20.2% | 0.87x |
| 11008 x 4096 | fp16 cuBLAS (torch.mm) | 62.9 us (62.8 to 62.9) | 1435 GB/s | 89.8% | baseline |
| 4096 x 11008 | 4-bit fused (this repo) | 21.7 us (21.5 to 21.8) | 1071 GB/s | 67.0% | 2.91x |
| 4096 x 11008 | 4-bit torch tinygemm (bf16) | 18.6 us (18.6 to 18.7) | 1254 GB/s | 78.5% | 3.41x |
| 4096 x 11008 | 4-bit naive: dequantize, then cuBLAS | 72.8 us (72.3 to 72.9) | 320 GB/s | 20.0% | 0.87x |
| 4096 x 11008 | fp16 cuBLAS (torch.mm) | 63.3 us (63.2 to 63.4) | 1424 GB/s | 89.2% | baseline |
| 8192 x 8192 | 4-bit fused (this repo) | 26.9 us (26.8 to 26.9) | 1289 GB/s | 80.7% | 3.57x |
| 8192 x 8192 | 4-bit torch tinygemm (bf16) | 25.7 us (25.7 to 26.0) | 1347 GB/s | 84.3% | 3.73x |
| 8192 x 8192 | 4-bit naive: dequantize, then cuBLAS | 160.9 us (160.7 to 161.1) | 215 GB/s | 13.5% | 0.60x |
| 8192 x 8192 | fp16 cuBLAS (torch.mm) | 95.9 us (95.8 to 96.1) | 1400 GB/s | 87.6% | baseline |

Fused kernel over the batch (time, share of peak bandwidth, speedup over fp16):

| Batch | 4096 x 4096 | 11008 x 4096 | 4096 x 11008 | 8192 x 8192 |
|---|---|---|---|---|
| 1 | 8.4 us, 64%, 3.07x fp16 | 19.6 us, 74%, 3.21x fp16 | 21.7 us, 67%, 2.91x fp16 | 26.9 us, 81%, 3.57x fp16 |
| 2 | 10.2 us, 53%, 2.88x fp16 | 20.6 us, 71%, 3.19x fp16 | 22.6 us, 65%, 2.79x fp16 | 28.4 us, 76%, 3.44x fp16 |
| 4 | 13.7 us, 40%, 1.87x fp16 | 25.2 us, 58%, 2.44x fp16 | 32.5 us, 45%, 1.94x fp16 | 37.2 us, 58%, 2.63x fp16 |
| 8 | 20.1 us, 27%, 1.28x fp16 | 41.3 us, 36%, 1.49x fp16 | 46.5 us, 32%, 1.35x fp16 | 64.3 us, 34%, 1.53x fp16 |
| 16 | 51.6 us, 11%, 0.50x fp16 | 103.8 us, 14%, 0.60x fp16 | 115.6 us, 13%, 0.55x fp16 | 142.1 us, 15%, 0.69x fp16 |
| 32 | 125.9 us, 5%, 0.23x fp16 | 313.7 us, 5%, 0.20x fp16 | 332.8 us, 5%, 0.20x fp16 | 422.5 us, 5%, 0.24x fp16 |

Where the fused kernel stops being bandwidth bound:

| Layer (N x K) | Batch where time passes 1.2x batch 1 (measured) | Same, predicted from the FP32 instruction count |
|---|---|---|
| 4096 x 4096 | 2 | 17 |
| 11008 x 4096 | 4 | 17 |
| 4096 x 11008 | 4 | 17 |
| 8192 x 8192 | 4 | 17 |

Correctness against a float64 reference:

| Kernel | Reference | Cases | Passed | Worst relative error | Worst max error / max output |
|---|---|---|---|---|---|
| 4-bit fused (this repo) | float64, same 4-bit weights | 40 | 40 | 2.16e-04 | 4.30e-04 |
| 4-bit torch tinygemm (bf16) | float64, same 4-bit weights, bfloat16 scales and x | 32 | 32 | 2.14e-03 | 3.67e-03 |
| 4-bit naive: dequantize, then cuBLAS | float64, same 4-bit weights | 40 | 40 | 3.70e-04 | 6.58e-04 |
| fp16 cuBLAS (torch.mm) | float64, float16 weights | 32 | 32 | 3.28e-04 | 6.13e-04 |

Error of the 4-bit format itself, against the float16 weights:

| Layer (N x K) | Weight error, relative | Output error, relative | Same q and scales as NumPy |
|---|---|---|---|
| 4096 x 4096 | 0.1172 | 0.1173 | yes |
| 11008 x 4096 | 0.1173 | 0.1175 | not checked |
| 4096 x 11008 | 0.1173 | 0.1170 | not checked |
| 8192 x 8192 | 0.1173 | 0.1174 | not checked |

<!-- results:rtx-pro-6000-blackwell:end -->

### AMD Radeon RX 6950 XT (OpenCL)

This is an OpenCL run of the same group-wise 4-bit arithmetic on an AMD Radeon RX 6950 XT. It is
not a CUDA run, and it does not replace the RTX PRO 6000 Blackwell, Tesla T4, or RTX 3050 Laptop
tables above. There is no fp16 cuBLAS baseline in this run.

The device was selected by the OpenCL board name `AMD Radeon RX 6950 XT` (gfx1030, 40 compute
units in clinfo and in OpenCL, driver `3652.0 (PAL,LC)`). Device index 0 on this machine is the
one-compute-unit iGPU (`AMD Radeon(TM) Graphics`, gfx1036) and was not timed. AMD's product page
lists 80 compute units; OpenCL reports workgroup processors for this GPU.

Both kernels use the format in `w4/quant.py`: group size 128, q means `(q - 8) * scale`, eight
values packed in a 32-bit word, float32 accumulation, float16 store. A small shape was checked
against that NumPy reference before timing. Batch 1, shape 8192 x 8192, was then timed with
OpenCL event profiling after 20 warmup launches (50 profiled launches, one weight buffer).
Achieved bandwidth is `w4.roofline.min_bytes`: packed weights and scales once, plus float16 x and
y, 34,635,776 bytes.

AMD's product page lists up to 576 GB/s of GDDR6 and 128 MB of Infinity Cache for this board.
Those figures were not measured here. The working set is about 34.6 MB, so after warmup the
profiled time can include Infinity Cache hits. This is not a cold-GDDR sweep and not the CUDA
cold-L2 measurement used for the tables above.

| Kernel | Time, median (p10 to p90) | Achieved bandwidth |
|---|---|---|
| OpenCL fused | 35.32 us (34.916 to 35.484) | 980.6278595696489 GB/s |
| OpenCL naive | 660.22 us (614.184 to 785.62) | 52.4609614976826 GB/s |

The 8192 x 8192 outputs matched the float64 NumPy reference (relative error 2.05e-4). File:
`results/rx6950xt-opencl/results.json`.

To repeat the OpenCL run or hardware test, install the optional OpenCL Python dependencies and make
sure a working AMD OpenCL ICD driver is installed on the host (PyOpenCL does not provide the device
driver):

```
pip install -r requirements-opencl.txt
python -m opencl.bench
pytest tests/test_opencl_gemv.py
```

`pytest tests/test_opencl_gemv.py` runs the CPU-only discovery and validation tests everywhere and
skips the GPU small-shape check when `pyopencl`, an OpenCL ICD, or this board is absent.

## What is measured

### The weight format

A weight matrix W has N rows (output features) and K columns (input features), and a layer computes
y = x W^T for a batch of M rows of x. Each row of W is cut into groups of 128 columns. A group has one
float16 scale s, the largest absolute weight of the group divided by 7. A weight is stored as a
4-bit number q from 0 to 15 and means (q - 8) times s. Eight of them go into one 32-bit word. This
is the symmetric format that GPTQ and Marlin use with group size 128. It costs 4.125 bits per
weight, so a 4096 x 4096 layer is 8.65 MB instead of 33.55 MB in float16. The NumPy reference
also packs and unpacks group size 64 exactly on the CPU. The committed timing tables do not use it.
The NumPy reference also packs and unpacks one 4-bit zero point per group exactly on the CPU.
The GPU kernels stay symmetric, and the committed timing tables do not use a zero point.

`w4/quant.py` is the NumPy version of this format and the reference for everything else.
`w4/torch_quant.py` does the same in torch, and the tests check that both give the same bits.

### The kernels

All CUDA code is in `w4/csrc/kernels.cuh`. It is compiled at run time with
`torch.utils.cpp_extension.load_inline`, so it runs in a notebook.

The fused kernel computes two output features per block of 128 threads. The threads split K
between them: each one loads 32 weights with one 128-bit load, so a warp reads 512 consecutive bytes
of a row at a time. A 4-bit value becomes a float with one bit operation and one subtraction (the
value is written into the mantissa of 2^23, and 2^23 + 8 is subtracted). For each word of 8 weights
and each batch row the thread forms the dot product with x, then multiplies it by the group scale
once. x is loaded with 128-bit loads too and stays in the L1 and L2 caches, because every block
reads the same x. At the end the partial sums are added with warp shuffles and shared memory. The
batch size is a template parameter (1, 2, 4, 8, 16, 32), larger batches run in slices of 32.
`w4/quant.py:kernel_order_gemv` repeats the same arithmetic in the same order in NumPy, and the
tests check it against the reference.

The naive path first writes the whole layer as float16 with a small dequantize kernel and then
calls cuBLAS through `torch.mm`. The float16 baseline is `torch.mm` on the original float16
weights. On GPUs with compute capability 8.0 or newer the runner also times torch's own 4-bit
kernel (`aten._weight_int4pack_mm`, called tinygemm), which takes bfloat16 inputs.

### Correctness

Every kernel output is compared with a float64 product. For the 4-bit kernels the reference uses
the same 4-bit weights, so the comparison shows the error of the kernel and nothing else. The
float16 baseline is compared with the float64 product of its own weights. The runner reports the
largest absolute error, the same divided by the largest output, and the relative error over the
whole output (Frobenius norm). A case passes below fixed tolerances that are written in
`run_bench.py` and in every result file. Besides the timed batch sizes it checks batch 3 (not a
template size), batch 40 (two launches) and two small odd shapes.

Separately, the runner measures the error of the format itself: the dequantized weights and the
layer output against the original float16 weights.

The weights are random, normal with standard deviation 0.02, and x is standard normal.

### Timing

Each measurement is a CUDA graph of many launches, replayed 50 times between two CUDA events. The
launches cycle through enough copies of the weights to fill three times the L2 cache, so each
launch reads its weights from memory and not from the cache. Activations stay in the cache, as
they would in a model. The tables show the median time per launch and the 10th to 90th percentile
over the 50 replays.

### The bandwidth limit

Every kernel must at least read its weights once, read x and write y. Achieved bandwidth is that
minimum number of bytes divided by the measured time. The peak is the theoretical bandwidth of the
GPU from its device attributes (memory clock times bus width times 2), and the runner also measures
what a plain read kernel reaches on the same GPU, which is the more honest ceiling.

The batch sweep shows where the fused kernel stops being bandwidth bound. While it is, the time
hardly changes with the batch, because the bytes hardly change. The report marks the first batch
whose time is more than 1.2 times the batch 1 time and puts next to it a prediction from counting
the float32 instructions per weight (one to unpack it, one per batch row to multiply and add, and
one per 8 weights and batch row for the scale) against the float32 throughput of the GPU. On
Ampere, Ada, and Hopper GPUs (`sm_80+`), half of the 128 FP32 lanes per SM share the unified
INT32/FP32 datapath with the integer bit-shift and mask instructions that unpack each nibble, so
this pure-FP32 instruction count is a lower bound on compute time and an upper bound on the
predicted crossover batch.

## Run it

On Colab, open `colab_standalone.ipynb` and pick a T4 runtime. It writes all source files from its
cells, builds the extension and runs the benchmark. `colab.ipynb` does the same by cloning this
repository. Both download `results.json` at the end.

On any machine with an NVIDIA GPU, torch with CUDA and nvcc:

```
pip install -r requirements.txt
python run_bench.py --out results/<gpu>
python -m w4.report results/<gpu>/results.json --readme README.md --tag <gpu>
```

On Windows, run these from a Visual Studio developer shell (`vcvars64.bat`), with a torch build
whose CUDA version has the same major version as nvcc. The laptop run used torch 2.12.0+cu130 with
nvcc 13.0, MSVC 14.44 and `TORCH_CUDA_ARCH_LIST=8.6`.

`--quick` runs two shapes and two batch sizes. Without a GPU, `pytest` runs the tests and
`python run_bench.py --dry-run --out dry-run-results` runs the whole runner with CPU stand-ins for
the kernels (its numbers mean nothing). CI does both and also compiles the CUDA code with nvcc 12.8
and 13.5 for sm_75, sm_80 and sm_90, and prints the registers and spills of every kernel.

## Limits

The 3.57x figure is the fused kernel at batch 1 on 8192 x 8192 on an RTX PRO 6000 Blackwell,
against fp16 cuBLAS on that shape. Tensor-Core fp16 cuBLAS overtakes it at larger batch: the fused
kernel is still ahead at batch 8 and behind at batch 16. The kernel uses the float32 units, not
tensor cores. Once the batch is past that point, a tensor-core kernel such as Marlin is the right
tool. I did not write one.

The weights are synthetic. Speed does not depend on the values, but the error of the 4-bit format
does, and real LLM weights have outliers that random normal weights do not have. The format error
here is not the error on a real model.

The committed Blackwell and T4 timing tables use group size 128. The NumPy reference also packs
and unpacks group size 64 exactly on the CPU (any positive multiple of 32 is accepted; 64 is the
size the CPU test checks besides 128). That check does not change those timing tables.

The NumPy reference packs and unpacks one 4-bit zero point per group, and that round trip is exact
on the CPU. The GPU kernels are still symmetric: one scale per group and no zero point. Reordered
columns still need a few more bytes and instructions. The committed timing tables do not use a
zero point.

Each layer is timed alone. In a model, kernels run back to back and the cache holds other data,
so whole-model numbers will differ.

The theoretical peak bandwidth is not reachable in practice. That is why the plain read kernel is
measured as well.

The Colab T4 is a shared machine whose clocks can change during a run. The RTX 3050 Laptop GPU
changed its clock during the run because of heat and power limits (see its section above).

tinygemm reads a bfloat16 scale and a bfloat16 zero per group, 2 bytes more than this format.
Its bandwidth is counted with the bytes of this format, so it is slightly understated.

## Files

- `w4/csrc/kernels.cuh`, the CUDA kernels; `w4/csrc/binding.cu`, the torch entry points
- `opencl/w4_gemv.cl`, the OpenCL kernels for the same arithmetic; `opencl/gemv.py`, the runner; `results/rx6950xt-opencl/`, the RX 6950 XT measurement
- `w4/quant.py`, the NumPy reference; `w4/torch_quant.py`, the same in torch
- `w4/roofline.py`, bytes, operations and limits; `w4/gpus.py`, datasheet values for a cross-check
- `w4/bench.py`, timing; `w4/schema.py`, the layout of `results.json`; `w4/report.py`, the tables
- `run_bench.py`, the runner; `scripts/compile_check.py`, the nvcc check in CI
- `scripts/make_notebooks.py` writes both notebooks from the source files
- `results/rtx3050-laptop/`, the laptop run: `results.json` and the GPU log `gpu-log.csv`
- `DECISIONS.md`, the choices made for the laptop run
