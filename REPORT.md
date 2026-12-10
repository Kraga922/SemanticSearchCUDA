# SemanticSearchCUDA: Final Project Report

**Course:** EEL 4930 / EEL 5934, Introduction to GPU Computing, Fall 2026, University of Florida
**Team:** Krishiv Agarwal, Colin Keller
**Target Hardware:** NVIDIA L4 (`sm_89`, 58 SMs, 22.03 GiB VRAM, CUDA 12.8, Driver 580.178.04)

## 1. Application and GPU Suitability

In this project, we accelerate all-pairs cosine similarity scoring for dense embedding retrieval. Given $Q$ L2-normalized query vectors ($Q \in \mathbb{R}^{Q \times K}$) and $D$ L2-normalized document vectors ($D \in \mathbb{R}^{D \times K}$), cosine similarity reduces to the matrix product:

$$S = Q D^T \in \mathbb{R}^{Q \times D}, \qquad S_{i,j} = \sum_{k=0}^{K-1} Q_{i,k} \, D_{j,k}.$$

Scoring 1,000 queries against 50,000 documents at dimension $K = 384$ (typical of MiniLM sentence embeddings) requires $2 Q D K = 3.84 \times 10^{10}$ floating-point operations and produces 50 million dot products. In `src/common.cuh`, inputs are generated deterministically from runtime `--seed` and dimensions using a thread-count-independent SplitMix64 counter-based RNG. Vectors are drawn from a standard normal distribution and L2-normalized in FP64 before rounding to FP32, with roughly 5% of documents planted near a seeded query ($\text{normalize}(Q_m + 0.3 \, \eta_j)$) so the output matrix contains realistic high-similarity matches rather than only near-zero values.

This workload maps naturally onto an NVIDIA L4 (`sm_89`, 58 SMs, 300.05 GB/s DRAM peak, 30.3 TFLOP/s FP32 boost peak). Each output entry $S_{i,j}$ is an independent $K$-element inner product with simple `fmaf` arithmetic and negligible branching, providing tens of millions of parallel elements to saturate all 58 SMs. Just as importantly, each row of $Q$ is shared across $D$ documents and each row of $D$ is shared across $Q$ queries, creating high on-chip reuse potential in shared memory and registers.

## 2. CPU Reference, Naive Baseline, and Build Configuration

Our ground-truth reference (`src/reference.hpp`) computes $S_{\text{ref}} = Q D^T$ in FP64 (`double`) using cache-blocked loops (64x64 blocks in $J$ and $K$) without external math libraries. Both single-threaded CPU execution and 4-thread OpenMP execution (`OMP_NUM_THREADS=4`) are timed. When $Q \cdot D \cdot K \le 4 \times 10^9$, the harness checks all $Q$ rows (`full` mode); for larger sizes, it checks a seeded subset of 256 rows (`subset` mode) and scales CPU time by $Q/256$.

The naive GPU baseline (`src/kernel_baseline.cu`, V0) assigns one thread per output score using a 32x8 block (256 threads) directly on the row-major `Q` (`Q x K`) and `D` (`D x K`) layouts. With `threadIdx.x` mapped to document index `j`, writes to `S[i*D + j]` are coalesced and reads of `Q[i*K + k]` broadcast across the warp, while reads of `D[j*K + k]` step by stride `K` between adjacent threads. The kernel uses `fmaf`, `__restrict__`, and `size_t` indexing, serving as a fair, unhandicapped baseline for the natural document-per-row embedding layout.

All kernels in `doc_sim` are hand-written FP32 CUDA compiled with `-O3 -lineinfo -arch=sm_89 -std=c++17 -Xcompiler "-fopenmp -Wall -Wextra"`. We disable `--use_fast_math`, TF32, and FP16. A separate comparison binary (`bench/gemm_bench.cu`, built via `make bench` and not linked into `doc_sim`) evaluates our final template against strict FP32 cuBLAS (`NVIDIA_TF32_OVERRIDE=0`) and sweeps 34 tile configurations.

## 3. Correctness Verification and Error Metric

Correctness is enforced before reporting timing: any kernel exceeding tolerance prints `INVALID (failed check)` and exits non-zero. We check outputs against the FP64 CPU reference over all compared rows using global relative L2 error:

$$\text{rel\_err} = \frac{\|S_{\text{gpu}} - S_{\text{ref}}\|_2}{\|S_{\text{ref}}\|_2} \le 10^{-4}.$$

A single global L2 norm avoids unstable per-element relative errors on near-zero dot products, and `compute_rel_err` explicitly guards against zero reference norms or non-finite GPU outputs. Because FP64-to-FP32 input conversion introduces $\mathcal{O}(\varepsilon_{\text{fp32}}) \approx 1.2 \times 10^{-7}$ error and $K$ FP32 FMAs accumulate rounding drift of typically $\mathcal{O}(\sqrt{K}\,\varepsilon_{\text{fp32}}) \approx 2 \times 10^{-6}$ and at worst $\mathcal{O}(K\,\varepsilon_{\text{fp32}}) \approx 5 \times 10^{-5}$ (at $K = 384$) while planted matches keep $\|S_{\text{ref}}\|_2$ well-conditioned, a $10^{-4}$ tolerance cleanly accommodates FP32 rounding while catching indexing or boundary errors.

| Kernel | `97x211x131` (s1 / s2) | `1000x5000x300` (s1 / s2) | `4096x32768x384` (s1 / s2) | `1000x50000x384` (s1) | `memcheck` |
| --- | --- | --- | --- | --- | --- |
| `baseline` (V0) | 2.069e-07 / 2.056e-07 | 3.098e-07 / 3.098e-07 | 3.508e-07 / 3.506e-07 | 3.510e-07 | 0 errors |
| `coalesced` (V1) | 2.069e-07 / 2.056e-07 | 3.098e-07 / 3.098e-07 | 3.508e-07 / 3.506e-07 | 3.510e-07 | 0 errors |
| `tiled` (V2) | 2.069e-07 / 2.056e-07 | 3.098e-07 / 3.098e-07 | 3.508e-07 / 3.506e-07 | 3.510e-07 | 0 errors |
| `coarsened` (V3) | 2.069e-07 / 2.056e-07 | 3.098e-07 / 3.098e-07 | 3.508e-07 / 3.506e-07 | 3.510e-07 | 0 errors |
| `miss` (V4) | 2.069e-07 / 2.056e-07 | 3.098e-07 / 3.098e-07 | 3.508e-07 / 3.506e-07 | 3.510e-07 | 0 errors |
| `regtile` (V5) | 2.069e-07 / 2.056e-07 | 3.098e-07 / 3.098e-07 | 3.508e-07 / 3.506e-07 | 3.510e-07 | 0 errors |
| `warptile` (V6) | 2.069e-07 / 2.056e-07 | 3.098e-07 / 3.098e-07 | 3.508e-07 / 3.506e-07 | 3.510e-07 | 0 errors |
| `hybrid` (V7) | 2.069e-07 / 2.056e-07 | 3.098e-07 / 3.098e-07 | 3.508e-07 / 3.506e-07 | 3.510e-07 | 0 errors |

All eight variants pass across `results/correctness.log` and `results/benchmarks.csv` with relative errors of 2.06e-07 to 3.51e-07 (more than 280x below tolerance). They also pass the unseen ragged dimension `513x12345x257` with seed 1 (2.875e-07) and seed 42 (2.871e-07) in `results/multigpu.log`, and `gemm_bench` verified all 34 sweep configurations against the FP64 reference (`results/gemm_bench.log`). On ragged `97x211x131`, `compute-sanitizer --tool memcheck` reports 0 errors across all 8 kernels on both 1 GPU (`results/sanitizer_memcheck.log`) and 2 GPUs (`results/multigpu.log`). Running `./doc_sim --inject-bug` zeroes the last 7 columns of `S`, producing `rel_err = 1.210245e-02` (121x above tolerance), printing `check detected injected bug`, and exiting with code 1 (`results/correctness.log`).

## 4. Optimization Log and Multi-Size Scaling

All kernel timings use per-launch `cudaEvent_t` timers with `cudaDeviceSynchronize()` after 5 warmup launches and 15 timed repetitions. Compiler flags stayed identical across all variants. The table below reports the unified 1-GPU run on `Q=1000, D=50000, K=384, seed=1` from `results/multigpu.csv`, where all eight variants ran back-to-back on the same L4 node.

| Ver. | Variant & Change | Hypothesis | Before (ms) | After (ms) | Step / Total Speedup | Check | Outcome |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| V0 | `baseline` (`32x8`) | Baseline on natural `D x K` layout | N/A | 175.4787 | 1.00x / 1.00x | PASS | Stride-`K` reads saturate L1/TEX at 97.3%; IPC 0.11 |
| V1 | `coalesced` (`D -> D_T`) | Padded `[32][33]` transpose makes `D_T` reads contiguous along `D` | 175.4787 | 46.0093 | 3.81x / 3.81x | PASS | L1/TEX drops to 52.9%; kernel hits 286.9 GB/s DRAM |
| V2 | `tiled` (`32x32` smem) | Caching `32x32` tiles in smem cuts global reads by ~32x | 46.0093 | 30.7957 | 1.49x / 5.70x | PASS | DRAM traffic falls to 41.3%; SM throughput hits 80.5% |
| V3 | `coarsened` (`32x128`, `C=4`) | Reusing `Q` in registers across 4 cols cuts smem loads/FMA 2.0 to 1.25 | 30.7957 | 22.9960 | 1.34x / 7.63x | PASS | 0 spills (54 regs), IPC 0.97, balanced 74.5% SM/mem |
| V4 | `miss` (`C=256`, `<8,2,16,256>`) | Extreme coarsening intended to spill registers and drop occupancy | 22.9960 | 80.5118 | 0.29x / 2.18x | PASS | Hits 255-reg cap, 80.5 MB local spills, 16.6% occ |
| V5 | `regtile` (`128x128`, `8x8` reg, `float4`) | `8x8` 2D register tile + `float4` cuts smem loads/FMA to 0.25 with 64-way ILP | 22.9960 | 5.0893 | 4.52x / 34.48x | PASS | IPC jumps to 2.41 (127 regs, 0 spills); DRAM-bound at 84.9% |
| V6 | `warptile` (`64x32` warp tile, Lab 3 v4) | Smaller `64x32` warp footprint cuts smem wavefronts 1.5x | 5.0893 | 4.6019 | 1.11x / 38.13x | PASS | No real gain: 3.83 vs 3.74 ms in locked-clock `ncu` (DRAM-bound) |
| V7 | `hybrid` (`256x128`, 2-stage smem) | Doubling `BM` halves DRAM passes over `D_T`; 2 stages hide barriers at 1 blk/SM | 4.6019 | **3.7745** | 1.22x / **46.49x** | PASS | DRAM drops to 59.4%; SM 69.5%, IPC 2.82 (`ncu` 3.27 ms) |

Near peak FP32 utilization, the 72 W L4 lowers its boost clock dynamically, giving V5–V7 IQRs of 0.91–1.28 ms (minima 3.64 / 3.73 / 3.13 ms). An independent 1-GPU run (`results/benchmarks.csv`) confirmed this ordering with `hybrid` reaching 3.5215 ms (49.58x over baseline 174.5959 ms). Under locked clocks (1.35 GHz) in Nsight Compute, durations confirm V7 (3.27 ms) < V5 (3.74 ms) <= V6 (3.83 ms).

Across problem sizes (`97x211x131` and `1000x5000x300` in `results/benchmarks.csv`; `1000x50000x384` and `4096x32768x384` in `results/multigpu.csv`), large-tile kernels sustain 19x–46x speedups on medium and large inputs, while tiny `97x211x131` leaves most of the 58 SMs idle with `hybrid` (only 2 blocks launched):

| Size (`Q x D x K`) | `baseline` | `coalesced` | `coarsened` | `regtile` | `hybrid` | Best E2E (ms) | E2E vs CPU (1T / OMP 4t) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `97x211x131` (ragged) | 0.0184 ms | **0.0123** (1.50x) | 0.0379 (0.49x) | 0.0285 (0.65x) | 0.0422 (0.44x) | 0.0546 (`baseline`) | 24.02x / 7.53x |
| `1000x5000x300` (ragged) | 4.6356 ms | 1.6340 (2.84x) | 1.4400 (3.22x) | 0.2386 (19.43x) | **0.2304 (20.12x)** | 1.5332 (`hybrid`) | 478.32x / 146.75x |
| `1000x50000x384` (default) | 175.4787 ms | 46.0093 (3.81x) | 22.9960 (7.63x) | 5.0893 (34.48x) | **3.7745 (46.49x)** | 15.5104 (`hybrid`) | 1107.65x / 260.38x |
| `4096x32768x384` (large) | 462.0849 ms | 87.4569 (5.28x) | 54.2106 (8.52x) | 13.4113 (34.45x) | **11.7187 (39.43x)** | 34.1381 (`hybrid`) | 1245.71x / 302.00x |

Comparing kernel speedup to end-to-end speedup (H2D + transpose + kernel + D2H) on `1000x50000x384` (CPU ref: 17,180.1 ms 1-thread, 4,038.67 ms 4-thread OpenMP) highlights Amdahl's law. Moving from `coarsened` to `hybrid` speeds up the kernel 6.09x (23.00 ms to 3.77 ms), yet E2E drops only 2.10x (32.56 ms to 15.51 ms). The non-compute portion (`H2D` 3.18 ms + `transpose` 0.64 ms + `D2H` 8.55 ms = 12.36 ms) now takes 80% of runtime, with the 200 MB `D2H` transfer of `S` alone taking ~69% of that floor. Even a zero-time kernel could not beat 4038.67 / 12.36 ≈ 327x over 4-thread OpenMP, and `hybrid` already reaches 260.38x (80% of the Amdahl ceiling).

## 5. Performance Analysis (`Q=1000, D=50000, K=384`)

### 5.1 Arithmetic Intensity by Hand

For `1000x50000x384`, total work is $2QDK = 3.84 \times 10^{10}$ FP32 FLOPs. Assuming 4 bytes per element, `Q` (1.54 MB) fits comfortably inside the L4's 48 MiB L2 cache, whereas `D`/`D_T` (76.8 MB) exceeds L2 capacity and streams from DRAM. An ideal infinite cache reading/writing `Q`, `D`, and `S` once would transfer $4(QK + DK + QD) = 278.34$ MB ($\text{AI}_{\min} = 137.96$ FLOP/B).

In `baseline` (no shared-memory reuse), each of the $5 \times 10^7$ threads requests $2K = 768$ four-byte global reads (3,072 B/thread, 153.6 GB total requested), giving a requested arithmetic intensity of $768 / 3072 = 0.25$ FLOP/B. L2 filters `Q` reads, but stride-`K` accesses on `D` fetch wasted cache sectors, so `ncu` records 104.76 GB/s × 0.18498 s = 19.38 GB of DRAM traffic ($\text{AI}_{\text{DRAM}} \approx 1.98$ FLOP/B). Adding `32x128` tiling (`coarsened`, `BK=32`, $32 \times 391 = 12,512$ blocks × 12 K-steps) reduces global requests to $(32 \times 32 + 32 \times 128) \times 4 = 20,480$ B per K-step (3.075 GB total reads), raising hand-computed read AI to $3.84 \times 10^{10} / 3.075 \times 10^9 \approx 12.49$ FLOP/B (11.71 FLOP/B with the 200 MB write to `S`), matching `ncu` DRAM traffic of 3.18 GB (12.06 FLOP/B).

Register tiling (`regtile`, `warptile`, `128x128` tile) drops block rows from 32 to $\lceil 1000/128 \rceil = 8$, streaming 76.8 MB of `D_T` from DRAM 8 times (~614 MB + 200 MB write ≈ 0.81 GB; `ncu` measures 0.95 GB, $\text{AI}_{\text{DRAM}} \approx 40.4$ FLOP/B). Our final `hybrid` kernel doubles `BM` to 256, cutting `D_T` passes in half (4 passes = 307 MB + 200 MB write ≈ 0.51 GB; `ncu` measures 177.88 GB/s × 3.27 ms = 0.58 GB), yielding $\text{AI}_{\text{DRAM}} \approx 66.0$ FLOP/B. That is 33x above `baseline` and brings the kernel roughly two-thirds of the way to the L4's 101 FLOP/B roofline ridge point.

### 5.2 Achieved Throughput vs. L4 Peaks and Copy Ceiling

Against the NVIDIA L4 datasheet peaks (300.05 GB/s DRAM, 30,300 GFLOP/s FP32 boost) and our measured D2D `cudaMemcpyAsync` copy ceiling (229.84 GB/s, 76.61% of peak in `results/multigpu.csv`; 230.15 GB/s in `results/benchmarks.csv`), the table below summarizes 1-GPU throughput alongside `ncu`-measured DRAM bandwidth:

| Kernel | Median (ms) | GFLOP/s (% L4 Peak) | Min-Bytes BW (GB/s, % Peak / % Copy) | `ncu` DRAM BW (GB/s, % Peak) |
| --- | ---: | ---: | ---: | ---: |
| `baseline` | 175.4787 | 218.83 (0.72%) | 1.59 (0.53% / 0.69%) | 104.76 (34.95%) |
| `coalesced` | 46.0093 | 834.61 (2.75%) | 6.05 (2.02% / 2.63%) | 286.92 (95.72%) |
| `tiled` | 30.7957 | 1246.93 (4.12%) | 9.04 (3.01% / 3.93%) | 123.69 (41.26%) |
| `coarsened` | 22.9960 | 1669.86 (5.51%) | 12.10 (4.03% / 5.27%) | 169.79 (56.64%) |
| `miss` | 80.5118 | 476.95 (1.57%) | 3.46 (1.15% / 1.50%) | 34.21 (11.41%) |
| `regtile` | 5.0893 | 7545.27 (24.90%) | 54.69 (18.23% / 23.79%) | 254.45 (84.89%) |
| `warptile` | 4.6019 | 8344.46 (27.54%) | 60.48 (20.16% / 26.32%) | 248.30 (82.84%) |
| `hybrid` | **3.7745** | **10173.63 (33.58%)** | 73.74 (24.58% / 32.08%) | 177.88 (59.35%) |

Standalone `transpose` runs in 0.7004 ms (219.30 GB/s, 73.10% of 300 GB/s). Notice that `coalesced` reaches 286.92 GB/s in `ncu` (above the D2D copy ceiling, which pays simultaneous read+write traffic on 256 MiB) yet achieves only 2.75% of FP32 peak because its low AI (~3.08 FLOP/B) stalls on DRAM. Meanwhile, `hybrid` reaches 10.17 TFLOP/s (33.58% of the 30.3 TFLOP/s 2.04 GHz boost peak; 10.90 TFLOP/s in `results/benchmarks.csv`). At the 1.35 GHz sustained clock locked during `ncu` profiling (20.0 TFLOP/s clock-adjusted peak), `hybrid` reaches 11.7 TFLOP/s (~60% of FMA peak), while integer index math, sync barriers, and loop overhead account for the remaining gap below theoretical peak.

### 5.3 Theoretical Occupancy

From `./doc_sim --props` (`results/correctness.log`), each L4 SM supports 1,536 threads (48 warps, warp size 32), 1,024 max threads/block, 65,536 registers/SM, 102,400 B shared memory/SM (49,152 B default/block), and 16 blocks/SM. Register counts from `ptxas -v` (`results/ptxas_verbose.log`) and `ncu` achieved occupancy (`results/ncu_summary.log`, `results/ncu_{regtile,warptile,hybrid}.log`) are listed below:

| Kernel | Thr/Blk (Warps) | Regs/Thr (Blk) | Smem/Blk | Max Blks (T/R/S) | Active Blks (Warps/SM) | Theo. Occ | Ach. Occ | Limiter |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `baseline` | 256 (8) | 38 (9,728) | 0 B | 6 / 6 / N/A | 6 (48) | 100.0% | 97.87% | Threads/SM (1536) & regs |
| `coalesced` | 256 (8) | 40 (10,240) | 0 B | 6 / 6 / N/A | 6 (48) | 100.0% | 79.86% | Threads/SM (1536) & regs |
| `tiled` | 1024 (32) | 36 (36,864) | 8,320 B | 1 / 1 / 12 | 1 (32) | 66.7% | 65.28% | Block size (1024 > 1536/2) |
| `coarsened` | 1024 (32) | 54 (55,296) | 20,608 B | 1 / 1 / 4 | 1 (32) | 66.7% | 65.13% | Block size & regs (55,296) |
| `miss` | 128 (4) | 255 (32,640) | 32,864 B | 12 / 2 / 3 | 2 (8) | 16.7% | 16.62% | Regs (255/thr -> 2 blks) |
| `regtile` | 256 (8) | 127 (32,512) | 8,320 B | 6 / 2 / 7 | 2 (16) | 33.3% | 33.04% | Registers (127/thr) |
| `warptile` | 256 (8) | 115 (29,440) | 8,320 B | 6 / 2 / 7 | 2 (16) | 33.3% | 33.15% | Registers (115/thr) |
| `hybrid` | 512 (16) | 128 (65,536) | 24,832 B | 3 / 1 / 1 | 1 (16) | 33.3% | 33.32% | Regs (65,536) & 2-stage smem |

High occupancy did not help `baseline` (100% theoretical, 0.11 IPC) because warps stalled on uncoalesced global loads. Conversely, `hybrid` (`__launch_bounds__` capping registers at 128) runs at 33.3% occupancy yet achieves 46.49x speedup and 2.82 IPC because 64 independent accumulators per thread supply instruction-level parallelism, and 2-stage buffering keeps warps busy across barriers even with 1 block/SM. Only when `miss` collapsed occupancy to 16.7% alongside heavy spills did occupancy starve the SMs.

### 5.4 Bottleneck Identification (Nsight Compute)

Nsight Compute (`results/ncu_summary.log`, `results/ncu_{regtile,warptile,hybrid}.log`) shows the bottleneck shifting cleanly across stages. `baseline` is memory-bound by uncoalesced L1/TEX sector traffic (L1/TEX 97.30%, DRAM 34.95%, SM 11.84%, IPC 0.11). Transposing `D` in `coalesced` drops L1/TEX to 52.89% and shifts the kernel squarely onto the DRAM bandwidth ceiling (95.72% DRAM, 286.92 GB/s, SM 52.88%). Adding shared-memory tiling (`tiled`) cuts DRAM to 41.26% and lifts SM/L1 LSU usage to ~80.5%, while register coarsening (`coarsened`) reaches balanced execution (SM 74.47%, L1/TEX 74.72%, DRAM 56.64%, IPC 0.97). Register tiling (`regtile`) eliminates shared-memory pressure (L1/TEX falls to 52.54%, IPC jumps to 2.41), pushing the bottleneck back to DRAM at 84.89% (254.45 GB/s). Finally, `hybrid` halves DRAM passes with its 256-row tile (DRAM drops to 59.35%, 177.88 GB/s), making the kernel compute-bound on the SM FMA pipe (69.54% SM throughput, FMA pipe at 60.6% utilization, IPC 2.82, top stall "not selected" at 2.3 cycles/warp).

### 5.5 Unsuccessful Optimizations

We observed three instructive negative results, all preserved in the code and logs:

1. **Over-coarsening (`miss`, `C=256`, `results/ncu_summary.log`):** Testing a coarsening sweep in `src/kernel_coarsened.cu` showed `C=16`, `C=32`, and `C=64` compiled with 0 spills on Ada (`sm_89`), while `C=128` (168 regs, 25% occ) began slowing down (27.01 ms). At `C=256` (`<8,2,16,256>`), register demand hit the 255-register hardware limit, forcing 120 B stack frames and 248 B spill stores/loads (`80.52 MB` local spill requests in `ncu`, 51.01% of L1/TEX sectors). Occupancy collapsed to 16.62% and IPC fell to 0.33, slowing `miss` to 80.51 ms (3.50x slower than `coarsened`).
2. **Warp tiling alone (`warptile`, `results/ncu_warptile.log`):** Porting Colin's Lab 3 v4 warp-tiled layout reduced shared-memory wavefronts per FMA by 1.5x (L1/TEX 52.54% to 50.04%). Under locked `ncu` clocks, however, `warptile` ran 2% slower than `regtile` (3.83 vs 3.74 ms). Because `regtile` was already DRAM-bound (84.89% DRAM), saving shared-memory bandwidth did not address the active bottleneck.
3. **Double buffering with `BK=16` (`results/gemm_bench.log`):** On a 128x128 tile, staging two `BK=16` tiles requires 16 registers per thread, spilling 104–176 B under the 128-register cap and slowing the kernel by ~20% (5.06 ms to 6.08 ms at default size; 13.61 ms to 16.75 ms at `4096x32768x384`). Double buffering only paid off at `BK=8` with 0 spills on `256x128` (`hybrid`), where 1 block/SM otherwise stalled on barriers.

## 6. Library Comparison (cuBLAS) and Tile Sweep

In the separate benchmark binary `gemm_bench` (`results/gemm_bench.csv`), strict FP32 `cublasSgemm` (`NVIDIA_TF32_OVERRIDE=0`) finishes `1000x50000x384` in 4.7523 ms and `4096x32768x384` in 12.2962 ms. `hybrid` achieves 4.3940 ms (**108.2%** of cuBLAS, note high L4 thermal variance on cuBLAS `IQR 0.96 ms`) and 12.5061 ms (**98.3%** of cuBLAS), while the best sweep config (`wt_256x128_bk16`, single-stage `BK=16`) reaches 4.1646 ms (**114.1%**) and 12.1876 ms (**100.9%**). On tiny `97x211x131`, cuBLAS (0.0092 ms) beats `hybrid` (0.0389 ms) because its heuristics pick smaller tiles.

## 7. Multi-GPU Strong Scaling (Optional +10 Stretch, 2x L4)

Using `--gpus 2` (`scripts/run_multigpu.sh`, `results/multigpu.csv`), query rows $Q$ are partitioned evenly across two L4 GPUs while $D$ is replicated per GPU, executing concurrently via OpenMP threads and per-GPU streams. All 8 kernels passed every correctness size plus `513x12345x257` and `compute-sanitizer --tool memcheck` (0 errors) on 2 GPUs (`results/multigpu.log`).

| Workload | Kernel | `T1` Kern (ms) | `T2` Kern (ms) | Kern Spdup / Eff | `T1` E2E (ms) | `T2` E2E (ms) | E2E vs OMP 4t | Comm % |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `1000x50000x384` | `baseline` | 175.48 | 87.20 | 2.01x / 100.6% | 186.90 | 97.64 | 38.91x | 11.61% |
| `1000x50000x384` | `coarsened` | 23.00 | 11.76 | 1.96x / 97.8% | 32.56 | 21.21 | 179.14x | 52.39% |
| `1000x50000x384` | `hybrid` | 3.77 | **1.64** | 2.30x* / 114.8%* | 15.51 | **13.31** | **285.41x** | 82.57% |
| `4096x32768x384` | `baseline` | 462.08 | 231.20 | 2.00x / 99.9% | 487.75 | 252.95 | 39.90x | 8.60% |
| `4096x32768x384` | `coarsened` | 54.21 | 27.32 | 1.98x / 99.2% | 75.16 | 46.65 | 216.32x | 47.81% |
| `4096x32768x384` | `regtile` | 13.41 | 6.94 | 1.93x / 96.6% | 35.13 | 25.45 | 396.49x | 79.73% |
| `4096x32768x384` | `warptile` | 13.49 | 6.81 | 1.98x / 99.0% | 35.25 | 25.76 | 391.73x | 79.78% |
| `4096x32768x384` | `hybrid` | 11.72 | **5.93** | **1.97x / 98.7%** | 34.14 | **24.73** | **408.04x** | 81.59% |

\* Superlinear scaling at `1000x50000x384` is a clock artifact from lower single-GPU boost clocks under sustained load (against 1-GPU min 3.13 ms, `hybrid` scales 1.91x). On `4096x32768x384`, `hybrid` scales linearly at 1.97x (98.7% kernel efficiency) and reaches **408.04x** E2E speedup over 4-thread OpenMP CPU (1820.53x over 1T CPU, 17.37 TFLOP/s aggregate). Because each GPU replicates 76.8 MB `D` and transfers `S` over PCIe (80%–83% of E2E time), E2E scaling efficiency is 58.3%–69.0%.

## 8. Reproducibility, Contributions, and AI Disclosure

Exact build, verification, benchmark, sanitizer, and Nsight Compute commands are documented in `README.md`, with raw logs preserved under `results/`. Krishiv Agarwal implemented the problem setup and deterministic RNG (`src/common.cuh`), the FP64 CPU reference (`src/reference.hpp`), the unified single/multi-GPU harness (`src/main.cu`), kernels V0–V4, the test/benchmark/multi-GPU scripts, and the initial V0–V4 L4 profiles. Colin Keller implemented kernels V5–V7 (`regtile`, `warptile` ported from his Lab 3 v4 kernel in `src/warptile.cuh`, and `hybrid`), the `gemm_bench` cuBLAS comparison and sweep (`bench/gemm_bench.cu`), `scripts/sbatch_script.sh`, and the V5–V7 profiling runs. 

AI (claude code and antigravity) was used to help execute parts of the buildout after manual planning and scoping of the project. It was also used to help consolidate the logs and results. This is indicative of both members. The results were checked based on the FP64 CPU reference and through the manual process of profiling each individual kernel and comparing the results with each other.

