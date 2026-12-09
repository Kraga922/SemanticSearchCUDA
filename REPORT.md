# CUDA Document Similarity Scoring (`SemanticSearchCUDA`) — Final Report

**Course:** EEL 4930 / EEL 5934, Introduction to GPU Computing, Fall 2026, University of Florida  
**Target Hardware:** Single NVIDIA L4 (`sm_89`, 58 SMs, 22.03 GiB VRAM, CUDA `12.8`, Driver `580.178.04`)  
**Team Members:** Krishiv Agarwal, Colin Keller

---

## 1. Application and Motivation

Modern AI and information-retrieval systems—including semantic search engines, vector databases, recommender systems, and Retrieval-Augmented Generation (RAG) pipelines—represent queries and documents as dense $K$-dimensional embedding vectors (for example, $K = 384$ in MiniLM sentence transformers). Given a batch of $Q$ L2-normalized query vectors $Q \in \mathbb{R}^{Q \times K}$ and $D$ L2-normalized document vectors $D \in \mathbb{R}^{D \times K}$, cosine similarity between every query-document pair reduces to a matrix multiplication:

$$S = Q D^T \in \mathbb{R}^{Q \times D}, \qquad S_{i,j} = \sum_{k=0}^{K-1} Q_{i,k} \, D_{j,k}.$$

In a practical retrieval workload, $D$ ranges from tens of thousands to millions of documents while $Q$ represents an incoming query batch. Scoring all $Q \times D$ pairs requires $2 Q D K$ floating-point operations (e.g., $3.84 \times 10^{10}$ FLOPs for $Q=1000, D=50000, K=384$), making it the primary computational bottleneck on CPUs.

To keep synthetic benchmarks realistic, the deterministic data generator in `src/common.cuh` generates L2-normalized Gaussian vectors via a thread-count-independent SplitMix64 counter-based PRNG and plants ~5% near-duplicate documents using $\text{normalize}(Q_m + 0.3 \cdot \eta_j)$ for a seeded query $m$. This avoids degenerate all-zero score matrices and mirrors real retrieval distributions with relevant hits.

---

## 2. Why a GPU Suits the Workload

All-pairs similarity scoring maps naturally onto GPU hardware for three reasons:
1. **Massive data parallelism:** Each of the $Q \cdot D$ entries of $S$ (50 million entries at $1000 \times 50000$) is an independent dot product of length $K$, easily saturating all 58 SMs (up to 89,088 concurrent threads) on an NVIDIA L4.
2. **Regular, branch-free arithmetic:** Every thread executes a simple FP32 `fmaf` accumulation loop over $k \in [0, K)$ with minimal control divergence (only boundary predicates on ragged edge blocks).
3. **High data reuse potential:** Every query row $Q[i,:]$ is reused across all $D$ documents and every document vector $D[j,:]$ is reused across all $Q$ queries. Storing tiles in on-chip shared memory and registers directly addresses the memory-bandwidth bottleneck of naive implementations.

---

## 3. CPU Reference and Naive GPU Baseline

### CPU Reference (`src/reference.hpp`)
The ground-truth reference computes $S_{\text{ref}} = Q D^T$ in **FP64 (`double`)** using cache-blocked loops ($64 \times 64$ blocks in $J$ and $K$) with zero external math libraries. Both single-threaded CPU execution and 4-thread OpenMP CPU execution (`OMP_NUM_THREADS=4` on the HiPerGator L4 compute node) are timed and reported. When $Q \cdot D \cdot K \le 4 \times 10^9$, all $Q$ rows are verified (`full` mode); for larger sizes, a deterministic seeded subset of 256 rows (`subset` mode) is verified and scaled by $Q/256$ to estimate full-$Q$ CPU time.

### Naive GPU Baseline (`src/kernel_baseline.cu`, V0)
The baseline kernel uses a `32x8` (256-thread) 2D thread block with one thread per output score $S[i][j]$ on the natural row-major layouts $Q(Q \times K)$ and $D(D \times K)$:
- `threadIdx.x` indexes document `j`, so writes to `S[i*D + j]` are coalesced across the warp and reads of `Q[i*K + k]` are broadcast across the warp.
- Reads of `D[j*K + k]` step by stride `K` between adjacent threads in a warp (uncoalesced).
- The kernel uses `fmaf`, `__restrict__`, and `size_t` indexing—making it the simplest correct, non-handicapped baseline for the natural embedding-store layout.

All hot-path kernels are hand-written in FP32 CUDA C++ compiled with `-O3 -lineinfo -arch=sm_89 -std=c++17 -Xcompiler "-fopenmp -Wall -Wextra"` (NO cuBLAS, NO `--use_fast_math`, NO TF32, NO FP16). cuBLAS appears only in the separate measurement tool `bench/gemm_bench.cu` (`make bench`), as an external reference ceiling (Section 13). It is never linked into `doc_sim`.

---

## 4. Correctness Verification Methodology and Results

Correctness is enforced **before** timing any kernel: if a kernel fails, timing is skipped and printed as `INVALID (failed check)` with a non-zero exit code. Verification uses `scripts/run_correctness.sh` across three problem sizes (including two ragged non-multiples of 16/32) and two seeds (`1` and `2`), plus `compute-sanitizer --tool memcheck` and intentional bug injection (`--inject-bug`):

| Variant | `97x211x131` (s1 / s2) | `1000x5000x300` (s1 / s2) | `4096x32768x384` (s1 / s2) | `1000x50000x384` (s1) | Status |
| --- | --- | --- | --- | --- | --- |
| `baseline` | `2.069e-07` / `2.056e-07` | `3.098e-07` / `3.098e-07` | `3.508e-07` / `3.506e-07` | `3.510e-07` | PASS |
| `coalesced` | `2.069e-07` / `2.056e-07` | `3.098e-07` / `3.098e-07` | `3.508e-07` / `3.506e-07` | `3.510e-07` | PASS |
| `tiled` | `2.069e-07` / `2.056e-07` | `3.098e-07` / `3.098e-07` | `3.508e-07` / `3.506e-07` | `3.510e-07` | PASS |
| `coarsened` | `2.069e-07` / `2.056e-07` | `3.098e-07` / `3.098e-07` | `3.508e-07` / `3.506e-07` | `3.510e-07` | PASS |
| `miss` | `2.069e-07` / `2.056e-07` | `3.098e-07` / `3.098e-07` | `3.508e-07` / `3.506e-07` | `3.510e-07` | PASS |
| `regtile` (V5) | `2.069e-07` / `2.056e-07` | `3.098e-07` / `3.098e-07` | `3.508e-07` / `3.506e-07` | `3.510e-07` | PASS |
| `warptile` (V6) | `2.069e-07` / `2.056e-07` | `3.098e-07` / `3.098e-07` | `3.508e-07` / `3.506e-07` | `3.510e-07` | PASS |
| `hybrid` (V7) | `2.069e-07` / `2.056e-07` | `3.098e-07` / `3.098e-07` | `3.508e-07` / `3.506e-07` | `3.510e-07` | PASS |

All eight kernels (`baseline`, `coalesced`, `tiled`, `coarsened`, `miss`, `regtile`, `warptile`, `hybrid`) pass all correctness checks in `results/correctness.log` across all three matrix sizes (`97x211x131`, `1000x5000x300`, `4096x32768x384`) and both seeds (`1`, `2`), as well as `1000x50000x384` (`seed=1`) in `results/benchmarks.csv` and the unseen ragged size `513x12345x257` (seed `1`: `2.875e-07`, seed `42`: `2.871e-07`) in `results/multigpu.log`. `gemm_bench` also verified all 34 tile configurations of the shared V6/V7 template against the FP64 reference across three sizes (`results/gemm_bench.log`).

- **Memory safety (`results/sanitizer_memcheck.log`):** `compute-sanitizer --tool memcheck ./doc_sim --Q 97 --D 211 --K 131 --kernel all --reps 3 --warmup 1` passed all 8 kernels with **`ERROR SUMMARY: 0 errors`**. With `--gpus 2` (`results/multigpu.log`), 2-GPU `memcheck` across all 8 kernels also reported **`ERROR SUMMARY: 0 errors`**. Because V7 adds double-buffered shared memory, all template configurations were also checked under `compute-sanitizer --tool racecheck` (on an RTX 3070 during development) with `0` hazards.
- **Failure detection (`results/correctness.log`):** Running with `--inject-bug` zeroes the last 7 columns of $S$ on the GPU (`corrupt_last_cols_kernel`), yielding `rel_err = 1.210245e-02` ($121\times$ above tolerance), printing `check detected injected bug`, and exiting with code `1`. Removing `--inject-bug` restores clean `PASS`.

---

## 5. Numerical Error Metric and Tolerance Justification

All kernels are checked using the global relative L2 norm over the verified output rows against the FP64 CPU reference:

$$\text{rel\_err} = \frac{\|S_{\text{gpu}} - S_{\text{ref}}\|_2}{\|S_{\text{ref}}\|_2} \le 10^{-4}.$$

Using one global L2 norm avoids false failures on near-zero individual dot products (where per-element relative error blows up when $S_{i,j} \approx 0$), and `compute_rel_err` guards against `ref_sq == 0` and non-finite GPU outputs (returning `inf`).

The $10^{-4}$ tolerance is well justified: converting L2-normalized inputs from FP64 to FP32 introduces $\mathcal{O}(\varepsilon_{\text{fp32}}) \approx 1.2 \times 10^{-7}$ per element, and $K$ FP32 `fmaf` accumulations add at most $\mathcal{O}(\sqrt{K}\,\varepsilon_{\text{fp32}}) \approx 10^{-6}\text{--}10^{-5}$ rounding drift. Meanwhile, the planted near-duplicates and $1/\sqrt{K}$ random dot-product floor keep $\|S_{\text{ref}}\|_2$ well-conditioned. All passing runs observed `rel_err` in `2.05e-07` to `3.51e-07`, leaving $>280\times$ margin below `1e-4` while catching boundary/indexing bugs (e.g., `1.21e-02` under `--inject-bug`).

---

## 6. Optimization Log (`Q=1000, D=50000, K=384, seed=1`)

All timings were collected with `cudaEvent_t` (`cudaDeviceSynchronize()` before reading), `5` warmups, and `15` repetitions from the 1-GPU L4 run covering all 8 variants back-to-back (`results/multigpu.csv`; confirmed independently on `1000x50000x384` in `results/benchmarks.csv`, where `hybrid` achieved `3.5215 ms` / `49.58x`). Compiler flags were identical across all versions.

| Version | Optimization | Hypothesis | Before (ms) | After (ms) | Incremental / Cumulative Speedup | Correctness | Explanation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V0 | Naive `baseline` | N/A | N/A | 175.4787 | 1.00x / 1.00x | PASS | Stride-`K` reads of `D` saturate L1/TEX (`97.30%`) with uncoalesced sectors; IPC is `0.11`. |
| V1 | `transpose` + `coalesced` | Transposing `D -> D_T` makes warp reads along `D` contiguous, removing sector waste. | 175.4787 | 46.0093 | 3.81x / 3.81x | PASS | L1/TEX drops to `52.89%`; kernel saturates DRAM at `286.92 GB/s` (`95.72%` peak). |
| V2 | `tiled` (`32x32` smem) | Caching `32x32` tiles of `Q` and `D_T` in shared memory reuses each global load 32x. | 46.0093 | 30.7957 | 1.49x / 5.70x | PASS | DRAM traffic drops `3.6x` (`12.48 -> 3.44 GB`); SM utilization rises from `52.88%` to `80.49%`. |
| V3 | `coarsened` (`C=4`, `32x128`) | Holding `Q` in registers across 4 columns cuts smem loads/FMA from `2.0` to `1.25` and adds ILP. | 30.7957 | 22.9960 | 1.34x / 7.63x | PASS | Executed IPC rises to `0.97` with `0` spills (`54` regs/thread) and balanced SM/mem (`74.47%`). |
| V4 | `miss` (`C=256`) | Extreme coarsening intended to trigger register spilling and collapse occupancy. | 22.9960 | 80.5118 | 0.29x / 2.18x | PASS | Saturates `255`-reg cap, forces `80.52 MB` local spills (`51.01%` L1/TEX sectors), occupancy `16.62%`. |
| V5 | `regtile` (`128x128`, `8x8`/thread, float4) | `coarsened` is shared-memory bound at `1.25` smem loads/FMA. An `8x8` register tile per thread cuts this to `0.25` (with 128-bit loads) and gives 64 independent FMA chains. | 22.9960 | 5.0893 | 4.52x / 34.48x | PASS | IPC `0.97 -> 2.41`, `0` spills (`127` regs). The bottleneck moves to DRAM (`84.89%`, `254.45 GB/s`). |
| V6 | `warptile` (`64x32` warp tile, port of Lab 3 v4) | A `64x32` warp footprint needs 4 instead of 6 shared wavefronts per 2048 FMAs, so it should relieve shared-memory bandwidth. | 5.0893 | 4.6019 | 1.11x / 38.13x | PASS | **No real gain.** At fixed `ncu` clocks it is `2%` slower (`3.74 -> 3.83 ms`). V5 was already DRAM-bound, so the shared-memory saving had nothing to speed up (Section 12). |
| V7 | `hybrid` (`256x128`, warp tile + reg tile + float4 + 2-stage smem) | D_T is re-streamed from DRAM once per block row. Doubling `BM` halves that traffic, and double buffering hides the barrier stalls of 1 block/SM. | 4.6019 | **3.7745** | 1.22x / **46.49x** | PASS | DRAM traffic `0.95 -> 0.58 GB`, DRAM `82.84% -> 59.35%`, SM `56.32% -> 69.54%`, IPC `2.82`, FMA pipe `60.6%`. `ncu`: `3.83 -> 3.27 ms`. |

Near peak FP32 load the 72 W L4 lowers its clock, so V5–V7 show larger IQRs (`0.91–1.28 ms` in `results/multigpu.csv`; minima `3.64 / 3.73 / 3.13 ms`, matching `3.5215 ms` / `49.58x` for `hybrid` in `results/benchmarks.csv`). The `ncu` durations, measured at locked clocks (`1.35 GHz`: `3.74 / 3.83 / 3.27 ms`), give the controlled comparison and confirm the ordering V7 < V5 ≈ V6.

---

## 7. Kernel and End-to-End Speedup Results

### Multi-Size Kernel Results (`seed=1, warmup=5, reps=15`)

Small sizes (`97x211x131`, `1000x5000x300`) come from `results/benchmarks.csv` and large sizes (`1000x50000x384`, `4096x32768x384`) come from 1-GPU `results/multigpu.csv`:

| Size (`Q x D x K`) | `baseline` (ms) | `coalesced` (ms, vs V0) | `tiled` (ms, vs V0) | `coarsened` (ms, vs V0) | `regtile` (ms, vs V0) | `warptile` (ms, vs V0) | `hybrid` (ms, vs V0) | `miss` (ms, vs V0) | Best E2E (ms) | Best E2E vs CPU (1T / OMP 4t) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `97x211x131` (ragged) | 0.0184 | **0.0123 (1.50x)** | 0.0185 (0.99x) | 0.0379 (0.49x) | 0.0285 (0.65x) | 0.0327 (0.56x) | 0.0422 (0.44x) | 0.7117 (0.03x) | 0.0546 (`baseline`) | 24.02x / 7.53x |
| `1000x5000x300` (ragged) | 4.6356 | 1.6340 (2.84x) | 2.2118 (2.10x) | 1.4400 (3.22x) | 0.2386 (19.43x) | 0.2396 (19.35x) | **0.2304 (20.12x)** | 6.6858 (0.69x) | 1.5332 (`hybrid`) | 478.32x / 146.75x |
| `1000x50000x384` (default) | 175.4787 | 46.0093 (3.81x) | 30.7957 (5.70x) | 22.9960 (7.63x) | 5.0893 (34.48x) | 4.6019 (38.13x) | **3.7745 (46.49x)** | 80.5118 (2.18x) | 15.5104 (`hybrid`) | 1107.65x / 260.38x |
| `4096x32768x384` (large) | 462.0849 | 87.4569 (5.28x) | 79.2595 (5.83x) | 54.2106 (8.52x) | 13.4113 (34.45x) | 13.4852 (34.27x) | **11.7187 (39.43x)** | 208.1362 (2.22x) | 34.1381 (`hybrid`) | 1245.71x / 302.00x |

At `1000x5000x300`, V5–V7 are already `19.4–20.1x` faster than `baseline`. On tiny `97x211x131`, large-tile kernels leave most SMs idle: `256x128` `hybrid` launches only 2 blocks across the L4's 58 SMs (`0.44x`), whereas `coalesced` (`0.0123 ms`, `1.50x`) fills more threads/SM; Section 13 also reports `gemm_bench` tiny-size timings.

### End-to-End Speedup & Amdahl's Law (`1000x50000x384`)
For `Q=1000, D=50000, K=384` (`results/multigpu.csv`, CPU reference: `17,180.1 ms` 1-thread, `4,038.67 ms` 4-thread OpenMP), `coarsened` achieves **7.63x** kernel speedup over GPU `baseline` (`175.48 ms -> 23.00 ms`), whereas end-to-end (`H2D + transpose + kernel + D2H`) speedup over GPU `baseline` is **5.74x** (`186.90 ms -> 32.56 ms`), and **124.05x** over 4-thread OpenMP CPU (**527.71x** over 1T CPU).

**After V5–V7, Amdahl's law dominates.** `hybrid` makes the kernel `6.09x` faster than `coarsened` (`22.996 -> 3.775 ms`), but E2E improves only `2.10x` (`32.56 -> 15.51 ms`). The fixed non-compute serial part—`H2D (3.18 ms) + transpose (0.64 ms) + D2H (8.55 ms) = 12.36 ms`—is now `~80%` of `hybrid`'s E2E time (`75.65%` PCIe alone). Copying the `200 MB` score matrix `S` back to host (`8.55 ms`) accounts for `~69%` of that overhead, capping even an infinitely fast zero-time kernel at `4038.67 / 12.36 ≈ 327x` over 4-thread OpenMP. `hybrid` reaches `260.38x` (`~80%` of the Amdahl ceiling; `1107.65x` vs 1T CPU). Further E2E gains must come from cutting the `200 MB` `S` transfer (e.g., returning only top-$k$ scores per query or overlapping chunked D2H copies with compute).

---

## 8. Arithmetic Intensity Analysis

For `Q=1000, D=50000, K=384`:
- **Total work:** $2 Q D K = 2 \times 1000 \times 50000 \times 384 = 3.84 \times 10^{10}$ FLOPs (`38.4 GFLOP`).
- **Assumptions:** Each FP32 value is `4 B`; `Q` (`1.54 MB`) fits in L4's `48 MiB` L2 cache while `D`/`D_T` (`76.8 MB`) exceeds L2 capacity and streams from DRAM.
- **Algorithmic minimum global traffic:** $4(QK + DK + QD) = 278.34\text{ MB} \implies \text{AI}_{\min} = 137.96\text{ FLOP/B}$.
- **Baseline (`baseline`):** Each of the $5\times 10^7$ threads issues $2K = 768$ global 4-byte reads (`3,072 B/thread`, `153.6 GB` total requested reads), giving an uncached read intensity of $\text{AI}_{\text{req}} = \frac{768\text{ FLOPs}}{3072\text{ B}} = 0.25\text{ FLOP/B}$. Even with L2 filtering most `Q` reads, uncoalesced stride-`K` reads of `D` fetch wasted cache sectors: `ncu` records `104.76 GB/s × 0.18498 s = 19.38 GB` DRAM traffic ($\text{AI}_{\text{DRAM}} \approx 1.98\text{ FLOP/B}$).
- **Final Optimized (`coarsened`, `32x128`, `BK=32`):** Each of the $32 \times 391 = 12{,}512$ blocks executes $12$ $K$-tiles, reading $(32\times 32 + 32\times 128)\times 4 = 20{,}480\text{ B}$ per tile (`245,760 B/block`, $\approx 3.075\text{ GB}$ total global reads):
  $$\text{AI}_{\text{coarsened, reads}} = \frac{3.84 \times 10^{10}\text{ FLOPs}}{3.075 \times 10^9\text{ B}} \approx 12.49\text{ FLOP/B}$$
  (`11.71 FLOP/B` including the `200 MB` write to `S`), closely matching `ncu`-measured DRAM traffic of `169.79 GB/s × 0.01875 s = 3.18 GB` ($\text{AI}_{\text{DRAM}} \approx 12.06\text{ FLOP/B}$). Shared-memory tiling + coarsening improved DRAM arithmetic intensity by **$6.1\times$** over `baseline` (`1.98 -> 12.06 FLOP/B`).
- **Register / warp tiling (`regtile`, `warptile`, `128x128` tiles):** The `391 x 8 = 3{,}128` blocks each read $K(BM+BN)\times 4 = 393{,}216\text{ B}$ ($\approx 1.23\text{ GB}$ requested). Q is only `1.54 MB` and stays in L2, but D_T (`76.8 MB`, larger than L2) is streamed from DRAM once per block row: $\lceil 1000/128 \rceil = 8$ times, or `614 MB`. Adding the `200 MB` write of S predicts $\approx 0.81\text{ GB}$, and `ncu` measures `254.45 GB/s × 3.74 ms = 0.95 GB` ($\text{AI}_{\text{DRAM}} \approx 40.4\text{ FLOP/B}$; `warptile`: `248.30 GB/s × 3.83 ms = 0.95 GB`, `40.4 FLOP/B`).
- **Final optimized (`hybrid`, `256x128` tile):** Doubling `BM` halves the D_T passes ($\lceil 1000/256 \rceil = 4$, `307 MB`), which predicts $\approx 0.51\text{ GB}$. `ncu` measures `177.88 GB/s × 3.27 ms = 0.58 GB`, so $\text{AI}_{\text{DRAM}} \approx 66.0\text{ FLOP/B}$. That is **$33\times$** the `baseline` and **$5.5\times$** `coarsened`, and the closest any kernel comes to the L4's `101 FLOP/B` ridge point (the algorithmic maximum is `137.96 FLOP/B`).

---

## 9. Achieved Bandwidth and Computational Throughput

From `results/multigpu.csv` (`1000x50000x384`, 1 GPU), `results/ncu_summary.log` (V0–V4), and `results/ncu_{regtile,warptile,hybrid}.log` (V5–V7) against NVIDIA L4 peaks (`300.05 GB/s` DRAM peak, `30,300 GFLOP/s` FP32 peak) and the measured D2D `cudaMemcpyAsync` copy ceiling (`229.84 GB/s`, `76.61%` of peak):

| Kernel | Median (ms) | GFLOP/s (% L4 Peak) | Min-Bytes BW (GB/s, % Peak / % Copy Ceiling) | `ncu` Measured DRAM BW (GB/s, % Peak) | Standalone Transpose BW |
| --- | --- | --- | --- | --- | --- |
| `baseline` | 175.4787 | 218.83 (0.72%) | 1.59 (0.53% / 0.69%) | 104.76 (34.95%) | N/A |
| `coalesced` | 46.0093 | 834.61 (2.75%) | 6.05 (2.02% / 2.63%) | 286.92 (95.72%) | 219.30 GB/s (73.10%) |
| `tiled` | 30.7957 | 1246.93 (4.12%) | 9.04 (3.01% / 3.93%) | 123.69 (41.26%) | 219.30 GB/s (73.10%) |
| `coarsened` | 22.9960 | 1669.86 (5.51%) | 12.10 (4.03% / 5.27%) | 169.79 (56.64%) | 219.30 GB/s (73.10%) |
| `miss` | 80.5118 | 476.95 (1.57%) | 3.46 (1.15% / 1.50%) | 34.21 (11.41%) | 219.30 GB/s (73.10%) |
| `regtile` | 5.0893 | 7545.27 (24.90%) | 54.69 (18.23% / 23.79%) | 254.45 (84.89%) | 219.30 GB/s (73.10%) |
| `warptile` | 4.6019 | 8344.46 (27.54%) | 60.48 (20.16% / 26.32%) | 248.30 (82.84%) | 219.30 GB/s (73.10%) |
| `hybrid` | **3.7745** | **10173.63 (33.58%)** | 73.74 (24.58% / 32.08%) | 177.88 (59.35%) | 219.30 GB/s (73.10%) |

The `30.3 TFLOP/s` FP32 peak assumes the `2.04 GHz` boost clock. Under sustained FP32 load the L4 runs much lower, and `ncu` profiles at `1.35 GHz`, where the peak is $58 \times 128 \times 2 \times 1.35\text{ GHz} = 20.0\text{ TFLOP/s}$. Measured against that clock, `ncu` reports `hybrid` at **`60%`** of FP32 peak (`38.4 GFLOP / 3.27 ms = 11.7 TFLOP/s`), `regtile` at `53%` and `warptile` at `50%`. On two GPUs, where each L4 runs half the work at a higher clock, `hybrid` reaches `23.35 TFLOP/s` aggregate (Section 14).

Notice why `coalesced` hits `286.92 GB/s` (above the `229.84 GB/s` D2D copy ceiling, which performs simultaneous reads and writes of `256 MiB`) yet achieves only `2.75%` of FP32 peak: its arithmetic intensity (`~3.08 FLOP/B`) lies deep in the memory-bound region below the L4's `101 FLOP/B` roofline ridge point. Raising AI to `12.06 FLOP/B` in `coarsened` lifts achieved FP32 compute to `1669.86 GFLOP/s` (`1937.50 GFLOP/s` in `ncu`), while remaining below the `101 FLOP/B` ridge point and paced by shared-memory/DRAM + SM execution (`74.47%` of peak SM/memory pipe).

---

## 10. Theoretical Occupancy Analysis

Queried L4 device limits (`./doc_sim --props`, `results/correctness.log`): `58` SMs, `1536` max threads/SM (`48` warps/SM, warp size `32`), `1024` max threads/block, `65,536` registers/SM & per block, `102,400 B` shared memory/SM (`49,152 B` default/block), and `16` blocks/SM max. Using `ptxas -v` (`results/ptxas_verbose.log`):

| Kernel | Block (`Warps/Blk`) | Regs/Thr (`Regs/Blk`) | Smem/Blk | Max Blks (Thr / Reg / Smem) | Active Blks/SM (`Warps/SM`) | Theoretical Occ (`Warps/48`) | Achieved Occ (`ncu`) | Limiting Resource |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` | 256 (8) | 38 (9,728) | 0 B | 6 / 6 / — | 6 (48) | **100.0%** | 97.87% | Max threads/SM (`1536`) & regs |
| `coalesced` | 256 (8) | 40 (10,240) | 0 B | 6 / 6 / — | 6 (48) | **100.0%** | 79.86% | Max threads/SM (`1536`) & regs |
| `tiled` | 1024 (32) | 36 (36,864) | 8,320 B | 1 / 1 / 12 | 1 (32) | **66.7%** | 65.28% | Block size (`1024` > `1536/2`) |
| `coarsened` | 1024 (32) | 54 (55,296) | 20,608 B | 1 / 1 / 4 | 1 (32) | **66.7%** | 65.13% | Block size (`1024`) & regs (`55,296`) |
| `miss` | 128 (4) | 255 (32,640) | 32,864 B | 12 / 2 / 3 | 2 (8) | **16.7%** | 16.62% | Registers (`255/thr` -> max 2 blks) |
| `regtile` | 256 (8) | 127 (32,512) | 8,320 B | 6 / 2 / 7 | 2 (16) | **33.3%** | 33.04% | Registers (`127/thr`) |
| `warptile` | 256 (8) | 115 (29,440) | 8,320 B | 6 / 2 / 7 | 2 (16) | **33.3%** | 33.15% | Registers |
| `hybrid` | 512 (16) | 128 (65,536) | 24,832 B | 3 / 1 / 1 | 1 (16) | **33.3%** | 33.32% | Registers (`128 × 512` = whole RF) & smem (2 stages) |

Register counts come from `results/ptxas_verbose.log` (float4 path, `0` spills), and block limits and achieved occupancy from `results/ncu_summary.log` and `results/ncu_{regtile,warptile,hybrid}.log`. `warptile`/`hybrid` use `__launch_bounds__(threads, 512/threads)` to cap registers at 128/thread. These three kernels run at half the occupancy of `coarsened` (`33.3%` vs `66.7%`) yet are `4.5–6.1x` faster. Each thread keeps 64 independent accumulators, so instruction-level parallelism replaces warp-level parallelism: executed IPC is `2.41–2.82` vs `0.97`. `ncu` still notes that 4 warps/scheduler limit latency hiding, which is why `hybrid` (1 block/SM) needs double buffering to avoid idling at every `__syncthreads`.

High occupancy (`100%`) did not make `baseline` fast because warps stalled on uncoalesced global loads; `coarsened` (`66.7%` theoretical, `65.13%` achieved) ran `7.63x` faster because 32 warps/SM plus 4-way FMA ILP hid shared-memory latency. Only when `miss` collapsed occupancy to `16.7%` (8 warps/SM) with heavy spilling did occupancy starve the SMs.

---

## 11. Bottleneck Identification (Nsight Compute Evidence)

From `ncu --set full` (`results/ncu_summary.log`):
- **`baseline` — Memory-bound (L1/TEX sector amplification):** `Memory Throughput = 97.28%` and `L1/TEX Cache Throughput = 97.30%`, while `DRAM Throughput = 34.95%` (`104.76 GB/s`) and `SM Throughput = 11.84%` (`IPC = 0.11`). Stride-`K` reads of `D` saturate the L1/TEX LSU pipeline with wasted cache sectors.
- **`coalesced` — Memory-bound (DRAM bandwidth ceiling):** Transposing `D -> D_T` drops `L1/TEX` to `52.89%`, shifting the bottleneck directly to off-chip DRAM at **`95.72%` DRAM Throughput (`286.92 GB/s`)** while SM utilization rises to `52.88%` (`IPC = 0.74`).
- **`tiled` — Balanced SM & shared-memory LSU pipe:** Shared-memory reuse cuts DRAM utilization to `41.26%`, moving both `SM Throughput` and `Memory/L1/TEX` to **`80.49%` / `80.80%`** (`IPC = 0.76`).
- **`coarsened` — Well-balanced SM & memory/shared-memory:** Cutting shared loads per FMA from `2.0` to `1.25` raises `Executed IPC` to **`0.97`** with `SM = 74.47%`, `Memory = 74.47%`, `L1/TEX = 74.72%`, `DRAM = 56.64%`, and `0` spills (`ncu` note: *"Compute and Memory are well-balanced"*).

From `results/ncu_{regtile,warptile,hybrid}.log` (same `ncu --set full` settings, `1000x50000x384`):
- **`regtile` — DRAM-bound:** Register tiling removes the shared-memory bottleneck (`L1/TEX` `74.72% -> 52.54%`) and raises `Executed IPC` to **`2.41`** (`SM = 59.76%`). DRAM then becomes the limiter at **`84.89%` (`254.45 GB/s`)**. `ncu`: *"utilizing greater than 80.0% ... Start by analyzing DRAM"*.
- **`warptile` — Still DRAM-bound:** `DRAM = 82.84%`, `L1/TEX = 50.04%`, `SM = 56.32%`, `IPC = 2.27`. The smaller warp footprint lowers shared-memory traffic, but that was no longer the bottleneck, so runtime did not improve (Section 12).
- **`hybrid` — Compute-bound (FMA pipe):** The `256`-row tile cuts DRAM to **`59.35%`** (`177.88 GB/s`) and moves the bottleneck onto the SM: `SM = 69.54%`, `Executed IPC = 2.82`, `L1/TEX = 58.52%`. `ncu`: *"Compute is more heavily utilized than Memory"* and *"FMA is the highest-utilized pipeline (60.6%)"*. The top remaining stall is *"not selected"* (2.3 cycles/warp), a sign that issue bandwidth, not memory, is now the limit.

---

## 12. Unsuccessful Optimizations (`miss`, warp tiling alone, `BK=16` double buffering)

An aggressive-coarsening sweep on the L4 (`1000x50000x384`, documented in `src/kernel_coarsened.cu`) revealed that moderate over-coarsening did **not** hurt on Ada (`sm_89`):
- `C=16` (`<16,16,16,16>`): `72` regs, `0` spills, `50.0%` occ $\to$ `24.42 ms`
- `C=32` (`<16,16,16,32>`): `96` regs, `0` spills, `33.3%` occ $\to$ `22.82 ms`
- `C=64` (`<16,8,16,64>`): `127` regs, `0` spills, `33.3%` occ $\to$ `23.15 ms`
- `C=128` (`<8,4,16,128>`): `168` regs, `0` spills, `25.0%` occ $\to$ `27.01 ms` (occupancy loss starts hurting)
- `C=256` (`<8,2,16,256>`, final `miss`): **`255` registers/thread (hardware max), `120 B` stack frame, `248 B` spill stores/loads, `32,864 B` smem, `16.67%` theoretical / `16.62%` achieved occupancy $\to$ `80.67 ms` (`3.45x` slower than `coarsened`)**.

`ncu` confirms `miss` triggered **`80,515,500` local-memory spilling requests (`80.52 MB`)**, accounting for **`51.01%` of all L1/TEX sectors**, dropping `Executed IPC` to `0.33` and `SM Throughput` to `19.05%`.

**Two more changes that did not help:**
- **Warp tiling alone (`warptile`, V6).** Porting the Lab 3 v4 warp-tiled kernel cut the shared-memory wavefronts per FMA by `1.5x` (`L1/TEX` `52.54% -> 50.04%`). At locked `ncu` clocks, however, it ran `2%` *slower* than `regtile` (`3.74 -> 3.83 ms`), and `gemm_bench` (`5.25` vs `5.12 ms`) and `doc_sim` (`5.09` vs `4.60 ms`) agree to within their IQRs. The hypothesis targeted shared-memory bandwidth, but `ncu` showed `regtile` was already DRAM-bound (`84.89%`). Profiling the actual bottleneck first redirected the next step (V7) to DRAM traffic.
- **Double buffering with `BK=16`.** On a `128x128` tile, two shared-memory stages at `BK=16` need 16 staging registers per thread. Under the 128-register cap they spill (`104–176 B`), making the kernel **`20%` slower** (`5.06 -> 6.08 ms`; `4096x32768x384`: `13.61 -> 16.75 ms`, `results/gemm_bench.log`). Double buffering helped only where it fit without spills (`BK=8`), and mainly at 1 block/SM, where no second block can hide a barrier.

---

## 13. Library Comparison (cuBLAS) and Tile-Size Sweep

`bench/gemm_bench.cu` is a separate tool, not part of `doc_sim`. It runs the hand-written kernels and cuBLAS `cublasSgemm` (`12.8.4`, strict FP32: `CUBLAS_DEFAULT_MATH` and `CUBLAS_PEDANTIC_MATH`, `NVIDIA_TF32_OVERRIDE=0`) on the same data, after checking each result against the FP64 reference. It also sweeps the V6/V7 template: an 18-configuration grid ($BM \times BN \in$ {`64x64`, `128x64`, `64x128`, `128x128`, `256x128`, `128x256`} × $BK \in \{4,8,16\}$), plus a 16-configuration "combo" group that crosses lane layout (`wt` warp tile vs `rt` `regtile` split) with 1 vs 2 shared-memory stages (`_db`). Results are medians over `15` reps after `5` warmups (`results/gemm_bench.log`/`.csv`):

| Size | `coarsened` | `regtile` | `warptile` | `hybrid` | Best template config | cuBLAS SGEMM | `hybrid` / best vs cuBLAS |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `97x211x131` | 0.0348 | 0.0237 | 0.0287 | 0.0389 | `wt_64x64_bk4` 0.0195 | 0.0092 | 23.7% / 47.4% |
| `1000x50000x384` | 23.3492 | 5.2500 | 5.1200 | **4.3940** | `wt_256x128_bk16` 4.1646 | 4.7523 | **108.2% / 114.1%** |
| `4096x32768x384` | 54.4901 | 14.5889 | 13.7953 | 12.5061 | `wt_256x128_bk16` 12.1876 | 12.2962 | **98.3% / 100.9%** |

- **The hand-written kernels reach cuBLAS-level FP32 performance at realistic sizes.** `hybrid` reaches `98–108%` of cuBLAS SGEMM, and the best sweep configuration `101–114%`. At the default size cuBLAS itself varies (`IQR 0.96 ms`; pedantic mode `4.56 ms`), so treat this as parity rather than a clear win. On tiny inputs, cuBLAS is `2x` faster: its kernel selection uses small tiles that fill more SMs.
- **Combining methods: the measured effect of each switch** (`1000x50000x384`):
  - **Bigger block tile.** `128x128 -> 256x128` at `BK=8`: `5.48 -> 4.85 ms`. This is the D_T DRAM-traffic effect from Section 8.
  - **Double buffering.** On the `256x128` tile it helps: `4.89 -> 4.30 ms` (`-12%`). On `128x128`, where 2 blocks/SM already hide barriers, it slightly hurts: `5.27 -> 5.52 ms`.
  - **Larger `BK` on single-stage `256x128`.** `BK=16` is the fastest configuration overall (`4.16 ms`): it halves the barriers per K as double buffering does, without needing staging registers.
  - **Lane layout.** The warp-tile and `regtile` layouts are within `1–2%` in every configuration.
- **The best L4 configuration differs from the development GPU.** `hybrid` (`256x128x8`, 2 stages) was picked from RTX 3070 measurements. On the L4, single-stage `256x128x16` is `5%` faster at the default size and `3%` faster at `4096x32768x384`. It is the natural next variant to promote.

---

## 14. Multi-GPU Strong Scaling (Optional Extension — 2× NVIDIA L4)

Using `--gpus 2` (`src/main.cu`, `scripts/run_multigpu.sh`), query rows $Q$ are partitioned evenly across 2 NVIDIA L4 GPUs (`results/multigpu.csv`, `results/multigpu.log`) while $D$ is replicated on each GPU, and both GPUs execute concurrently via OpenMP host threads (`num_threads(2)`) and per-GPU CUDA streams.

- **2-GPU Correctness & Memory Safety:** All 8 kernels (V0–V7) passed `97x211x131` (`2.069e-07`), `1000x5000x300` (`3.098e-07`), unseen `513x12345x257, seed=42` (`2.871e-07`), `1000x50000x384` (`3.510e-07`), and `4096x32768x384` (`3.508e-07`), and `compute-sanitizer --tool memcheck` on `97x211x131` with `--gpus 2` reported **`ERROR SUMMARY: 0 errors`** across all 8 kernels (`results/multigpu.log`).

| Workload | Kernel | `T1` Kernel (ms) | `T2` Kernel (ms) | Kernel Speedup | Kernel Eff. | `T1` E2E (ms) | `T2` E2E (ms) | E2E Speedup | E2E Eff. | Comm. Fraction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1000x50000x384` | `baseline` | 175.48 | 87.20 | 2.01x | 100.6% | 186.90 | 97.64 | 1.91x | 95.7% | 11.61% |
| `1000x50000x384` | `coalesced` | 46.01 | 22.21 | 2.07x | 103.6% | 56.53 | 33.58 | 1.68x | 84.2% | 32.91% |
| `1000x50000x384` | `tiled` | 30.80 | 15.66 | 1.97x | 98.3% | 41.17 | 25.73 | 1.60x | 80.0% | 43.54% |
| `1000x50000x384` | `coarsened` | 23.00 | 11.76 | 1.96x | 97.8% | 32.56 | 21.21 | 1.54x | 76.8% | 52.39% |
| `1000x50000x384` | `regtile` | 5.09 | 1.87 | 2.73x* | 136.3%* | 15.94 | 13.64 | 1.17x | 58.4% | 81.46% |
| `1000x50000x384` | `warptile` | 4.60 | 1.96 | 2.35x* | 117.6%* | 16.07 | 13.63 | 1.18x | 59.0% | 81.16% |
| `1000x50000x384` | `hybrid` | 3.77 | **1.64** | 2.30x* | 114.8%* | 15.51 | **13.31** | 1.17x | 58.3% | 82.57% |
| `4096x32768x384` | `baseline` | 462.08 | 231.20 | 2.00x | 99.9% | 487.75 | 252.95 | 1.93x | 96.4% | 8.60% |
| `4096x32768x384` | `coalesced` | 87.46 | 43.26 | 2.02x | 101.1% | 102.91 | 57.45 | 1.79x | 89.6% | 38.04% |
| `4096x32768x384` | `tiled` | 79.26 | 39.07 | 2.03x | 101.4% | 100.61 | 59.13 | 1.70x | 85.1% | 37.46% |
| `4096x32768x384` | `coarsened` | 54.21 | 27.32 | 1.98x | 99.2% | 75.16 | 46.65 | 1.61x | 80.6% | 47.81% |
| `4096x32768x384` | `regtile` | 13.41 | 6.94 | 1.93x | 96.6% | 35.13 | 25.45 | 1.38x | 69.0% | 79.73% |
| `4096x32768x384` | `warptile` | 13.49 | 6.81 | 1.98x | 99.0% | 35.25 | 25.76 | 1.37x | 68.4% | 79.78% |
| `4096x32768x384` | `hybrid` | 11.72 | **5.93** | **1.97x** | **98.7%** | 34.14 | **24.73** | **1.38x** | **69.0%** | 81.59% |

\* The superlinear speedups at `1000x50000x384` are a clock artifact, not real scaling. The single-GPU V5–V7 medians are inflated by the L4 lowering its clock under sustained near-peak load (IQR `0.91–1.28 ms`; measured against the 1-GPU minima `3.64 / 3.73 / 3.13 ms`, the speedup is `1.91–1.95x`). On the larger size, which runs long enough to settle, scaling is linear again (`1.93–1.98x`). With the kernel this fast, the replicated `76.8 MB` H2D and the `200 MB` D2H dominate (`~80–83%` of 2-GPU E2E). E2E scaling therefore drops to `58–69%`, though `hybrid` on 2 GPUs still gives the best E2E of the project: **`408.04x`** over 4-thread OpenMP on `4096x32768x384` (`1820.53x` over 1 thread, reaching `23.35 TFLOP/s` aggregate on `1000x50000x384` and `17.37 TFLOP/s` on `4096x32768x384`).

---

## 15. Reproducibility, Group Contributions, and AI Disclosure

- **Reproducibility:** Run `make test` (`scripts/run_correctness.sh`), `bash scripts/run_benchmarks.sh`, and (on 2+ GPUs) `bash scripts/run_multigpu.sh` with CUDA `12.8+`. `make bench && NVIDIA_TF32_OVERRIDE=0 ./gemm_bench` runs the cuBLAS comparison and the sweep. `sbatch scripts/sbatch_script.sh` runs the full HiPerGator L4 suite, including `ptxas -v` and `ncu` profiling. All raw logs and CSVs are consolidated under `results/`: `correctness.log`, `sanitizer_memcheck.log`, `benchmarks.{csv,log}`, `multigpu.{csv,log}`, `gemm_bench.{csv,log}`, `ptxas_verbose.log`, `ncu_summary.log`, and `ncu_{regtile,warptile,hybrid}.log`.
- **Group Contribution Statement:** Krishiv Agarwal built the initial framework and baseline pipeline:
  - the problem choice and deterministic data generator (`src/common.cuh`)
  - the FP64 CPU reference and global relative-L2 correctness check (`src/reference.hpp`)
  - the unified CLI and benchmarking harness (`src/main.cu`)
  - V0–V4 kernels (`baseline`, `coalesced`, `tiled`, `coarsened`, `miss`)
  - the multi-GPU strong-scaling extension
  - the correctness, benchmark, and multi-GPU automation scripts
  - the baseline V0–V4 L4 measurements and Nsight Compute profiling

  Colin Keller built the high-performance extensions and library comparison:
  - the `regtile` (V5), `warptile` (V6, ported from his Lab 3 v4 kernel), and `hybrid` (V7) kernels (`src/warptile.cuh`, `src/kernel_*.cu`)
  - the `gemm_bench` cuBLAS comparison and tile-size sweep (`bench/gemm_bench.cu`)
  - the HiPerGator batch script (`scripts/sbatch_script.sh`) and consolidated V0–V7 L4 runs
  - the V5–V7 sections of `REPORT.md` and `README.md`

  File-level ownership is listed in `CONTRIBUTIONS.md`.
- **AI-Use Disclosure:** Each member's tool, what it contributed and how it was verified are listed in Section 12 of `README.md`.
