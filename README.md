# CUDA Document Similarity Scoring (`SemanticSearchCUDA`)

EEL 4930 / EEL 5934 (Intro to GPU Computing, Fall 2026, University of Florida) final project: hand-written CUDA kernels and a deterministic verification and benchmarking harness for all-pairs cosine similarity scoring between query and document embeddings on a single NVIDIA L4 GPU (`sm_89`).

## 1. Project Overview & Workload Relevance

Given $Q$ L2-normalized query embeddings $Q \in \mathbb{R}^{Q \times K}$ and $D$ L2-normalized document embeddings $D \in \mathbb{R}^{D \times K}$, all-pairs cosine similarity reduces to the matrix product:

$$S = Q D^T \in \mathbb{R}^{Q \times D}, \qquad S_{i,j} = \sum_{k=0}^{K-1} Q_{i,k} \, D_{j,k}.$$

- **Practical AI/ML relevance:** Dense embedding similarity scoring is the computational core of vector databases, semantic search engines, recommendation systems, and Retrieval-Augmented Generation (RAG) pipelines, where incoming user queries must be scored against tens of thousands to millions of stored document embeddings.
- **Why this workload suits GPU acceleration:** Each of the $Q \cdot D$ output scores (e.g., $5 \times 10^7$ scores for $Q=1000, D=50000$) is an independent length-$K$ dot product ($2 Q D K$ FLOPs). This massive data parallelism maps directly onto thousands of GPU threads, while row-wise reuse of $Q$ and column-wise reuse of $D^T$ allow shared memory and registers to dramatically reduce off-chip DRAM traffic.
- **Computational hot path:** Computing $S = Q D^T$ (plus the layout transpose $D \to D^T$ when used) dominates runtime. All hot-path GPU kernels are hand-written in CUDA C++ without cuBLAS, cuDNN, Thrust matmul, or PyTorch.

Implemented variants:
- `baseline` (V0): Naive row-major baseline (`D` read with stride `K`).
- `transpose` + `coalesced` (V1): Shared-memory padded transpose (`D -> D_T`) + coalesced global reads on `D_T`.
- `tiled` (V2): `32x32` shared-memory tiling (`Qs` and `Ds`).
- `coarsened` (V3): `32x128` shared-memory tiling + 4-column register thread coarsening.
- `miss` (V4): Intentional negative-result over-coarsening experiment (`C=256`, 255 regs/thread, local-memory spills).
- `regtile` (V5): `128x128` shared-memory tiling + `8x8` 2D register tiling per thread (`BK=8`, 256 threads), 128-bit `float4` shared/global accesses when `K % 4 == 0` and `D % 4 == 0` (scalar bounds-checked path otherwise). Cuts shared loads/FMA from `1.25` (`coarsened`) to `0.25`.
- `warptile` (V6): Warp tiling, ported from Colin's Lab 3 (MLP option) v4 kernel: `128x128` block tile, `64x32` warp tile, lanes laid out `8x4`, each thread owning `2x2` sub-tiles of `4x4` (64 outputs). Same `0.25` shared loads/FMA as `regtile`, but a warp reads `8 + 4` instead of `4 + 32` distinct `float4`s from shared memory per k-step (~1.5x less shared-memory bandwidth). Same float4/scalar paths as `regtile`. Template in `src/warptile.cuh`, shared with the sweep in `bench/gemm_bench.cu`.
- `hybrid` (V7): Combines all of the above with one new method: `256x128` block tile, `BK=8`, 512 threads, `warptile`'s warp/lane layout, `regtile`'s 8x8 register tile and float4 paths, plus double-buffered shared memory (2 stages; the global loads of tile t+1 are staged in 8 registers while tile t is computed, one `__syncthreads` per k-step). The bigger tile doubles global reuse but only fits 1 block/SM, so without double buffering each barrier idles the SM; with it the bigger tile pays off. Same template as `warptile` (`kStages = 2`).

Separate measurement tool (not part of `doc_sim`): `make bench` builds `./gemm_bench`, which runs `coarsened`, `regtile`, `warptile`, `hybrid`, an 18-configuration sweep of `warptile` (block tile `BM x BN` in `{64x64, 128x64, 64x128, 128x128, 256x128, 128x256}` × `BK` in `{4, 8, 16}`), a 16-configuration "combo" group that crosses lane layout (`wt_*` warp tile vs `rt_*` regtile split) with 1 vs 2 shared-memory stages (`_db`) on the best tile sizes, and cuBLAS `cublasSgemm` on the same data. cuBLAS serves only as an external performance ceiling ("trusted library used only inside the test"); it runs in strict FP32 (`CUBLAS_DEFAULT_MATH` and `CUBLAS_PEDANTIC_MATH`, with `NVIDIA_TF32_OVERRIDE=0`) and is never linked into `doc_sim`. Every result is checked against an FP64 CPU reference before it is timed.

## 2. Workload and Data Generation

Data generation in [src/common.cuh](src/common.cuh) is fully deterministic and independent of OpenMP thread count:
- **Counter-based PRNG:** A SplitMix64 counter-based generator keyed by `(seed, stream, index)` produces identical floating-point values for any thread schedule.
- **Gaussian vectors & L2 normalization:** Each row of $Q$ and $D$ is drawn from standard normal variates (Box-Muller in FP64) and L2-normalized in FP64 before rounding to FP32.
- **Planted near-duplicate structure:** Random unit vectors in high dimension $K$ have dot products concentrated near $0$. To create realistic similarity structure, ~5% of documents (selected deterministically when `u < 0.05` on a dedicated stream) are generated near a seeded random query $m$:
  $$d_j = \operatorname{normalize}(Q_m + 0.3 \cdot \eta_j), \qquad \eta_j \sim \mathcal{N}(0, I_K).$$
  The remaining ~95% of documents are independent normalized Gaussian vectors.

## 3. Data Layout and Precision Declaration

- **Layouts (row-major):**
  - `Q`: `Q x K`
  - `D`: `D x K` (one document per row, the natural embedding-store layout)
  - `D_T`: `K x D` (transposed document matrix produced by `launch_transpose`)
  - `S`: `Q x D`
- **Declared Precision & Compiler Flags:**
  - **FP32 only** on the GPU (`float` inputs, `fmaf` accumulation, `float` outputs).
  - **Prohibited flags/modes:** NO `--use_fast_math`, NO TF32, NO FP16.
  - **Build flags:** `-O3 -arch=sm_89 -std=c++17 -lineinfo -Xcompiler "-fopenmp -Wall -Wextra"`.
  - **Toolkit tested at build time:**
    ```text
    nvcc: NVIDIA (R) Cuda compiler driver
    Cuda compilation tools, release 12.8, V12.8.93
    ```

## 4. Environment, Build, and Reproduction Commands

### Hardware & Environment Modules
- **Target GPU:** Single NVIDIA L4 (Ada Lovelace, Compute Capability `8.9`, 58 SMs, 22.03 GiB VRAM, 300.05 GB/s theoretical memory BW, 30.3 TFLOPS FP32 peak).
- **CUDA Toolkit / Driver:** CUDA `12.8` (`V12.8.93`), NVIDIA Driver `580.178.04` (CUDA driver API `13.2`), GCC `11.5.0`.
- **Environment setup (UF HiPerGator L4 node):**
  ```bash
  # On a GPU allocation (e.g., salloc --gpus=1 --cpus-per-task=4 --mem=16gb)
  module load cuda/12.8.1   # or: export PATH=/apps/compilers/cuda/12.8.1/bin:$PATH
  export OMP_NUM_THREADS=4
  ```

### Build Commands
```bash
cd SemanticSearchCUDA

# Release build (-O3 -lineinfo -arch=sm_89 -std=c++17 -Xcompiler "-fopenmp -Wall -Wextra")
make

# Debug build (-G -g, no -O3)
make debug

# Remove compiled binary and object files
make clean
```

### Exact Run, Correctness, Sanitizer, Benchmark, and Profiling Commands
```bash
# 1. Automated correctness suite (build + 3 sizes x 2 seeds + memcheck + --inject-bug + --props/--copy-bench)
make test
# (Equivalent to: bash scripts/run_correctness.sh)

# 2. Regenerate all 4 benchmark CSVs (results/bench_*.csv)
bash scripts/run_benchmarks.sh

# 3. Run baseline vs. individual optimized kernels on default size (1000x50000x384, seed=1)
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel baseline  --warmup 5 --reps 15
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel coalesced --warmup 5 --reps 15
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel tiled     --warmup 5 --reps 15
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel coarsened --warmup 5 --reps 15
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel miss      --warmup 5 --reps 15

# 4. Run all kernels with device properties, D2D copy ceiling, and CSV export
./doc_sim --props --copy-bench --Q 1000 --D 50000 --K 384 --seed 1 --kernel all --csv results/benchmarks.csv

# 5. Test arbitrary/unseen problem dimensions and seeds
./doc_sim --Q 513 --D 12345 --K 257 --seed 42 --kernel all

# 6. CPU FP64 reference only (works even without a GPU)
./doc_sim --Q 97 --D 211 --K 131 --seed 1 --kernel cpu

# 7. Compute Sanitizer memory safety check on ragged non-multiple size
compute-sanitizer --tool memcheck ./doc_sim --Q 97 --D 211 --K 131 --kernel all --reps 3 --warmup 1

# 8. Intentional bug-injection check (must fail with non-zero exit code)
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel baseline --warmup 1 --reps 3 --inject-bug

# 9. Nsight Compute profiling per kernel (writes results/ncu_<kernel>.ncu-rep and .log)
ncu --set full --kernel-name baseline_kernel        --launch-skip 2 --launch-count 1 -f -o results/ncu_baseline  ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel baseline  --reps 3 --warmup 1
ncu --set full --kernel-name coalesced_kernel       --launch-skip 2 --launch-count 1 -f -o results/ncu_coalesced ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel coalesced --reps 3 --warmup 1
ncu --set full --kernel-name tiled_kernel           --launch-skip 2 --launch-count 1 -f -o results/ncu_tiled     ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel tiled     --reps 3 --warmup 1
ncu --set full --kernel-name coarsened_tiled_kernel --launch-skip 2 --launch-count 1 -f -o results/ncu_coarsened ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel coarsened --reps 3 --warmup 1
ncu --set full --kernel-name coarsened_tiled_kernel --launch-skip 2 --launch-count 1 -f -o results/ncu_miss      ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel miss      --reps 3 --warmup 1
ncu --import results/ncu_<kernel>.ncu-rep --page details > results/ncu_summary.log

# 10. Multi-GPU strong-scaling experiment (1 GPU vs 2 GPUs, fixed workload)
bash scripts/run_multigpu.sh
# Or run directly on 2 GPUs:
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --gpus 2 --kernel all --csv results/multigpu.csv
```

## 5. CLI Options

| Option | Default | Description |
| --- | --- | --- |
| `--Q <int>` | `1000` | Number of query vectors (`>= 1`). |
| `--D <int>` | `50000` | Number of document vectors (`>= 1`). |
| `--K <int>` | `384` | Embedding dimension (`>= 1`). |
| `--seed <uint64>` | `1` | Deterministic RNG seed. |
| `--kernel <name>` | `all` | Kernel to run: `cpu`, `baseline`, `coalesced`, `tiled`, `coarsened`, `regtile`, `warptile`, `hybrid`, `miss`, or `all`. |
| `--warmup <int>` | `5` | Number of warmup launches before timing (`>= 0`). |
| `--reps <int>` | `15` | Number of timed repetitions (`>= 1`). |
| `--verify-rows <int>` | `0` (auto) | Number of query rows checked against FP64 CPU reference (`0` = automatic policy). |
| `--gpus <int>` | `1` | Number of GPUs for data-parallel splitting across query rows `Q` (`>= 1`). |
| `--inject-bug` | off | Zeroes the last 7 columns of `S` after kernel launch to verify failure detection. |
| `--copy-bench` | off | Measures D2D `cudaMemcpyAsync` bandwidth (`2*bytes/time`) as the practical copy ceiling. |
| `--props` | off | Prints `cudaDeviceProp` fields and CUDA runtime/driver versions for occupancy & roofline analysis. |
| `--csv <path>` | none | Appends one summary CSV row per kernel run to `<path>`. |
| `--help`, `-h` | — | Prints CLI usage and exits `0`. |

## 6. Correctness Verification

- **Metric:** Global relative L2 norm over the compared output region against a blocked FP64 CPU reference ([src/reference.hpp](src/reference.hpp)):
  $$\text{rel\_err} = \frac{\|S_{\text{gpu}} - S_{\text{ref}}\|_2}{\|S_{\text{ref}}\|_2} \le 10^{-4}.$$
- **Why $10^{-4}$ is justified:** Input vectors are L2-normalized and converted from FP64 to FP32 before GPU execution, introducing $\mathcal{O}(\varepsilon_{\text{fp32}}) \approx 1.2 \times 10^{-7}$ per element. Across $K$ FMA accumulations (e.g., $K = 384 \text{--} 4096$), floating-point rounding error grows at most like $\mathcal{O}(\sqrt{K} \, \varepsilon_{\text{fp32}}) \approx 10^{-6}\text{--}10^{-5}$, while near-zero dot products between orthogonal random vectors mean $\|S_{\text{ref}}\|_2$ is well-conditioned due to both the $1/\sqrt{K}$ variance floor and the 5% planted near-duplicates. A $10^{-4}$ relative L2 threshold leaves comfortable margin above FP32 accumulation noise while immediately catching indexing, stride, normalization, or missing-boundary bugs.
- **`--verify-rows` subset policy:** When $Q \cdot D \cdot K \le 4 \times 10^9$ (and `--verify-rows` is not overridden), all $Q$ rows are verified (`full` mode). For larger hidden problem sizes, a deterministic seeded subset of 256 rows (`subset` mode) is verified so the FP64 CPU reference finishes promptly without timing out; `rel_err` is computed strictly over those rows.
- **Test matrix & sanitizers ([scripts/run_correctness.sh](scripts/run_correctness.sh)):**
  - Sizes `97x211x131`, `1000x5000x300`, and `4096x32768x384` across seeds `1` and `2`.
  - `compute-sanitizer --tool memcheck` on ragged `97x211x131` asserting `0 errors`.
  - `--inject-bug` on `1000x5000x384` zeroes the last 7 columns of $S$, yielding $\text{rel\_err} \approx \sqrt{7/50000} \approx 1.18 \times 10^{-2} \gg 10 \times 10^{-4}$, and exits non-zero with `"check detected injected bug"`.

## 7. Timing and Performance Methodology

- **Kernel-only timing:** `cudaEvent_t` around a single kernel launch per repetition, with `cudaDeviceSynchronize()` before `cudaEventElapsedTime`, preceded by `--warmup` launches. Reports median, min, max, and IQR (`Q3 - Q1`). All speedups use the median.
- **End-to-end (E2E) timing & Amdahl's law:** Measures `H2D(Q, D) + transpose (if needed) + kernel + D2H(S)` via CUDA events and compares against both single-thread and OpenMP full-$Q$ CPU reference times. The gap between kernel-only speedup and E2E speedup quantifies PCIe transfer and layout-transform serialization via Amdahl's law.
- **Roofline & copy ceiling:** From median kernel time $t$, derived metrics are:
  - $\text{FLOPs} = 2 Q D K$
  - $\text{MinBytes} = 4 (Q K + D K + Q D)$
  - Arithmetic intensity $\text{AI} = \text{FLOPs} / \text{MinBytes}$
  - Achieved GFLOP/s vs. L4 FP32 peak (`30.3 TFLOPS`) and achieved GB/s (min-bytes basis) vs. L4 datasheet peak (`300 GB/s`) and the `--copy-bench` D2D ceiling.

## 8. Baseline Definition

The `baseline` kernel ([src/kernel_baseline.cu](src/kernel_baseline.cu)) assigns one thread per output score $S_{i,j}$ using a `32 x 8` (256-thread) 2D block on the natural row-major layouts $Q (Q \times K)$ and $D (D \times K)$:
- `threadIdx.x` maps to document column `j` and `threadIdx.y` maps to query row `i`.
- Writes to `S[i*D + j]` are coalesced, and reads from `Q[i*K + k]` are broadcast across the warp.
- Reads from `D[j*K + k]` step by stride `K` across adjacent threads in a warp (uncoalesced), because documents are stored one row per document.

This is the simplest correct CUDA implementation for the natural embedding-store layout and is **not** artificially handicapped (it uses `fmaf`, `__restrict__`, a `32 x 8` warp-aligned block, and zero redundant memory operations).

## 9. Kernel Registry & Modular Architecture

All kernel variants share the fixed launch and occupancy interface in [src/kernels.cuh](src/kernels.cuh) and are registered in `kRegistry` inside [src/main.cu](src/main.cu). Each kernel file exports:
- `launch_<name>(...)` (returning `true` on launch),
- `blocks_per_sm_<name>()` via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, and
- `threads_per_block_<name>()` so [src/main.cu](src/main.cu) can report theoretical occupancy consistently across all kernels without modifying the harness.

## 10. Results

Measured on NVIDIA L4 (`c0604a-s6`, Slurm job `53436421`, 4-core CPU host with `OMP_NUM_THREADS=4`).

### L4 Hardware & Copy Ceiling (`--props --copy-bench`)

| Metric | Value | Notes |
| --- | --- | --- |
| Device / Compute Capability | NVIDIA L4 (`8.9`) | `c0606a-s11` |
| SM Count / L2 Size | 58 SMs / 48.00 MiB | 1536 max threads/SM, 22.03 GiB VRAM |
| Theoretical Memory BW | 300.05 GB/s | 6251.00 MHz × 192-bit bus |
| Measured D2D Copy Ceiling | 230.56 GB/s | 76.85% of 300 GB/s peak (from `results/run1/benchmarks.csv`) |
| CUDA Runtime / Driver | 12.8 / 13.2 | Driver 580.178.04 |

### Default L4 Kernel Performance (`Q=1000, D=50000, K=384, seed=1`, `warmup=5, reps=15`)

From [results/run1/benchmarks.csv](results/run1/benchmarks.csv). CPU reference (`subset` 256 of 1000 rows): estimated full-Q 1T = `17792.0 ms`, OMP (4 threads) = `3652.41 ms`.

| Kernel | Check (`rel_err`) | Kernel Median (ms) | Kernel IQR (ms) | Speedup vs Baseline | E2E Median (ms) | E2E vs CPU (1T / OMP) | Achieved GFLOP/s (% L4) | Min-Bytes BW (GB/s, % Peak / % Copy) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` | PASS (`3.510368e-07`) | 174.5377 | 1.7404 | 1.00x | 184.0884 | 96.65x / 19.84x | 220.01 (0.73%) | 1.59 (0.53% / 0.69%) |
| `coalesced` | PASS (`3.510368e-07`) | 47.4235 | 2.4387 | 3.68x | 56.9585 | 312.37x / 64.12x | 809.73 (2.67%) | 5.87 (1.96% / 2.55%) |
| `tiled` | PASS (`3.510368e-07`) | 31.0333 | 0.6539 | 5.62x | 41.7063 | 426.60x / 87.57x | 1237.38 (4.08%) | 8.97 (2.99% / 3.89%) |
| `coarsened` | PASS (`3.510368e-07`) | 22.9808 | 0.0491 | 7.59x | 33.6968 | 528.00x / 108.39x | 1670.96 (5.51%) | 12.11 (4.04% / 5.25%) |
| `miss` | PASS (`3.510368e-07`) | 80.5858 | 0.5480 | 2.17x | 78.7920 | 225.81x / 46.36x | 476.51 (1.57%) | 3.45 (1.15% / 1.50%) |

### Transpose Standalone (`D=50000, K=384`)

| Metric | Value |
| --- | --- |
| Median (ms) | 0.6997 ms |
| Effective BW (GB/s, % peak) | 219.52 GB/s (73.17% of 300 GB/s peak) |

### Multi-Size Benchmark Summary (`scripts/run_benchmarks.sh`, `seed=1, warmup=5, reps=15`)

| Size (`Q x D x K`) | `baseline` (ms) | `coalesced` (ms, vs base) | `tiled` (ms, vs base) | `coarsened` (ms, vs base) | `miss` (ms, vs base) | Best E2E vs OMP 4t |
| --- | --- | --- | --- | --- | --- | --- |
| `97x211x131` (ragged) | 0.0184 | **0.0123 (1.50x)** | 0.0185 (1.00x) | 0.0379 (0.49x) | 0.7117 (0.03x) | 9.30x (`coalesced`) |
| `1000x5000x300` (ragged) | 4.6348 | 1.7417 (2.66x) | 2.1617 (2.14x) | **1.4354 (3.23x)** | 6.7060 (0.69x) | 89.46x (`coarsened`) |
| `1000x50000x384` (default) | 174.5377 | 47.4235 (3.68x) | 31.0333 (5.62x) | **22.9808 (7.59x)** | 80.5858 (2.17x) | 108.39x (`coarsened`) |
| `4096x32768x384` (large) | 462.0933 | 88.4061 (5.23x) | 79.6119 (5.80x) | **55.9053 (8.27x)** | 208.1966 (2.22x) | 120.47x (`coarsened`) |

### Optimization Log (`Q=1000, D=50000, K=384, seed=1`, compiler flags unchanged across V0–V4)

| Version | Optimization | Hypothesis | Before median (ms) | After median (ms) | Speedup (vs prev / vs V0) | Correctness | Explanation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V0 | Naive GPU `baseline` | N/A (simplest correct kernel on natural `D x K` layout) | N/A | 174.5377 | 1.00x / 1.00x | PASS (`3.51e-07`) | Uncoalesced stride-`K` reads on `D` saturate L1/TEX (`97.30%`), limiting IPC to `0.11`. |
| V1 | `transpose` + `coalesced` | Transposing `D -> D_T` (`K x D`) makes warp reads contiguous along `D`, eliminating sector amplification. | 174.5377 | 47.4235 | 3.68x / 3.68x | PASS (`3.51e-07`) | L1/TEX drops to `52.89%`; kernel streams cleanly at `286.92 GB/s` DRAM (`95.72%` peak). |
| V2 | `tiled` (`32x32` shared memory) | Caching `32x32` tiles of `Q` and `D_T` in shared memory reuses loads 32x, cutting DRAM traffic by ~tile factor. | 47.4235 | 31.0333 | 1.53x / 5.62x | PASS (`3.51e-07`) | DRAM traffic drops from `12.48 GB` to `3.44 GB` (`41.26%` DRAM peak); SM% rises to `80.49%`. |
| V3 | `coarsened` (`32x128`, `C=4` cols/thread) | Keeping `Q` in registers across `C=4` columns cuts shared loads/FMA from `2.0` to `1.25` and adds 4-way ILP. | 31.0333 | 22.9808 | 1.35x / 7.59x | PASS (`3.51e-07`) | Executed IPC rises to `0.97` with `0` spills (`54` regs/thread) and balanced SM/memory (`74.47%`). |
| V4 | `miss` (`C=256`, `<8,2,16,256>`) | Extreme coarsening intended to trigger register pressure, spills, and low occupancy. | 22.9808 | 80.5858 | 0.29x / 2.17x | PASS (`3.51e-07`) | Hits `255`-reg cap, forces `80.52 MB` local spills (`51.01%` L1/TEX sectors), occupancy drops to `16.62%`. |

### Nsight Compute & `ptxas -v` Profiling (`Q=1000, D=50000, K=384`)

Profiled with `ncu --set full --launch-skip 2 --launch-count 1` ([results/run1/ncu_summary.log](results/run1/ncu_summary.log)) and `nvcc --ptxas-options=-v` ([results/run1/ptxas_verbose.log](results/run1/ptxas_verbose.log)).

| Kernel | Regs/Thr | Spills (S/L) | Smem/Blk | Theo. Occ | Ach. Occ | SM (%) | Mem (%) | DRAM (%) | L1/TEX (%) | DRAM BW (GB/s) | Limiting Resource |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` | 38 | 0 / 0 B | 0 B | 100.0% | 97.87% | 11.84% | 97.28% | 34.95% | 97.30% | 104.76 | Memory-bound (L1/TEX sector amplification) |
| `coalesced` | 40 | 0 / 0 B | 0 B | 100.0% | 79.86% | 52.88% | 95.72% | 95.72% | 52.89% | 286.92 | Memory-bound (DRAM BW ceiling) |
| `tiled` | 36 | 0 / 0 B | 8.32 KB | 66.67% | 65.28% | 80.49% | 80.49% | 41.26% | 80.80% | 123.69 | Balanced SM + L1/shared LSU pipe |
| `coarsened` | 54 | 0 / 0 B | 20.61 KB | 66.67% | 65.13% | 74.47% | 74.47% | 56.64% | 74.72% | 169.79 | Balanced SM + shared/DRAM (`ncu`: well-balanced) |
| `miss` | 255 | 248 / 248 B | 32.86 KB | 16.67% | 16.62% | 19.05% | 19.05% | 11.41% | 19.64% | 34.21 | Latency/occupancy-bound (16.6% occ + 80.5 MB local spills) |

### Multi-GPU Strong Scaling (Optional Extension — Verified on 2× NVIDIA L4)

Measured on `c0606a-s11` (Slurm job `53890700`, 2× NVIDIA L4) via `bash scripts/run_multigpu.sh` ([results/run1/multigpu.csv](results/run1/multigpu.csv), [results/run1/multigpu.log](results/run1/multigpu.log)). Query rows $Q$ are partitioned evenly across $p$ GPUs (`q_local = Q / p + (g < Q % p ? 1 : 0)`), $D$ is replicated per GPU, and each GPU computes its $q_{\text{local}} \times D$ output slice concurrently via OpenMP host threads and per-GPU streams.

- **2-GPU correctness & memory safety:** All 5 kernels passed on `97x211x131` (`rel_err = 2.069103e-07`), `1000x5000x300` (`3.097584e-07`), `513x12345x257, seed=42` (`2.871352e-07`), `1000x50000x384` (`3.510368e-07`), and `4096x32768x384` (`3.507510e-07`). `compute-sanitizer --tool memcheck` on `97x211x131` with `--gpus 2` reported **`ERROR SUMMARY: 0 errors`** ([results/run1/multigpu.log](results/run1/multigpu.log)).

#### Strong Scaling (`1 GPU` vs `2 GPUs`, Fixed Workload)

| Workload | Kernel | `T1` Kernel (ms) | `T2` Kernel (ms) | Kernel Speedup (`T1/T2`) | Kernel Efficiency (`T1/(2*T2)`) | `T1` E2E (ms) | `T2` E2E (ms) | E2E Speedup | E2E Efficiency | 2-GPU Comm Fraction | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1000x50000x384` | `baseline` | 174.5840 | 86.6997 | 2.01x | 100.7% | 184.6461 | 100.3336 | 1.84x | 92.0% | 13.66% | PASS |
| `1000x50000x384` | `coalesced` | 46.7702 | 22.1985 | 2.11x | 105.3% | 56.5242 | 35.1126 | 1.61x | 80.5% | 35.96% | PASS |
| `1000x50000x384` | `tiled` | 31.2709 | 15.5386 | 2.01x | 100.6% | 41.5292 | 27.6503 | 1.50x | 75.1% | 47.51% | PASS |
| `1000x50000x384` | `coarsened` | 23.2212 | **11.6630** | **1.99x** | **99.6%** | 32.6107 | **23.9956** | 1.36x | 68.0% | 58.16% | PASS |
| `1000x50000x384` | `miss` | 80.5734 | 40.1314 | 2.01x | 100.4% | 78.8455 | 48.3176 | 1.63x | 81.6% | 26.04% | PASS |
| `4096x32768x384` | `baseline` | 462.1179 | 231.1977 | 2.00x | 99.9% | 489.5106 | 255.9874 | 1.91x | 95.6% | 9.68% | PASS |
| `4096x32768x384` | `coalesced` | 88.1746 | 43.7765 | 2.01x | 100.7% | 104.1825 | 59.2634 | 1.76x | 87.9% | 42.37% | PASS |
| `4096x32768x384` | `tiled` | 80.0176 | 39.5759 | 2.02x | 101.1% | 105.5028 | 63.0869 | 1.67x | 83.6% | 41.09% | PASS |
| `4096x32768x384` | `coarsened` | 55.0666 | **27.7541** | **1.98x** | **99.2%** | 77.6233 | **49.6814** | 1.56x | 78.1% | 50.90% | PASS |
| `4096x32768x384` | `miss` | 208.1933 | 104.1751 | 2.00x | 99.9% | 231.9857 | 126.2012 | 1.84x | 91.9% | 19.78% | PASS |

- **Takeaway:** Compute scales linearly (**1.98x–2.01x** kernel speedup, **~99%–100%** scaling efficiency, reaching `3.29 TFLOP/s` on `1000x50000x384` and `3.71 TFLOP/s` on `4096x32768x384`), while E2E scaling efficiency drops to **68.0%–78.1%** for `coarsened` because replicating the `76.8 MB` `D` matrix and transferring `S` over PCIe consumes **50.90%–58.16%** of 2-GPU E2E runtime.

## 11. Performance & Roofline Analysis

### Hand-Computed Arithmetic Intensity (FLOPs / Byte)

For `Q=1000, D=50000, K=384`:
- Total work: $2 Q D K = 2 \times 1000 \times 50000 \times 384 = 3.84 \times 10^{10}$ FLOPs (`38.4 GFLOP`).
- **Algorithmic minimum global traffic (assuming ideal infinite cache reuse):** $4(QK + DK + QD) = 4(3.84\times 10^5 + 1.92\times 10^7 + 5.0\times 10^7) = 278.34\text{ MB}$, giving an algorithmic upper-bound arithmetic intensity of:
  $$\text{AI}_{\min} = \frac{3.84 \times 10^{10}}{2.7834 \times 10^8} = 137.96\text{ FLOP/B}.$$
- **Per-kernel global memory reads and arithmetic intensity ($\text{AI} = \text{total\_FLOPs} / \text{global\_memory\_bytes\_read}$):**
  - **Assumptions:** Each FP32 element is `4` bytes; `Q` (`1.54 MB`) fits in the L4's `48 MiB` L2 cache, whereas `D`/`D_T` (`76.8 MB`) exceeds L2 capacity (`48 MiB`) and streams from DRAM unless reused within a thread block.
  - **`baseline` (naive, no shared-memory reuse):** Before L1/L2 caching, each of the $Q \cdot D = 5\times 10^7$ threads issues $2K = 768$ four-byte global loads (`3072 B` read/thread $\implies 153.6\text{ GB}$ requested reads, $\text{AI}_{\text{req}} = \frac{2 \times 384}{3072} = 0.25\text{ FLOP/B}$). Even with L2 caching of $Q$, uncoalesced stride-`K` reads of `D` fetch non-contiguous 32-byte sectors across warps: `ncu` measures `104.76 GB/s × 0.18498 s = 19.38 GB` total DRAM traffic ($\text{AI}_{\text{DRAM}} \approx 1.98\text{ FLOP/B}$).
  - **`coalesced` (no shared-memory reuse, contiguous `D_T`):** Same `153.6 GB` requested global reads ($\text{AI}_{\text{req}} = 0.25\text{ FLOP/B}$), but coalescing `D_T` reduces wasted sectors, yielding `ncu`-measured DRAM traffic of `286.92 GB/s × 0.04348 s = 12.48 GB` ($\text{AI}_{\text{DRAM}} \approx 3.08\text{ FLOP/B}$).
  - **`coarsened` (`32x128` output tile, `BK=32`, `C=4`):** Each of the $\lceil 1000/32\rceil \times \lceil 50000/128\rceil = 32 \times 391 = 12{,}512$ thread blocks executes `12` $K$-tiles (`384/32`), loading $32\times 32\times 4 = 4{,}096\text{ B}$ of $Q$ and $32\times 128\times 4 = 16{,}384\text{ B}$ of $D^T$ per tile (`245,760 B` global reads/block, or $\approx 3.075\text{ GB}$ across all blocks, $\approx 16\times$ reduction vs. uncached). Thus hand-computed read AI is:
    $$\text{AI}_{\text{coarsened, reads}} = \frac{3.84 \times 10^{10}\text{ FLOPs}}{3.075 \times 10^9\text{ B}} \approx 12.49\text{ FLOP/B}$$
    (and `11.71 FLOP/B` including the `200 MB` write to `S`), matching `ncu`-measured DRAM traffic of `169.79 GB/s × 0.01875 s = 3.18 GB` ($\text{AI}_{\text{DRAM}} \approx 12.06\text{ FLOP/B}$).

### Theoretical Occupancy Analysis (Queried L4 Limits)

From `./doc_sim --props` ([results/run1/correctness.log](results/run1/correctness.log)), each NVIDIA L4 SM has `1536` max resident threads (`48` warps/SM, warp size `32`), `65,536` 32-bit registers/SM (`65,536` max/block), `102,400 B` (`100.0 KiB`) shared memory/SM (`49,152 B` default max/block), and a `16` blocks/SM architectural cap (`sm_89`). Using `ptxas -v` ([results/run1/ptxas_verbose.log](results/run1/ptxas_verbose.log)) and `cudaOccupancyMaxActiveBlocksPerMultiprocessor`:

| Kernel | Threads/Blk (`Warps/Blk`) | Regs/Thr (`Regs/Blk`) | Smem/Blk | Max Blks/SM by Threads | Max Blks/SM by Regs | Max Blks/SM by Smem | Resident Blks/SM (`Warps/SM`) | Theoretical Occ (`Warps/48`) | Achieved Occ (`ncu`) | Limiting Resource |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` | 256 (8) | 38 (9,728) | 0 B | 6 | 6 | N/A | 6 (48) | **100.0%** | 97.87% | Max threads/SM (`1536`) & regs (`65536`) |
| `coalesced` | 256 (8) | 40 (10,240) | 0 B | 6 | 6 | N/A | 6 (48) | **100.0%** | 79.86% | Max threads/SM (`1536`) & regs (`65536`) |
| `tiled` | 1024 (32) | 36 (36,864) | 8,320 B | 1 | 1 | 12 | 1 (32) | **66.7%** | 65.28% | Block size (`1024` > half of `1536`) |
| `coarsened` | 1024 (32) | 54 (55,296) | 20,608 B | 1 | 1 | 4 | 1 (32) | **66.7%** | 65.13% | Block size (`1024`) & regs (`55,296`) |
| `miss` | 128 (4) | 255 (32,640) | 32,864 B | 12 | 2 | 3 | 2 (8) | **16.7%** | 16.62% | Registers (`255/thr` -> `2` blks max) |

Notice that higher occupancy alone does not guarantee higher speed: `baseline` (`100%` theoretical, `97.87%` achieved) is the slowest valid kernel because its warps stall on uncoalesced global memory requests, whereas `coarsened` (`66.7%` theoretical, `65.13%` achieved) is `7.59x` faster because 32 active warps/SM with 4-way ILP and shared-memory reuse suffice to hide latency without register spills. Conversely, dropping occupancy to `16.7%` in `miss` alongside `80.52 MB` of local-memory spill traffic starves the SM warp schedulers and degrades runtime by `3.51x`.

### Comparison Against L4 Peaks & Measured Copy Ceiling

- On the L4 roofline (ridge point $= \frac{30300\text{ GFLOP/s}}{300\text{ GB/s}} = 101\text{ FLOP/B}$; effective copy-ceiling ridge $= \frac{30300}{230.56} = 131.4\text{ FLOP/B}$):
  - `coalesced` achieves `809.73 GFLOP/s` (`2.67%` of `30.3 TFLOPS`) while saturating `286.92 GB/s` DRAM bandwidth in `ncu` (`95.72%` of `300 GB/s`, exceeding the single-stream D2D copy ceiling of `230.56 GB/s` due to concurrent read/L2 behavior).
  - `coarsened` achieves `1670.96 GFLOP/s` (`5.51%` of `30.3 TFLOPS`, `1937.50 GFLOP/s` inside `ncu` single-launch duration) and `12.11 GB/s` algorithmic min-bytes BW (`4.04%` of `300 GB/s`, `5.25%` of `230.56 GB/s`), while actual DRAM throughput in `ncu` is `169.79 GB/s` (`56.64%` of L4 peak).

### Amdahl's Law: Kernel-Only vs. End-to-End Speedup

For `Q=1000, D=50000, K=384`, `coarsened` achieves **7.59x** kernel-only speedup over `baseline` (`174.54 ms -> 22.98 ms`), whereas end-to-end speedup over `baseline` is **5.46x** (`184.09 ms -> 33.70 ms`), and speedup vs. 4-thread OMP CPU is **108.39x** (vs. `528.00x` against 1-thread CPU). The fixed serial PCIe/layout portion per run is `H2D (3.57 ms) + transpose (0.55 ms) + D2H (9.30 ms) = 13.42 ms` (~40% of `coarsened` E2E time). By Amdahl's law, even an infinitely fast compute kernel cannot reduce E2E time below `~13.4 ms` (`~272x` vs. 4T CPU), and `D2H` of the `200 MB` score matrix $S$ alone accounts for `~69%` of that non-compute floor.

### Why Each Optimization Helped or Hurt

1. **`coalesced` (`174.54 ms -> 47.42 ms`, `3.68x`):** Eliminating the stride-`K` uncoalesced read on $D$ removes L1/TEX sector amplification (`L1/TEX` drops from `97.30%` to `52.89%`) and turns the kernel into a clean streaming DRAM workload (`286.92 GB/s`, `95.72%` DRAM utilization), raising IPC from `0.11` to `0.74`.
2. **`tiled` (`47.42 ms -> 31.03 ms`, `5.62x` vs. baseline):** Staging `32x32` tiles of $Q$ and $D^T$ in shared memory cuts DRAM traffic from `12.48 GB` to `3.44 GB` (`DRAM%` drops from `95.72%` to `41.26%`), lifting SM utilization from `52.88%` to `80.49%` even though `1024`-thread blocks reduce theoretical occupancy from `100%` to `66.67%`. On tiny `97x211x131`, `tiled` (`0.0185 ms`) is slower than `coalesced` (`0.0123 ms`) because `7x4 = 28` blocks leave over half of the L4's `58` SMs idle.
3. **`coarsened` (`C=4`, `31.03 ms -> 22.98 ms`, `7.59x` vs. baseline):** Computing `4` output columns per thread while holding $Q$ in registers cuts shared-memory loads per FMA from `2.0` to `1.25` and exposes `4`-way FMA ILP (`Executed IPC` rises from `0.76` to `0.97`). `ncu` confirms balanced execution (`74.47%` SM, `74.72%` L1/TEX, `56.64%` DRAM, `0` spills at `54` regs/thread).
4. **`miss` (empirical coarsening sweep -> `C=256`, `80.59 ms`, `3.51x` slower than `coarsened`):** Testing aggressive coarsening empirically on the L4 (`1000x50000x384`) showed that moderate over-coarsening did **not** spill on Ada (`sm_89`): `C=16` (`72` regs, `50%` occ, `24.42 ms`), `C=32` (`96` regs, `33.3%` occ, `22.82 ms`), and `C=64` (`127` regs, `33.3%` occ, `23.15 ms`) all compiled with `0` spills and kept SMs busy across thousands of blocks. At `C=128` (`168` regs, `25%` occ, `27.01 ms`) occupancy loss began degrading runtime, and at `C=256` (`<8,2,16,256>`) the kernel hit the `255`-register/thread hardware limit, forcing `120 B` stack frame / `248 B` spill stores & loads (`80.52 MB` of local-memory spill traffic in `ncu`, `51.01%` of all L1/TEX sectors) and collapsing achieved occupancy to `16.62%` (`2` blocks/SM × `128` threads), dropping IPC to `0.33` and regressing to `80.59 ms`.

## 12. Group Contribution & AI-Use Disclosure

- **Group Contribution Statement:** Krishiv Agarwal did all work up to the initial submission build:
  - the problem choice and data generator
  - the FP64 CPU reference and the correctness check
  - the benchmarking harness
  - all five kernels (`baseline`, `coalesced`, `tiled`, `coarsened`, `miss`)
  - the multi-GPU extension
  - the test, benchmark and multi-GPU scripts
  - every L4 measurement and profile under `results/`
  - the README and report

  Colin Keller is responsible for the remaining work from that point on. The file-level ownership is listed in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

| Team Member | Tool | What it contributed | How it was verified |
| --- | --- | --- | --- |
| Krishiv Agarwal | `[TO BE COMPLETED BY KRISHIV]` | `[TO BE COMPLETED BY KRISHIV]` | `[TO BE COMPLETED BY KRISHIV]` |
| Colin Keller | Claude Code (Anthropic, Claude Opus 5.5) | Helped review the existing code and docs, and helped write the `regtile`, `warptile` (ported from Colin's Lab 3) and `hybrid` kernels, the `gemm_bench` cuBLAS comparison and the L4 job script. | All new kernels pass the FP64 correctness check and `compute-sanitizer`; final numbers come from the L4 run. |
