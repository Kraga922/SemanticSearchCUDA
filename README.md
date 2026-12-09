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

# Optional separate measurement binary (tile sweep + strict-FP32 cuBLAS ceiling)
make bench

# Debug build (-G -g, no -O3)
make debug

# Remove compiled binaries and object files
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
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel regtile   --warmup 5 --reps 15
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel warptile  --warmup 5 --reps 15
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel hybrid    --warmup 5 --reps 15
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
ncu --set full --kernel-name regtile_kernel         --launch-skip 2 --launch-count 1 -f -o results/ncu_regtile   ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel regtile   --reps 3 --warmup 1
ncu --set full --kernel-name warptile_kernel        --launch-skip 2 --launch-count 1 -f -o results/ncu_warptile  ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel warptile  --reps 3 --warmup 1
ncu --set full --kernel-name warptile_kernel        --launch-skip 2 --launch-count 1 -f -o results/ncu_hybrid    ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel hybrid    --reps 3 --warmup 1
ncu --import results/ncu_<kernel>.ncu-rep --page details > results/ncu_<kernel>.log

# 10. Multi-GPU strong-scaling experiment (1 GPU vs 2 GPUs, fixed workload)
bash scripts/run_multigpu.sh
# Or run directly on 2 GPUs:
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --gpus 2 --kernel all --csv results/multigpu.csv

# 11. Optional cuBLAS FP32 ceiling & tile-size sweep (separate binary)
make bench && NVIDIA_TF32_OVERRIDE=0 ./gemm_bench --Q 1000 --D 50000 --K 384 --seed 1 --csv results/gemm_bench.csv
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

Measured on NVIDIA L4 (`sm_89`, HiPerGator `hpg-turin`, 4-core CPU host with `OMP_NUM_THREADS=4`). All consolidated raw logs and CSVs are stored under `results/`.

### L4 Hardware & Copy Ceiling (`--props --copy-bench`)

| Metric | Value | Notes |
| --- | --- | --- |
| Device / Compute Capability | NVIDIA L4 (`8.9`) | 58 SMs, 22.03 GiB VRAM |
| SM Limits / L2 Size | 1536 max threads/SM / 48.00 MiB | 65,536 regs/SM, 100 KiB smem/SM |
| Theoretical Memory BW | 300.05 GB/s | 6251.00 MHz × 192-bit bus |
| Measured D2D Copy Ceiling | 229.84–230.35 GB/s | ~76.6–76.8% of 300 GB/s peak ([results/multigpu.csv](results/multigpu.csv), [results/benchmarks.csv](results/benchmarks.csv)) |
| CUDA Runtime / Driver | 12.8 / 13.2 | Driver 580.178.04 |

### Default L4 Kernel Performance (`Q=1000, D=50000, K=384, seed=1`, `warmup=5, reps=15`)

From 1-GPU rows of [results/multigpu.csv](results/multigpu.csv) covering all 8 variants back-to-back (independently confirmed in [results/benchmarks.csv](results/benchmarks.csv), where `hybrid` reached `3.5215 ms` / `49.58x`). CPU reference (`subset` 256 of 1000 rows): estimated full-Q 1T = `17180.1 ms`, OMP (4 threads) = `4038.67 ms`.

| Kernel | Check (`rel_err`) | Kernel Median (ms) | Kernel IQR (ms) | Speedup vs Baseline | E2E Median (ms) | E2E vs CPU (1T / OMP) | Achieved GFLOP/s (% L4) | Min-Bytes BW (GB/s, % Peak / % Copy) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` | PASS (`3.510368e-07`) | 175.4787 | 3.0342 | 1.00x | 186.8980 | 91.92x / 21.61x | 218.83 (0.72%) | 1.59 (0.53% / 0.69%) |
| `coalesced` | PASS (`3.510368e-07`) | 46.0093 | 1.1279 | 3.81x | 56.5316 | 303.90x / 71.44x | 834.61 (2.75%) | 6.05 (2.02% / 2.63%) |
| `tiled` | PASS (`3.510368e-07`) | 30.7957 | 0.1854 | 5.70x | 41.1698 | 417.30x / 98.10x | 1246.93 (4.12%) | 9.04 (3.01% / 3.93%) |
| `coarsened` | PASS (`3.510368e-07`) | 22.9960 | 0.7785 | 7.63x | 32.5559 | 527.71x / 124.05x | 1669.86 (5.51%) | 12.10 (4.03% / 5.27%) |
| `regtile` | PASS (`3.510368e-07`) | 5.0893 | 0.9333 | 34.48x | 15.9399 | 1077.81x / 253.37x | 7545.27 (24.90%) | 54.69 (18.23% / 23.79%) |
| `warptile` | PASS (`3.510368e-07`) | 4.6019 | 0.9058 | 38.13x | 16.0723 | 1068.93x / 251.28x | 8344.46 (27.54%) | 60.48 (20.16% / 26.32%) |
| `hybrid` | PASS (`3.510368e-07`) | **3.7745** | 1.2775 | **46.49x** | **15.5104** | **1107.65x / 260.38x** | **10173.63 (33.58%)** | **73.74 (24.58% / 32.08%)** |
| `miss` | PASS (`3.510368e-07`) | 80.5118 | 0.8141 | 2.18x | 78.4831 | 218.90x / 51.46x | 476.95 (1.57%) | 3.46 (1.15% / 1.50%) |

### Transpose Standalone (`D=50000, K=384`)

| Metric | Value |
| --- | --- |
| Median (ms) | 0.7004 ms (`0.6963 ms` in [results/benchmarks.csv](results/benchmarks.csv)) |
| Effective BW (GB/s, % peak) | 219.30 GB/s (`73.10%` of 300 GB/s peak) |

### Multi-Size Benchmark Summary (`seed=1, warmup=5, reps=15`)

Small sizes from [results/benchmarks.csv](results/benchmarks.csv); large sizes from 1-GPU [results/multigpu.csv](results/multigpu.csv):

| Size (`Q x D x K`) | `baseline` (ms) | `coalesced` (ms, vs base) | `tiled` (ms, vs base) | `coarsened` (ms, vs base) | `regtile` (ms, vs base) | `warptile` (ms, vs base) | `hybrid` (ms, vs base) | `miss` (ms, vs base) | Best E2E vs OMP 4t |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `97x211x131` (ragged) | 0.0184 | **0.0123 (1.50x)** | 0.0185 (0.99x) | 0.0379 (0.49x) | 0.0285 (0.65x) | 0.0327 (0.56x) | 0.0422 (0.44x) | 0.7117 (0.03x) | 7.53x (`baseline`) |
| `1000x5000x300` (ragged) | 4.6356 | 1.6340 (2.84x) | 2.2118 (2.10x) | 1.4400 (3.22x) | 0.2386 (19.43x) | 0.2396 (19.35x) | **0.2304 (20.12x)** | 6.6858 (0.69x) | 146.75x (`hybrid`) |
| `1000x50000x384` (default) | 175.4787 | 46.0093 (3.81x) | 30.7957 (5.70x) | 22.9960 (7.63x) | 5.0893 (34.48x) | 4.6019 (38.13x) | **3.7745 (46.49x)** | 80.5118 (2.18x) | 260.38x (`hybrid`) |
| `4096x32768x384` (large) | 462.0849 | 87.4569 (5.28x) | 79.2595 (5.83x) | 54.2106 (8.52x) | 13.4113 (34.45x) | 13.4852 (34.27x) | **11.7187 (39.43x)** | 208.1362 (2.22x) | 302.00x (`hybrid`) |

### Optimization Log (`Q=1000, D=50000, K=384, seed=1`, compiler flags unchanged across V0–V7)

| Version | Optimization | Hypothesis | Before median (ms) | After median (ms) | Speedup (vs prev / vs V0) | Correctness | Explanation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V0 | Naive GPU `baseline` | N/A (simplest correct kernel on natural `D x K` layout) | N/A | 175.4787 | 1.00x / 1.00x | PASS (`3.51e-07`) | Uncoalesced stride-`K` reads on `D` saturate L1/TEX (`97.30%`), limiting IPC to `0.11`. |
| V1 | `transpose` + `coalesced` | Transposing `D -> D_T` (`K x D`) makes warp reads contiguous along `D`, eliminating sector amplification. | 175.4787 | 46.0093 | 3.81x / 3.81x | PASS (`3.51e-07`) | L1/TEX drops to `52.89%`; kernel streams cleanly at `286.92 GB/s` DRAM (`95.72%` peak). |
| V2 | `tiled` (`32x32` shared memory) | Caching `32x32` tiles of `Q` and `D_T` in shared memory reuses loads 32x, cutting DRAM traffic by ~tile factor. | 46.0093 | 30.7957 | 1.49x / 5.70x | PASS (`3.51e-07`) | DRAM traffic drops from `12.48 GB` to `3.44 GB` (`41.26%` DRAM peak); SM% rises to `80.49%`. |
| V3 | `coarsened` (`32x128`, `C=4` cols/thread) | Keeping `Q` in registers across `C=4` columns cuts shared loads/FMA from `2.0` to `1.25` and adds 4-way ILP. | 30.7957 | 22.9960 | 1.34x / 7.63x | PASS (`3.51e-07`) | Executed IPC rises to `0.97` with `0` spills (`54` regs/thread) and balanced SM/memory (`74.47%`). |
| V4 | `miss` (`C=256`, `<8,2,16,256>`) | Extreme coarsening intended to trigger register pressure, spills, and low occupancy. | 22.9960 | 80.5118 | 0.29x / 2.18x | PASS (`3.51e-07`) | Hits `255`-reg cap, forces `80.52 MB` local spills (`51.01%` L1/TEX sectors), occupancy drops to `16.62%`. |
| V5 | `regtile` (`128x128`, `8x8`/thread, `float4`) | `8x8` 2D register tiling cuts shared loads/FMA from `1.25` to `0.25` and adds 64-way FMA ILP. | 22.9960 | 5.0893 | 4.52x / 34.48x | PASS (`3.51e-07`) | IPC jumps `0.97 -> 2.41` (`127` regs, `0` spills); bottleneck shifts to DRAM (`84.89%`, `254.45 GB/s`). |
| V6 | `warptile` (`64x32` warp tile, Lab 3 v4 port) | Cutting shared wavefronts (`4` vs `6` per tile) should relieve shared-memory pressure. | 5.0893 | 4.6019 | 1.11x / 38.13x | PASS (`3.51e-07`) | Within IQR/clock noise (at locked `ncu` clocks: `3.83 ms` vs `3.74 ms`) because V5 is already DRAM-bound. |
| V7 | `hybrid` (`256x128`, warp+reg tile + `float4` + 2-stage smem) | Doubling `BM` halves DRAM re-streaming of `D_T`; 2-stage double buffering hides barrier stalls at 1 blk/SM. | 4.6019 | **3.7745** | 1.22x / **46.49x** | PASS (`3.51e-07`) | DRAM traffic drops `0.95 -> 0.58 GB` (`59.35%` DRAM), SM hits `69.54%` (`IPC = 2.82`, `ncu` `3.27 ms`). |

### Nsight Compute, `ptxas -v`, and `gemm_bench` Profiling (`Q=1000, D=50000, K=384`)

Profiled with `ncu --set full --launch-skip 2 --launch-count 1` ([results/ncu_summary.log](results/ncu_summary.log), [results/ncu_regtile.log](results/ncu_regtile.log), [results/ncu_warptile.log](results/ncu_warptile.log), [results/ncu_hybrid.log](results/ncu_hybrid.log)) and `nvcc --ptxas-options=-v` ([results/ptxas_verbose.log](results/ptxas_verbose.log)).

| Kernel | Regs/Thr | Spills (S/L) | Smem/Blk | Theo. Occ | Ach. Occ | SM (%) | Mem (%) | DRAM (%) | L1/TEX (%) | DRAM BW (GB/s) | Limiting Resource |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` | 38 | 0 / 0 B | 0 B | 100.0% | 97.87% | 11.84% | 97.28% | 34.95% | 97.30% | 104.76 | Memory-bound (L1/TEX sector amplification) |
| `coalesced` | 40 | 0 / 0 B | 0 B | 100.0% | 79.86% | 52.88% | 95.72% | 95.72% | 52.89% | 286.92 | Memory-bound (DRAM BW ceiling) |
| `tiled` | 36 | 0 / 0 B | 8.32 KB | 66.67% | 65.28% | 80.49% | 80.49% | 41.26% | 80.80% | 123.69 | Balanced SM + L1/shared LSU pipe |
| `coarsened` | 54 | 0 / 0 B | 20.61 KB | 66.67% | 65.13% | 74.47% | 74.47% | 56.64% | 74.72% | 169.79 | Balanced SM + shared/DRAM (`ncu`: well-balanced) |
| `miss` | 255 | 248 / 248 B | 32.86 KB | 16.67% | 16.62% | 19.05% | 19.05% | 11.41% | 19.64% | 34.21 | Latency/occupancy-bound (16.6% occ + 80.5 MB local spills) |
| `regtile` | 127 | 0 / 0 B | 8.32 KB | 33.33% | 33.04% | 59.76% | 84.89% | 84.89% | 52.54% | 254.45 | Memory-bound (DRAM BW > 80%) |
| `warptile` | 115 | 0 / 0 B | 8.32 KB | 33.33% | 33.15% | 56.32% | 82.84% | 82.84% | 50.04% | 248.30 | Memory-bound (DRAM BW > 80%) |
| `hybrid` | 128 | 0 / 0 B | 24.83 KB | 33.33% | 33.32% | 69.54% | 59.35% | 59.35% | 58.52% | 177.88 | Compute-bound (FMA pipe at 60.6%, IPC = 2.82) |

In the separate `gemm_bench` comparison ([results/gemm_bench.csv](results/gemm_bench.csv), [results/gemm_bench.log](results/gemm_bench.log)) with strict FP32 cuBLAS (`NVIDIA_TF32_OVERRIDE=0`), `hybrid` reached **108.2%** (`4.3940 ms` vs `4.7523 ms` cuBLAS) at `1000x50000x384` and **98.3%** (`12.5061 ms` vs `12.2962 ms` cuBLAS) at `4096x32768x384`, while the single-stage `wt_256x128_bk16` sweep configuration hit `4.1646 ms` (**114.1%**) and `12.1876 ms` (**100.9%**).

### Multi-GPU Strong Scaling (Optional Extension — Verified on 2× NVIDIA L4)

Measured on 2× NVIDIA L4 via `bash scripts/run_multigpu.sh` ([results/multigpu.csv](results/multigpu.csv), [results/multigpu.log](results/multigpu.log)). Query rows $Q$ are partitioned evenly across $p$ GPUs (`q_local = Q / p + (g < Q % p ? 1 : 0)`), $D$ is replicated per GPU, and each GPU computes its $q_{\text{local}} \times D$ output slice concurrently via OpenMP host threads and per-GPU streams.

- **2-GPU correctness & memory safety:** All 8 kernels (V0–V7) passed on `97x211x131` (`rel_err = 2.069103e-07`), `1000x5000x300` (`3.097584e-07`), unseen `513x12345x257, seed=42` (`2.871352e-07`), `1000x50000x384` (`3.510368e-07`), and `4096x32768x384` (`3.507510e-07`). `compute-sanitizer --tool memcheck` on `97x211x131` with `--gpus 2` reported **`ERROR SUMMARY: 0 errors`** across all 8 kernels ([results/multigpu.log](results/multigpu.log)).

#### Strong Scaling (`1 GPU` vs `2 GPUs`, Fixed Workload)

| Workload | Kernel | `T1` Kernel (ms) | `T2` Kernel (ms) | Kernel Speedup (`T1/T2`) | Kernel Efficiency (`T1/(2*T2)`) | `T1` E2E (ms) | `T2` E2E (ms) | E2E Speedup | E2E Efficiency | 2-GPU Comm Fraction | Check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1000x50000x384` | `baseline` | 175.4787 | 87.2034 | 2.01x | 100.6% | 186.8980 | 97.6361 | 1.91x | 95.7% | 11.61% | PASS |
| `1000x50000x384` | `coalesced` | 46.0093 | 22.2108 | 2.07x | 103.6% | 56.5316 | 33.5764 | 1.68x | 84.2% | 32.91% | PASS |
| `1000x50000x384` | `tiled` | 30.7957 | 15.6638 | 1.97x | 98.3% | 41.1698 | 25.7297 | 1.60x | 80.0% | 43.54% | PASS |
| `1000x50000x384` | `coarsened` | 22.9960 | 11.7587 | 1.96x | 97.8% | 32.5559 | 21.2071 | 1.54x | 76.8% | 52.39% | PASS |
| `1000x50000x384` | `regtile` | 5.0893 | 1.8671 | 2.73x* | 136.3%* | 15.9399 | 13.6374 | 1.17x | 58.4% | 81.46% | PASS |
| `1000x50000x384` | `warptile` | 4.6019 | 1.9568 | 2.35x* | 117.6%* | 16.0723 | 13.6262 | 1.18x | 59.0% | 81.16% | PASS |
| `1000x50000x384` | `hybrid` | 3.7745 | **1.6443** | 2.30x* | 114.8%* | 15.5104 | **13.3103** | 1.17x | 58.3% | 82.57% | PASS |
| `1000x50000x384` | `miss` | 80.5118 | 40.0222 | 2.01x | 100.6% | 78.4831 | 46.7310 | 1.68x | 84.0% | 23.42% | PASS |
| `4096x32768x384` | `baseline` | 462.0849 | 231.1972 | 2.00x | 99.9% | 487.7481 | 252.9471 | 1.93x | 96.4% | 8.60% | PASS |
| `4096x32768x384` | `coalesced` | 87.4569 | 43.2642 | 2.02x | 101.1% | 102.9084 | 57.4513 | 1.79x | 89.6% | 38.04% | PASS |
| `4096x32768x384` | `tiled` | 79.2595 | 39.0660 | 2.03x | 101.4% | 100.6114 | 59.1304 | 1.70x | 85.1% | 37.46% | PASS |
| `4096x32768x384` | `coarsened` | 54.2106 | 27.3183 | 1.98x | 99.2% | 75.1621 | 46.6501 | 1.61x | 80.6% | 47.81% | PASS |
| `4096x32768x384` | `regtile` | 13.4113 | 6.9436 | 1.93x | 96.6% | 35.1345 | 25.4515 | 1.38x | 69.0% | 79.73% | PASS |
| `4096x32768x384` | `warptile` | 13.4852 | 6.8088 | 1.98x | 99.0% | 35.2513 | 25.7607 | 1.37x | 68.4% | 79.78% | PASS |
| `4096x32768x384` | `hybrid` | 11.7187 | **5.9348** | **1.97x** | **98.7%** | 34.1381 | **24.7312** | **1.38x** | **69.0%** | 81.59% | PASS |

\* The superlinear speedups for V5–V7 at `1000x50000x384` are a clock artifact (single-GPU medians are higher due to L4 power/thermal throttling; vs 1-GPU minima `3.64 / 3.73 / 3.13 ms`, speedup is `1.91–1.95x`).
- **Takeaway:** Kernel compute scales linearly (`1.97x` for `hybrid` at `4096x32768x384`, reaching `23.35 TFLOP/s` aggregate on `1000x50000x384` and `17.37 TFLOP/s` on `4096x32768x384` with **`408.04x` E2E speedup** over 4-thread OpenMP CPU), while PCIe transfers (`~80–83%` of 2-GPU E2E for `hybrid`) bound E2E scaling efficiency to `58.3%–69.0%`.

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

From `./doc_sim --props` ([results/correctness.log](results/correctness.log)), each NVIDIA L4 SM has `1536` max resident threads (`48` warps/SM, warp size `32`), `65,536` 32-bit registers/SM (`65,536` max/block), `102,400 B` (`100.0 KiB`) shared memory/SM (`49,152 B` default max/block), and a `16` blocks/SM architectural cap (`sm_89`). Using `ptxas -v` ([results/ptxas_verbose.log](results/ptxas_verbose.log)) and `cudaOccupancyMaxActiveBlocksPerMultiprocessor`:

| Kernel | Threads/Blk (`Warps/Blk`) | Regs/Thr (`Regs/Blk`) | Smem/Blk | Max Blks/SM by Threads | Max Blks/SM by Regs | Max Blks/SM by Smem | Resident Blks/SM (`Warps/SM`) | Theoretical Occ (`Warps/48`) | Achieved Occ (`ncu`) | Limiting Resource |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` | 256 (8) | 38 (9,728) | 0 B | 6 | 6 | N/A | 6 (48) | **100.0%** | 97.87% | Max threads/SM (`1536`) & regs (`65536`) |
| `coalesced` | 256 (8) | 40 (10,240) | 0 B | 6 | 6 | N/A | 6 (48) | **100.0%** | 79.86% | Max threads/SM (`1536`) & regs (`65536`) |
| `tiled` | 1024 (32) | 36 (36,864) | 8,320 B | 1 | 1 | 12 | 1 (32) | **66.7%** | 65.28% | Block size (`1024` > half of `1536`) |
| `coarsened` | 1024 (32) | 54 (55,296) | 20,608 B | 1 | 1 | 4 | 1 (32) | **66.7%** | 65.13% | Block size (`1024`) & regs (`55,296`) |
| `miss` | 128 (4) | 255 (32,640) | 32,864 B | 12 | 2 | 3 | 2 (8) | **16.7%** | 16.62% | Registers (`255/thr` -> `2` blks max) |
| `regtile` | 256 (8) | 127 (32,512) | 8,320 B | 6 | 2 | 7 | 2 (16) | **33.3%** | 33.04% | Registers (`127/thr`) |
| `warptile` | 256 (8) | 115 (29,440) | 8,320 B | 6 | 2 | 7 | 2 (16) | **33.3%** | 33.15% | Registers |
| `hybrid` | 512 (16) | 128 (65,536) | 24,832 B | 3 | 1 | 1 | 1 (16) | **33.3%** | 33.32% | Registers (`128 × 512` = RF) & smem (2 stages) |

Notice that higher occupancy alone does not guarantee higher speed: `baseline` (`100%` theoretical, `97.87%` achieved) is the slowest valid kernel because its warps stall on uncoalesced global memory requests, while `hybrid` (`33.3%` occupancy) reaches `46.49x` speedup over `baseline` by keeping 64 independent accumulators per thread in registers (`IPC = 2.82`) and overlapping double-buffered global loads with FMAs. Conversely, dropping occupancy to `16.7%` in `miss` alongside `80.52 MB` of local-memory spill traffic starves the SM warp schedulers (`0.33` IPC) and degrades runtime by `3.50x` vs `coarsened`.

### Comparison Against L4 Peaks & Measured Copy Ceiling

- On the L4 roofline (ridge point $= \frac{30300\text{ GFLOP/s}}{300\text{ GB/s}} = 101\text{ FLOP/B}$; effective copy-ceiling ridge $= \frac{30300}{229.84} = 131.8\text{ FLOP/B}$):
  - `coalesced` achieves `834.61 GFLOP/s` (`2.75%` of `30.3 TFLOPS`) while saturating `286.92 GB/s` DRAM bandwidth in `ncu` (`95.72%` of `300 GB/s`, exceeding the single-stream D2D copy ceiling of `229.84 GB/s` due to concurrent read/L2 behavior).
  - `coarsened` achieves `1669.86 GFLOP/s` (`5.51%` of `30.3 TFLOPS`, `1937.50 GFLOP/s` inside `ncu`) and balanced SM/memory utilization (`74.47%`).
  - `regtile` and `warptile` reach `7.55–8.34 TFLOP/s` (`24.9–27.5%` of boost peak) and become DRAM-bound at `254.45 / 248.30 GB/s` (`84.9% / 82.8%` of `300 GB/s`).
  - `hybrid` (`256x128`, double-buffered) cuts DRAM traffic to `177.88 GB/s` (`59.35%`) and reaches **`10.17 TFLOP/s`** (`33.58%` of `30.3 TFLOPS` boost peak; `60%` of the L4's `1.35 GHz` sustained `ncu` clock peak) with `AI_DRAM ≈ 66.0 FLOP/B`.

### Amdahl's Law: Kernel-Only vs. End-to-End Speedup

For `Q=1000, D=50000, K=384` ([results/multigpu.csv](results/multigpu.csv)), `coarsened` achieves **7.63x** kernel-only speedup over `baseline` (`175.48 ms -> 23.00 ms`) and **124.05x** E2E speedup vs. 4-thread OpenMP CPU. `hybrid` accelerates the kernel further to **46.49x** (`3.77 ms`; `3.52 ms` / `49.58x` in [results/benchmarks.csv](results/benchmarks.csv)) and pushes E2E speedup vs. 4-thread OpenMP CPU to **260.38x** (`1107.65x` vs. 1-thread CPU), at which point fixed serial overhead (`H2D 3.18 ms + transpose 0.64 ms + D2H 8.55 ms = 12.36 ms`, `~80%` of E2E) limits additional E2E speedup near the Amdahl ceiling (`4038.67 / 12.36 ≈ 327x`).

### Why Each Optimization Helped or Hurt

1. **`coalesced` (`175.48 ms -> 46.01 ms`, `3.81x`):** Eliminating the stride-`K` uncoalesced read on $D$ removes L1/TEX sector amplification (`L1/TEX` drops from `97.30%` to `52.89%`) and turns the kernel into a clean streaming DRAM workload (`286.92 GB/s`, `95.72%` DRAM utilization), raising IPC from `0.11` to `0.74`.
2. **`tiled` (`46.01 ms -> 30.80 ms`, `5.70x` vs. baseline):** Staging `32x32` tiles of $Q$ and $D^T$ in shared memory cuts DRAM traffic from `12.48 GB` to `3.44 GB` (`DRAM%` drops from `95.72%` to `41.26%`), lifting SM utilization from `52.88%` to `80.49%` even though `1024`-thread blocks reduce theoretical occupancy from `100%` to `66.67%`. On tiny `97x211x131`, `tiled` (`0.0185 ms`) is slower than `coalesced` (`0.0123 ms`) because `7x4 = 28` blocks leave over half of the L4's `58` SMs idle.
3. **`coarsened` (`C=4`, `30.80 ms -> 23.00 ms`, `7.63x` vs. baseline):** Computing `4` output columns per thread while holding $Q$ in registers cuts shared-memory loads per FMA from `2.0` to `1.25` and exposes `4`-way FMA ILP (`Executed IPC` rises from `0.76` to `0.97`). `ncu` confirms balanced execution (`74.47%` SM, `74.72%` L1/TEX, `56.64%` DRAM, `0` spills at `54` regs/thread).
4. **`regtile` (`23.00 ms -> 5.09 ms`, `34.48x` vs. baseline):** Switching to `128x128` block tiles with `8x8` register tiling per thread and `float4` loads cuts shared loads/FMA from `1.25` to `0.25` and raises `Executed IPC` to `2.41` (`0` spills at `127` regs), shifting the bottleneck back to DRAM (`254.45 GB/s`, `84.89%`).
5. **`warptile` (`5.09 ms -> 4.60 ms`, `38.13x` vs. baseline — negative controlled result):** Although warp tiling reduced shared-memory wavefronts, `regtile` was already DRAM-bound rather than shared-memory-bound; at locked `ncu` clocks `warptile` ran `2%` slower (`3.83 ms` vs `3.74 ms`).
6. **`hybrid` (`4.60 ms -> 3.77 ms`, `46.49x` vs. baseline):** Doubling `BM` to `256` halves DRAM passes over $D^T$ (`DRAM%` drops from `82.84%` to `59.35%`) while 2-stage double buffering overlaps global loads with FMAs to hide barrier latency at 1 block/SM, reaching **`2.82` IPC** (`3.27 ms` locked `ncu` time).
7. **`miss` (`C=256`, `80.51 ms`, `3.50x` slower than `coarsened`):** Hitting the `255`-register/thread hardware limit forced `120 B` stack frames / `248 B` spill stores & loads (`80.52 MB` local spill traffic in `ncu`, `51.01%` of L1/TEX sectors) and collapsed occupancy to `16.62%` (`IPC = 0.33`). Double buffering with `BK=16` on `128x128` similarly spilled staging registers (`+20%` slower in `gemm_bench.log`).

## 12. Group Contribution & AI-Use Disclosure

- **Group Contribution Statement:** Krishiv Agarwal built the initial framework and baseline pipeline:
  - the problem choice and deterministic data generator (`src/common.cuh`)
  - the FP64 CPU reference and correctness harness (`src/reference.hpp`, `src/main.cu`)
  - V0–V4 kernels (`baseline`, `coalesced`, `tiled`, `coarsened`, `miss`) and the multi-GPU extension
  - the correctness, benchmark, and multi-GPU scripts plus V0–V4 Nsight Compute profiles

  Colin Keller built the high-performance V5–V7 kernels (`regtile`, `warptile` ported from his Lab 3 v4 kernel, `hybrid`), the `gemm_bench` cuBLAS comparison and tile sweep, the HiPerGator L4 batch script, and the corresponding report/README sections. File-level ownership is listed in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

| Team Member | Tool | What it contributed | How it was verified |
| --- | --- | --- | --- |
| Krishiv Agarwal | `[TO BE COMPLETED BY KRISHIV]` | `[TO BE COMPLETED BY KRISHIV]` | `[TO BE COMPLETED BY KRISHIV]` |
| Colin Keller | Claude Code (Anthropic, Claude Opus 5.5) | Helped review the existing code and docs, and helped write the `regtile`, `warptile` (ported from Colin's Lab 3) and `hybrid` kernels, the `gemm_bench` cuBLAS comparison and the L4 job script. | All new kernels pass the FP64 correctness check and `compute-sanitizer`; final numbers come from the L4 run. |
