# SemanticSearchCUDA

EEL 4930 / EEL 5934 (Fall 2026, University of Florida) final project: hand-written FP32 CUDA kernels and a verification/benchmarking harness for all-pairs cosine similarity scoring $S = Q D^T \in \mathbb{R}^{Q \times D}$ on L2-normalized embeddings. No external datasets are required: [src/common.cuh](src/common.cuh) deterministically generates Gaussian vectors (SplitMix64 PRNG, ~5% planted near-duplicates) from `--seed` and runtime dimensions `--Q`, `--D`, `--K`.

## Layout, Precision & Kernel Variants

- **Row-major layouts:** `Q` (`Q x K`), `D` (`D x K`, natural document-per-row store), `D_T` (`K x D`, produced by `launch_transpose`), `S` (`Q x D`).
- **Declared precision & compiler flags:** FP32 only (`fmaf` accumulation, NO `--use_fast_math`, NO TF32, NO FP16). Build flags: `-O3 -lineinfo -arch=sm_89 -std=c++17 -Xcompiler "-fopenmp -Wall -Wextra"`. No cuBLAS, cuDNN, Thrust, or PyTorch on the `doc_sim` hot path.
- **Kernels (`src/kernels.cuh`, `src/main.cu`):**
  - `baseline` (V0): `32x8` naive FP32 kernel on natural `D` layout (`D[j*K + k]` stride-`K` reads).
  - `coalesced` (V1): `[32][33]` shared-memory padded `transpose` (`D -> D_T`) + coalesced `D_T` reads.
  - `tiled` (V2): `32x32` shared-memory tiling (`Qs[32][33]`, `Ds[32][32]`).
  - `coarsened` (V3): `32x128` tiling + `C=4` register column coarsening.
  - `miss` (V4): Intentional negative-result over-coarsening (`C=256`, 255 regs/thread, local spills).
  - `regtile` (V5): `128x128` tile + `8x8` 2D register tiling (`BK=8`), `float4` path + scalar fallback.
  - `warptile` (V6): Warp-tiled `128x128x8` (`64x32` warp tile, ported from Colin Keller's Lab 3 v4 kernel in [src/warptile.cuh](src/warptile.cuh)).
  - `hybrid` (V7): `256x128x8` warp + register tiling + `float4` + 2-stage double-buffered shared memory.
  - `gemm_bench`: Separate comparison binary (`make bench`, [bench/gemm_bench.cu](bench/gemm_bench.cu), not linked into `doc_sim`) sweeping 34 template configs against strict-FP32 cuBLAS SGEMM (`NVIDIA_TF32_OVERRIDE=0`).

## Environment & Build

- **Tested hardware / toolchain:** NVIDIA L4 (`sm_89`, 58 SMs, 22.03 GiB VRAM), CUDA `12.8` (`V12.8.93`), NVIDIA Driver `580.178.04`, GCC `11.5.0`.
- **HiPerGator environment setup:**
  ```bash
  module load cuda/12.8.1
  export OMP_NUM_THREADS=4
  ```
- **Build targets:**
  ```bash
  make        # release build -> ./doc_sim
  make bench  # separate sweep + strict-FP32 cuBLAS binary -> ./gemm_bench
  make debug  # debug symbols (-G -g, no -O3)
  make clean  # remove binaries and object files
  ```

## Exact Run, Verification, Benchmark & Profiling Commands

```bash
# 1. Automated correctness suite (build + 3 sizes x 2 seeds + memcheck + --inject-bug + --props/--copy-bench)
make test   # runs scripts/run_correctness.sh

# 2. Single-GPU and 2-GPU benchmark suites (write results/benchmarks.csv and results/multigpu.csv)
bash scripts/run_benchmarks.sh
bash scripts/run_multigpu.sh
# Or submit the full HiPerGator L4 suite (tests, benchmarks, gemm_bench, multi-GPU, ptxas, ncu):
sbatch scripts/sbatch_script.sh

# 3. Run baseline or an optimized kernel on default dimensions (1000x50000x384, seed=1)
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel baseline --warmup 5 --reps 15
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel hybrid   --warmup 5 --reps 15

# 4. Run all kernels with device properties, copy ceiling, and unseen sizes/seeds
./doc_sim --props --copy-bench --Q 513 --D 12345 --K 257 --seed 42 --kernel all

# 5. Multi-GPU execution across 2 L4 GPUs
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --gpus 2 --kernel all --csv results/multigpu.csv

# 6. Memory safety (compute-sanitizer) on ragged non-multiple size & bug injection check (must exit non-zero)
compute-sanitizer --tool memcheck ./doc_sim --Q 97 --D 211 --K 131 --kernel all --reps 3 --warmup 1
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel baseline --warmup 1 --reps 3 --inject-bug

# 7. Nsight Compute profile & strict-FP32 cuBLAS comparison
ncu --set full --kernel-name warptile_kernel --launch-skip 2 --launch-count 1 -f -o results/ncu_hybrid ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel hybrid --reps 3 --warmup 1
ncu --import results/ncu_hybrid.ncu-rep --page details > results/ncu_hybrid.log
NVIDIA_TF32_OVERRIDE=0 ./gemm_bench --Q 1000 --D 50000 --K 384 --seed 1 --csv results/gemm_bench.csv
```

## CLI Options (`./doc_sim`)

| Option | Default | Description |
| --- | --- | --- |
| `--Q <int>` | `1000` | Number of query vectors (`>= 1`). |
| `--D <int>` | `50000` | Number of document vectors (`>= 1`). |
| `--K <int>` | `384` | Embedding dimension (`>= 1`). |
| `--seed <uint64>` | `1` | Deterministic RNG seed. |
| `--kernel <name>` | `all` | `cpu`, `baseline`, `coalesced`, `tiled`, `coarsened`, `regtile`, `warptile`, `hybrid`, `miss`, or `all`. |
| `--warmup <int>` | `5` | Warmup launches before timing (`>= 0`). |
| `--reps <int>` | `15` | Timed repetitions (`>= 1`). |
| `--verify-rows <int>` | `0` (auto) | Verified rows vs FP64 CPU ref (`0` = all rows if `Q*D*K <= 4e9`, else 256). |
| `--gpus <int>` | `1` | Number of GPUs splitting query rows `Q` (`>= 1`). |
| `--inject-bug` | off | Zeroes the last 7 columns of `S` to confirm verification fails non-zero. |
| `--copy-bench` | off | Measures D2D `cudaMemcpyAsync` copy ceiling (`2*bytes/time`). |
| `--props` | off | Prints GPU `cudaDeviceProp` fields and CUDA runtime/driver versions. |
| `--csv <path>` | none | Appends one summary CSV row per kernel run to `<path>`. |
| `--help`, `-h` | — | Prints CLI usage and exits `0`. |

## Results & Report

Consolidated L4 evidence lives in `results/` (`correctness.log`, `sanitizer_memcheck.log`, `benchmarks.{csv,log}`, `multigpu.{csv,log}`, `gemm_bench.{csv,log}`, `ptxas_verbose.log`, `ncu_summary.log`, `ncu_{regtile,warptile,hybrid}.log`).

**See [REPORT.md](REPORT.md) for all verification results, optimization log, hand-computed arithmetic intensity, throughput/occupancy/NCU analysis, unsuccessful experiments, and 2-GPU strong scaling.**

## Group Contributions & AI-Use Disclosure

Krishiv Agarwal built the problem setup and deterministic data generator (`src/common.cuh`), the FP64 CPU reference and correctness check (`src/reference.hpp`), the unified single/multi-GPU CLI harness (`src/main.cu`), kernels V0–V4 (`baseline`, `coalesced`, `tiled`, `coarsened`, `miss`), the automation scripts (`scripts/run_{correctness,benchmarks,multigpu}.sh`), and the initial V0–V4 L4 profiles. Colin Keller built kernels V5–V7 (`regtile`, `warptile` ported from his Lab 3 v4 kernel in `src/warptile.cuh`, `hybrid`), the separate `gemm_bench` tile sweep and strict-FP32 cuBLAS comparison (`bench/gemm_bench.cu`), `scripts/sbatch_script.sh`, and the V5–V7 L4 profiling and report sections. Per-file ownership is recorded in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

| Team Member | Tool | What it contributed | How it was verified |
| --- | --- | --- | --- |
| Krishiv Agarwal | `[TO BE COMPLETED BY KRISHIV]` | `[TO BE COMPLETED BY KRISHIV]` | `[TO BE COMPLETED BY KRISHIV]` |
| Colin Keller | Claude Code (Anthropic, Claude Opus 5.5) | Helped review the existing code and docs, and helped write the `regtile`, `warptile` (ported from Colin's Lab 3) and `hybrid` kernels, the `gemm_bench` cuBLAS comparison and the L4 job script. | All new kernels pass the FP64 correctness check and `compute-sanitizer`; final numbers come from the L4 run. |
