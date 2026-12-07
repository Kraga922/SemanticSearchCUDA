# Contributions

## Krishiv Agarwal: all work up to the initial submission build

| File | Owner | Sign-off |
| --- | --- | --- |
| `Makefile` | Krishiv Agarwal | Verified on L4 |
| `README.md` | Krishiv Agarwal | Verified on L4 |
| `REPORT.md` | Krishiv Agarwal | Verified on L4 |
| `CONTRIBUTIONS.md` | Krishiv Agarwal | Verified on L4 |
| `src/common.cuh` | Krishiv Agarwal | Verified on L4 |
| `src/reference.hpp` | Krishiv Agarwal | Verified on L4 |
| `src/kernels.cuh` | Krishiv Agarwal | Verified on L4 |
| `src/main.cu` | Krishiv Agarwal | Verified on L4 |
| `src/kernel_baseline.cu` | Krishiv Agarwal | Verified on L4 |
| `src/kernel_coalesced.cu` | Krishiv Agarwal | Verified on L4 |
| `src/kernel_tiled.cu` | Krishiv Agarwal | Verified on L4 |
| `src/kernel_coarsened.cu` | Krishiv Agarwal | Verified on L4 |
| `scripts/run_correctness.sh` | Krishiv Agarwal | Verified on L4 |
| `scripts/run_benchmarks.sh` | Krishiv Agarwal | Verified on L4 |
| `scripts/run_multigpu.sh` | Krishiv Agarwal | Verified on 2× L4 |
| `results/*` (benchmark, correctness, sanitizer, multi-GPU, `ncu`, `ptxas` logs) | Krishiv Agarwal | Generated on L4 |

## Colin Keller: remaining work

Colin Keller owns all work from this point on. A row is added here for each item when it is completed and signed off.

"Verified locally" means it was built and checked on an RTX 3070 Laptop GPU (sm_86, CUDA 13.2): every kernel and configuration passes the FP64 reference on ragged and float4-path sizes, and `compute-sanitizer` memcheck and racecheck report 0 errors. The L4 numbers come from `scripts/sbatch_script.sh`; each row's sign-off changes to "Verified on L4" once that run has passed.

| File | Owner | What | Sign-off |
| --- | --- | --- | --- |
| `src/kernel_regtile.cu` | Colin Keller | `regtile` (V5): 128×128 tile, 8×8 2D register tiling, float4 path + scalar fallback | Verified locally; L4 run pending |
| `src/warptile.cuh` | Colin Keller | Shared warp-tile template (ported from Colin's own Lab 3 v4 kernel), with the lane-layout and double-buffering switches used to combine methods | Verified locally; L4 run pending |
| `src/kernel_warptile.cu` | Colin Keller | `warptile` (V6): 128×128×8 instance of the template | Verified locally; L4 run pending |
| `src/kernel_hybrid.cu` | Colin Keller | `hybrid` (V7): 256×128×8 warp tiling + register tiling + float4 + double-buffered shared memory | Verified locally; L4 run pending |
| `bench/gemm_bench.cu` | Colin Keller | Separate tool: warptile sweep (18 configs), combo group (16 configs), cuBLAS SGEMM reference (strict FP32) | Verified locally; L4 run pending |
| `scripts/sbatch_script.sh` | Colin Keller | HiPerGator L4 job: quick check, `make test`, benchmarks, `gemm_bench`, multi-GPU, `ptxas`, `ncu` | Syntax-checked (`bash -n`); L4 run pending |
| `Makefile`, `src/kernels.cuh`, `src/main.cu`, `scripts/run_multigpu.sh`, `.gitignore` | Colin Keller | Wiring for the new kernels (`SRCS`, interface, registry, multi-GPU kernel list) and the `make bench` target | Verified locally; L4 run pending |
| `README.md` | Colin Keller | Kernel list (V5–V7), `gemm_bench` description, CLI options, AI disclosure (§12) | Results tables pending the L4 run |

The `warptile` template is adapted from Colin Keller's own Lab 3 (MLP option) v4 warp-tiled kernel, written earlier in this course. The changes are listed in the header of `src/warptile.cuh`.
