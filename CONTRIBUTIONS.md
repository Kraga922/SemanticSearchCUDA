# Contributions

## Krishiv Agarwal: 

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
| `results/run1/*` (benchmark, correctness, sanitizer, multi-GPU, `ncu`, `ptxas` logs) | Krishiv Agarwal | Generated on L4 |

## Colin Keller: 

| File | Owner | What | Sign-off |
| --- | --- | --- | --- |
| `src/kernel_regtile.cu` | Colin Keller | `regtile` (V5): 128×128 tile, 8×8 2D register tiling, float4 path + scalar fallback | Verified on L4 (job `54473205`, `results/run2/`) |
| `src/warptile.cuh` | Colin Keller | Shared warp-tile template (ported from Colin's own Lab 3 v4 kernel), with the lane-layout and double-buffering switches used to combine methods | Verified on L4 (job `54473205`, `results/run2/`) |
| `src/kernel_warptile.cu` | Colin Keller | `warptile` (V6): 128×128×8 instance of the template | Verified on L4 (job `54473205`, `results/run2/`) |
| `src/kernel_hybrid.cu` | Colin Keller | `hybrid` (V7): 256×128×8 warp tiling + register tiling + float4 + double-buffered shared memory | Verified on L4 (job `54473205`, `results/run2/`) |
| `bench/gemm_bench.cu` | Colin Keller | Separate tool: warptile sweep (18 configs), combo group (16 configs), cuBLAS SGEMM reference (strict FP32) | Verified on L4 (job `54473205`, `results/run2/`) |
| `scripts/sbatch_script.sh` | Colin Keller | HiPerGator L4 job: quick check, `make test`, benchmarks, `gemm_bench`, multi-GPU, `ptxas`, `ncu` | Ran on L4 (job `54473205`): 7/9 steps passed; `make test` and benchmarks failed on CRLF line endings and passed in the re-run (job `54722832`, `results/run3/`) |
| `scripts/sbatch_rerun_tests.sh` | Colin Keller | 1-L4 job re-running only `make test` and `scripts/run_benchmarks.sh` | Verified on L4 (job `54722832`, `results/run3/`) |
| `Makefile`, `src/kernels.cuh`, `src/main.cu`, `scripts/run_multigpu.sh`, `.gitignore` | Colin Keller | Wiring for the new kernels (`SRCS`, interface, registry, multi-GPU kernel list) and the `make bench` target | Verified on L4 (job `54473205`, `results/run2/`) |
| `README.md` | Colin Keller | Kernel list (V5–V7), `gemm_bench` description, CLI options, AI disclosure (§12) | Results tables pending the L4 run |

The `warptile` template is adapted from Colin Keller's own Lab 3 (MLP option) v4 warp-tiled kernel, written earlier in this course. The changes are listed in the header of `src/warptile.cuh`.
