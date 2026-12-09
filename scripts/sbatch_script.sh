#!/bin/bash
#SBATCH --job-name=gpu_lab4
#SBATCH --output=gpu_lab4_%j.out
#SBATCH --error=gpu_lab4_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=kellerc@ufl.edu
#SBATCH --account=eel4930
#SBATCH --qos=eel4930
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:2              # two L4 GPUs on one node (needed for run_multigpu.sh)
#SBATCH --nodes=1
#SBATCH --ntasks=1                   # one process; doc_sim drives both GPUs via OpenMP threads
#SBATCH --cpus-per-task=4            # matches OMP_NUM_THREADS=4 for the CPU reference
#SBATCH --mem=32gb
#SBATCH --time=01:30:00

# Full L4 validation + benchmark run (incl. the regtile, warptile and hybrid
# kernels, the warptile tile-size sweep + combo group and the cuBLAS SGEMM comparison).
# Submit from the repo root or from scripts/:   sbatch scripts/sbatch_script.sh
# Every step runs even if an earlier one fails; the summary at the end lists
# which steps passed. Outputs land in results/ (see README for what cites them).

set -uo pipefail

module load cuda/12.8.1
export OMP_NUM_THREADS=4
export NVIDIA_TF32_OVERRIDE=0        # guarantee cuBLAS (gemm_bench reference) never uses TF32

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
[[ -f Makefile ]] || cd ..
if [[ ! -f Makefile || ! -d src ]]; then
    echo "ERROR: could not find repo root from $(pwd)" >&2
    exit 1
fi
REPO_ROOT="$(pwd)"
mkdir -p results

echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) ==="
echo "Repo: ${REPO_ROOT}"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
nvcc --version | tail -n 2
echo

declare -a SUMMARY=()
FAILED=0
run_step() {
    local name="$1"; shift
    echo "=================================================================="
    echo ">>> ${name}  ($(date +%H:%M:%S))"
    echo "=================================================================="
    local t0=${SECONDS}
    if "$@"; then
        SUMMARY+=("PASS  ${name}  ($((SECONDS - t0)) s)")
    else
        SUMMARY+=("FAIL  ${name}  (rc=$?, $((SECONDS - t0)) s)")
        FAILED=1
    fi
    echo
}

# --- Steps --------------------------------------------------------------------

quick_new_kernels_check() {
    # Fast sanity check of the new kernels on both code paths before the long runs:
    # scalar path (ragged, not multiples of 4) and float4 path (K, D % 4 == 0).
    make || return 1
    for k in regtile warptile hybrid; do
        ./doc_sim --Q 97   --D 211   --K 131 --seed 1 --kernel "${k}" --warmup 1 --reps 3 || return 1
        ./doc_sim --Q 513  --D 12345 --K 257 --seed 1 --kernel "${k}" --warmup 1 --reps 3 || return 1
        ./doc_sim --Q 1000 --D 5000  --K 300 --seed 1 --kernel "${k}" --warmup 1 --reps 3 || return 1
    done
}

gemm_bench_run() {
    # warptile tile-size sweep (BM x BN x BK, 18 configs), "combo" group (lane layout
    # x 1/2 smem stages, 16 configs) + cuBLAS SGEMM reference.
    # Ragged size first (every config on the scalar path, all rows verified), then
    # the benchmark sizes. Separate tool: cuBLAS is never linked into doc_sim.
    local log="results/gemm_bench.log" csv="results/gemm_bench.csv"
    rm -f "${log}" "${csv}"
    make bench || return 1
    local rc=0
    for sz in "97 211 131" "1000 50000 384" "4096 32768 384"; do
        read -r Q D K <<< "${sz}"
        ./gemm_bench --Q "${Q}" --D "${D}" --K "${K}" --seed 1 --warmup 5 --reps 15 \
            --csv "${csv}" 2>&1 | tee -a "${log}"
        [[ ${PIPESTATUS[0]} -eq 0 ]] || rc=1
        echo | tee -a "${log}"
    done
    return "${rc}"
}

ptxas_report() {
    # Register / spill / smem usage of every kernel (sm_89), as cited in README.
    local out="results/ptxas_verbose.log"
    : > "${out}"
    for f in src/kernel_baseline.cu src/kernel_coalesced.cu src/kernel_tiled.cu \
             src/kernel_coarsened.cu src/kernel_regtile.cu src/kernel_warptile.cu \
             src/kernel_hybrid.cu; do
        nvcc -O3 -lineinfo -arch=sm_89 -std=c++17 --ptxas-options=-v \
             -c "${f}" -o /dev/null 2>> "${out}" || return 1
    done
    grep -A3 -E "regtile_kernel|warptile_kernel" "${out}"
}

ncu_profile() {
    # $1 = doc_sim kernel name, $2 = CUDA kernel-name regex.
    # Same settings as the other kernels' profiles (README section 4).
    local name="$1" regex="$2"
    ncu --set full --kernel-name "regex:${regex}" --launch-skip 2 --launch-count 1 \
        -f -o "results/ncu_${name}" \
        ./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel "${name}" --reps 3 --warmup 1 \
        || return 1
    {
        echo "================ NCU: ${name} ================"
        ncu --import "results/ncu_${name}.ncu-rep" --page details
    } > "results/ncu_${name}.log"
    echo "ncu summary written to results/ncu_${name}.log"
}

# --- Run ------------------------------------------------------------------------

run_step "regtile/warptile quick check"          quick_new_kernels_check
run_step "correctness suite (make test)"         make test
run_step "benchmarks (4 sizes, all kernels)"     bash scripts/run_benchmarks.sh
run_step "warptile sweep + cuBLAS (gemm_bench)"  gemm_bench_run
run_step "multi-GPU strong scaling (2x L4)"      bash scripts/run_multigpu.sh
run_step "ptxas -v report"                       ptxas_report
run_step "ncu profile: regtile"                  ncu_profile regtile  regtile_kernel
run_step "ncu profile: warptile"                 ncu_profile warptile warptile_kernel
# hybrid is the <256,128,8,...,2-stage> instance of warptile_kernel; --kernel hybrid
# launches only that instance (plus the transpose), so the same name filter works.
run_step "ncu profile: hybrid"                   ncu_profile hybrid   warptile_kernel

echo "=================================================================="
echo "SUMMARY  (job ${SLURM_JOB_ID:-local}, finished $(date))"
echo "=================================================================="
printf '%s\n' "${SUMMARY[@]}"
echo
echo "Results: results/correctness.log, results/sanitizer_memcheck.log,"
echo "         results/benchmarks.csv/.log, results/multigpu.csv/.log,"
echo "         results/gemm_bench.csv/.log (warptile sweep + cuBLAS),"
echo "         results/ptxas_verbose.log, results/ncu_regtile.log, results/ncu_warptile.log,"
echo "         results/ncu_hybrid.log"
exit "${FAILED}"
