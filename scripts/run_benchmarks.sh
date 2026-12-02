#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p results
CSV_OUT="results/benchmarks.csv"
LOG_OUT="results/benchmarks.log"
rm -f "${CSV_OUT}" "${LOG_OUT}"

echo "[1/2] Building doc_sim..." | tee "${LOG_OUT}"
make >> "${LOG_OUT}" 2>&1

echo "[2/2] Running L4 benchmarks (--props --copy-bench --warmup 5 --reps 15)..." | tee -a "${LOG_OUT}"
for sz in "97 211 131" "1000 5000 300" "1000 50000 384" "4096 32768 384"; do
    read -r Q D K <<< "${sz}"
    echo "  -> Q=${Q}, D=${D}, K=${K}" | tee -a "${LOG_OUT}"
    ./doc_sim --props --copy-bench \
        --Q "${Q}" --D "${D}" --K "${K}" --seed 1 \
        --warmup 5 --reps 15 --kernel all \
        --csv "${CSV_OUT}" | tee -a "${LOG_OUT}"
done

echo "Consolidated CSV saved to ${CSV_OUT} (log: ${LOG_OUT})"
