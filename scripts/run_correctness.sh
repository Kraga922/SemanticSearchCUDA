#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p results
LOG="results/correctness.log"
SANITIZER_LOG="results/sanitizer_memcheck.log"
: > "${LOG}"

on_err() {
    echo "==========================================" | tee -a "${LOG}"
    echo "OVERALL CORRECTNESS SUMMARY: FAIL (line $1)" | tee -a "${LOG}"
    echo "==========================================" | tee -a "${LOG}"
}
trap 'on_err $LINENO' ERR

echo "[1/5] Building doc_sim..." | tee -a "${LOG}"
make clean >> "${LOG}" 2>&1
make >> "${LOG}" 2>&1

echo "[2/5] Running correctness matrix (3 sizes x 2 seeds)..." | tee -a "${LOG}"
for sz in "97 211 131" "1000 5000 300" "4096 32768 384"; do
    read -r Q D K <<< "${sz}"
    for SEED in 1 2; do
        echo "  -> Q=${Q}, D=${D}, K=${K}, seed=${SEED}" | tee -a "${LOG}"
        ./doc_sim --Q "${Q}" --D "${D}" --K "${K}" --seed "${SEED}" \
            --kernel all --warmup 2 --reps 5 | tee -a "${LOG}"
    done
done

echo "[3/5] Running compute-sanitizer --tool memcheck (97x211x131)..." | tee -a "${LOG}"
compute-sanitizer --tool memcheck \
    ./doc_sim --Q 97 --D 211 --K 131 --kernel all --reps 3 --warmup 1 \
    | tee "${SANITIZER_LOG}"
if ! grep -q "ERROR SUMMARY: 0 errors" "${SANITIZER_LOG}"; then
    echo "ERROR: compute-sanitizer did not report 'ERROR SUMMARY: 0 errors'." >&2
    exit 1
fi

echo "[4/5] Verifying --inject-bug fails non-zero..." | tee -a "${LOG}"
trap - ERR
set +e
./doc_sim --Q 1000 --D 50000 --K 384 --seed 1 --kernel baseline \
    --warmup 1 --reps 3 --inject-bug > results/inject_tmp.log 2>&1
INJECT_RC=$?
set -e
trap 'on_err $LINENO' ERR
cat results/inject_tmp.log | tee -a "${LOG}"
rm -f results/inject_tmp.log
if [[ "${INJECT_RC}" -eq 0 ]] || ! grep -q "check detected injected bug" "${LOG}"; then
    echo "ERROR: --inject-bug check failed (rc=${INJECT_RC})." >&2
    exit 1
fi

echo "[5/5] Verifying --props and --copy-bench..." | tee -a "${LOG}"
./doc_sim --Q 97 --D 211 --K 131 --seed 1 --kernel baseline \
    --props --copy-bench --warmup 1 --reps 3 | tee -a "${LOG}"

echo "==========================================" | tee -a "${LOG}"
echo "OVERALL CORRECTNESS SUMMARY: PASS" | tee -a "${LOG}"
echo "Logs: ${LOG}, ${SANITIZER_LOG}" | tee -a "${LOG}"
echo "==========================================" | tee -a "${LOG}"
