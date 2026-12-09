#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p results
CSV_OUT="results/multigpu.csv"
LOG_OUT="results/multigpu.log"
rm -f "${CSV_OUT}" "${LOG_OUT}"

echo "[1/4] Building doc_sim..." | tee "${LOG_OUT}"
make >> "${LOG_OUT}" 2>&1

echo "[2/4] Available GPUs:" | tee -a "${LOG_OUT}"
nvidia-smi -L | tee -a "${LOG_OUT}"

echo "[3/4] Verifying 2-GPU correctness (ragged sizes + compute-sanitizer)..." | tee -a "${LOG_OUT}"
./doc_sim --Q 97 --D 211 --K 131 --seed 1 --gpus 2 --kernel all --warmup 2 --reps 5 | tee -a "${LOG_OUT}"
./doc_sim --Q 1000 --D 5000 --K 300 --seed 2 --gpus 2 --kernel all --warmup 2 --reps 5 | tee -a "${LOG_OUT}"
./doc_sim --Q 513 --D 12345 --K 257 --seed 42 --gpus 2 --kernel all --warmup 2 --reps 5 | tee -a "${LOG_OUT}"

compute-sanitizer --tool memcheck \
    ./doc_sim --Q 97 --D 211 --K 131 --seed 1 --gpus 2 --kernel all --reps 2 --warmup 1 \
    | tee -a "${LOG_OUT}"
if ! grep -q "ERROR SUMMARY: 0 errors" "${LOG_OUT}"; then
    echo "ERROR: 2-GPU compute-sanitizer reported errors!" >&2
    exit 1
fi

echo "[4/4] Running fixed-workload strong scaling (1 GPU vs 2 GPUs)..." | tee -a "${LOG_OUT}"
for sz in "1000 50000 384" "4096 32768 384"; do
    read -r Q D K <<< "${sz}"
    for G in 1 2; do
        echo "  -> Q=${Q}, D=${D}, K=${K}, gpus=${G}" | tee -a "${LOG_OUT}"
        ./doc_sim --props --copy-bench \
            --Q "${Q}" --D "${D}" --K "${K}" --seed 1 --gpus "${G}" \
            --warmup 5 --reps 15 --kernel all \
            --csv "${CSV_OUT}" | tee -a "${LOG_OUT}"
    done
done

python3 - <<'PY' | tee -a "${LOG_OUT}"
import csv

rows = {}
sizes = []
with open("results/multigpu.csv") as f:
    for r in csv.DictReader(f):
        sz = (int(r["Q"]), int(r["D"]), int(r["K"]))
        if sz not in sizes:
            sizes.append(sz)
        rows[(sz, r["kernel"], int(r["gpus"]))] = r

for sz in sizes:
    print(f"\n=== Strong Scaling Summary: {sz[0]}x{sz[1]}x{sz[2]} ===")
    print(f"{'kernel':<11} {'T1_k(ms)':>10} {'T2_k(ms)':>10} {'k_spdup':>8} {'k_eff':>8} "
          f"{'T1_e2e':>10} {'T2_e2e':>10} {'e2e_sp':>8} {'e2e_eff':>8} {'comm%':>8} {'check':>6}")
    for k in ["baseline", "coalesced", "tiled", "coarsened", "regtile", "warptile", "hybrid", "miss"]:
        r1, r2 = rows.get((sz, k, 1)), rows.get((sz, k, 2))
        if not r1 or not r2:
            continue
        t1k, t2k = float(r1["kernel_median_ms"]), float(r2["kernel_median_ms"])
        t1e, t2e = float(r1["e2e_median_ms"]), float(r2["e2e_median_ms"])
        comm = 100.0 * float(r2["comm_fraction"])
        st = "PASS" if (r1["status"] == "PASS" and r2["status"] == "PASS") else "FAIL"
        print(f"{k:<11} {t1k:10.4f} {t2k:10.4f} {t1k/t2k:7.2f}x {100*t1k/(2*t2k):7.1f}% "
              f"{t1e:10.4f} {t2e:10.4f} {t1e/t2e:7.2f}x {100*t1e/(2*t2e):7.1f}% {comm:7.2f}% {st:>6}")
PY
