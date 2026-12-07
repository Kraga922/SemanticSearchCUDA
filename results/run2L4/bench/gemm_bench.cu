// gemm_bench: tile-size sweep of the warp-tiled kernel + cuBLAS reference.
//
// NOT part of doc_sim and never used for project results' hot path. It is a
// separate measurement tool (`make bench`) that runs, on the same data as
// doc_sim (common.cuh generator, same seed):
//   1. the hand-written kernels coarsened / regtile / warptile / hybrid,
//   2. a sweep of warptile over block tile BM x BN and BK (18 configurations),
//      and a "combo" group crossing lane layout (warp tile vs regtile split) with
//      1 vs 2 shared-memory stages (double buffering) on the best tile sizes,
//   3. cuBLAS cublasSgemm as an external performance ceiling, in strict FP32:
//      CUBLAS_DEFAULT_MATH (FP32 compute, never TF32 unless explicitly enabled)
//      and CUBLAS_PEDANTIC_MATH. Run with NVIDIA_TF32_OVERRIDE=0 to rule out TF32.
// The assignment allows a trusted library "used only inside the test"; cuBLAS is
// used here only as a comparison point, not as one of the project's kernels.
//
// Every result is checked against an FP64 CPU reference (all rows when
// Q*D*K <= 4e9, else 64 evenly spaced rows incl. the last) before it is timed.
// Timing: per-launch cudaEvents, median / IQR over --reps after --warmup.
//
// Usage: ./gemm_bench [--Q 1000] [--D 50000] [--K 384] [--seed 1]
//                     [--warmup 5] [--reps 15] [--no-sweep] [--csv path]

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "common.cuh"
#include "kernels.cuh"
#include "warptile.cuh"

#define CUBLAS_CHECK(call)                                                   \
    do {                                                                     \
        cublasStatus_t st_ = (call);                                         \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                  \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n",               \
                         static_cast<int>(st_), __FILE__, __LINE__);         \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                    \
    } while (0)

namespace {

using LaunchFn = void (*)(const float*, const float*, float*, int, int, int,
                          cudaStream_t);

cublasHandle_t g_cublas = nullptr;

// S (Q x D, row-major) = Q (Q x K) * D^T. In cuBLAS's column-major view S is
// S^T (D x Q) = D * Q^T, where row-major D (D x K) is column-major K x D (so
// op = T) and row-major Q (Q x K) is column-major K x Q (op = N).
void run_cublas(const float* dQ, const float* dD, float* dS, int Q, int D,
                int K, cudaStream_t s) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(g_cublas, s));
    CUBLAS_CHECK(cublasSgemm(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, Q, K, &alpha,
                             dD, K, dQ, K, &beta, dS, D));
}

void cublas_default(const float* dQ, const float* dD, float* dS, int Q, int D,
                    int K, cudaStream_t s) {
    CUBLAS_CHECK(cublasSetMathMode(g_cublas, CUBLAS_DEFAULT_MATH));
    run_cublas(dQ, dD, dS, Q, D, K, s);
}

void cublas_pedantic(const float* dQ, const float* dD, float* dS, int Q, int D,
                     int K, cudaStream_t s) {
    CUBLAS_CHECK(cublasSetMathMode(g_cublas, CUBLAS_PEDANTIC_MATH));
    run_cublas(dQ, dD, dS, Q, D, K, s);
}

void hand_coarsened(const float* a, const float* b, float* c, int Q, int D, int K,
                    cudaStream_t s) { launch_coarsened(a, b, c, Q, D, K, s); }
void hand_regtile(const float* a, const float* b, float* c, int Q, int D, int K,
                  cudaStream_t s) { launch_regtile(a, b, c, Q, D, K, s); }
void hand_warptile(const float* a, const float* b, float* c, int Q, int D, int K,
                   cudaStream_t s) { launch_warptile(a, b, c, Q, D, K, s); }
void hand_hybrid(const float* a, const float* b, float* c, int Q, int D, int K,
                 cudaStream_t s) { launch_hybrid(a, b, c, Q, D, K, s); }

struct Entry {
    Entry(std::string n, std::string g, bool dt, LaunchFn f, int thr, int bps)
        : name(std::move(n)), group(std::move(g)), uses_dt(dt), fn(f),
          threads(thr), blocks_per_sm(bps) {}

    std::string name;
    std::string group;   // "kernel", "sweep", "cublas"
    bool uses_dt;        // reads D_T (K x D) instead of D (D x K)
    LaunchFn fn;
    int threads;         // -1 = n/a
    int blocks_per_sm;   // -1 = n/a
    // results
    double rel_err = 0.0;
    bool pass = false;
    TimingStats t;
};

// Name: "wt" = warp-tile lane layout, "rt" = regtile's split layout;
// "_db" = 2-stage double buffering.
template <int BM, int BN, int BK, bool kSplit = false, int kStages = 1>
Entry sweep_entry(const char* group = "sweep") {
    char name[64];
    std::snprintf(name, sizeof(name), "%s_%dx%d_bk%d%s", kSplit ? "rt" : "wt", BM,
                  BN, BK, kStages == 2 ? "_db" : "");
    return Entry{name, group, true,
                 &warptile::launch_cfg<BM, BN, BK, kSplit, kStages>,
                 warptile::threads_of<BM, BN>(),
                 warptile::blocks_per_sm_cfg<BM, BN, BK, kSplit, kStages>()};
}

#define SWEEP_BK(bm, bn) \
    sweep_entry<bm, bn, 4>(), sweep_entry<bm, bn, 8>(), sweep_entry<bm, bn, 16>()

std::vector<Entry> make_sweep() {
    return {SWEEP_BK(64, 64),   SWEEP_BK(128, 64),  SWEEP_BK(64, 128),
            SWEEP_BK(128, 128), SWEEP_BK(256, 128), SWEEP_BK(128, 256)};
}
#undef SWEEP_BK

// Combining methods: {warp, split} lane layout x {1, 2} stages on the block
// tiles / BK that did best in the sweep (2-stage 256x128 / 128x256 at BK=16
// exceed 48 KB static smem, so those only run at BK=8).
#define COMBO(bm, bn, bk)                                                        \
    sweep_entry<bm, bn, bk, false, 1>("combo"),                                  \
        sweep_entry<bm, bn, bk, true, 1>("combo"),                               \
        sweep_entry<bm, bn, bk, false, 2>("combo"),                              \
        sweep_entry<bm, bn, bk, true, 2>("combo")

std::vector<Entry> make_combo() {
    return {COMBO(128, 128, 8), COMBO(128, 128, 16), COMBO(128, 64, 16),
            COMBO(256, 128, 8)};
}
#undef COMBO

struct Args {
    int Q = 1000, D = 50000, K = 384;
    uint64_t seed = 1;
    int warmup = 5, reps = 15;
    bool sweep = true;
    std::string csv;
};

bool parse(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (s == "--Q") a.Q = std::atoi(val("--Q"));
        else if (s == "--D") a.D = std::atoi(val("--D"));
        else if (s == "--K") a.K = std::atoi(val("--K"));
        else if (s == "--seed") a.seed = std::strtoull(val("--seed"), nullptr, 10);
        else if (s == "--warmup") a.warmup = std::atoi(val("--warmup"));
        else if (s == "--reps") a.reps = std::atoi(val("--reps"));
        else if (s == "--no-sweep") a.sweep = false;
        else if (s == "--csv") a.csv = val("--csv");
        else {
            std::fprintf(stderr,
                         "usage: %s [--Q n] [--D n] [--K n] [--seed n] [--warmup n] "
                         "[--reps n] [--no-sweep] [--csv path]\n", argv[0]);
            return false;
        }
    }
    if (a.Q <= 0 || a.D <= 0 || a.K <= 0 || a.reps <= 0 || a.warmup < 0) {
        std::fprintf(stderr, "Q, D, K, reps must be > 0 and warmup >= 0\n");
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse(argc, argv, a)) return EXIT_FAILURE;
    const int Q = a.Q, D = a.D, K = a.K;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int cublas_ver = 0;
    CUBLAS_CHECK(cublasCreate(&g_cublas));
    CUBLAS_CHECK(cublasGetVersion(g_cublas, &cublas_ver));
    const char* tf32_env = std::getenv("NVIDIA_TF32_OVERRIDE");
    std::printf("gemm_bench  Q=%d D=%d K=%d seed=%llu warmup=%d reps=%d\n", Q, D, K,
                static_cast<unsigned long long>(a.seed), a.warmup, a.reps);
    std::printf("GPU: %s (sm_%d%d)  cuBLAS %d  NVIDIA_TF32_OVERRIDE=%s\n", prop.name,
                prop.major, prop.minor, cublas_ver, tf32_env ? tf32_env : "(unset)");

    // ---- Data (same generator and seed as doc_sim).
    std::vector<float> hQ, hD;
    generate_dataset(Q, D, K, a.seed, hQ, hD);

    // ---- FP64 reference on the verified rows.
    std::vector<int> rows;
    const double ops = static_cast<double>(Q) * D * K;
    if (ops <= static_cast<double>(kFullVerifyOpLimit)) {
        for (int i = 0; i < Q; ++i) rows.push_back(i);
    } else {
        const int n = std::min(Q, 64);
        for (int r = 0; r < n; ++r) {
            rows.push_back(static_cast<int>(
                (static_cast<long long>(r) * (Q - 1)) / std::max(n - 1, 1)));
        }
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    }
    const int nrows = static_cast<int>(rows.size());
    std::vector<double> ref(static_cast<size_t>(nrows) * D);
    double ref_sq = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : ref_sq)
#endif
    for (int r = 0; r < nrows; ++r) {
        const float* q = hQ.data() + static_cast<size_t>(rows[r]) * K;
        for (int j = 0; j < D; ++j) {
            const float* d = hD.data() + static_cast<size_t>(j) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += static_cast<double>(q[k]) * d[k];
            ref[static_cast<size_t>(r) * D + j] = acc;
            ref_sq += acc * acc;
        }
    }
    std::printf("Verification: %d of %d rows vs FP64 CPU reference, tol %.0e\n\n",
                nrows, Q, kRelErrTol);

    // ---- Device buffers.
    const size_t q_n = static_cast<size_t>(Q) * K;
    const size_t d_n = static_cast<size_t>(D) * K;
    const size_t s_n = static_cast<size_t>(Q) * D;
    float *dQ = nullptr, *dD = nullptr, *dDT = nullptr, *dS = nullptr;
    CUDA_CHECK(cudaMalloc(&dQ, q_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dD, d_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dDT, d_n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dS, s_n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), q_n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dD, hD.data(), d_n * sizeof(float), cudaMemcpyHostToDevice));
    launch_transpose(dD, dDT, D, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---- What to run.
    std::vector<Entry> entries = {
        {"coarsened", "kernel", true, hand_coarsened, threads_per_block_coarsened(),
         blocks_per_sm_coarsened()},
        {"regtile", "kernel", true, hand_regtile, threads_per_block_regtile(),
         blocks_per_sm_regtile()},
        {"warptile", "kernel", true, hand_warptile, threads_per_block_warptile(),
         blocks_per_sm_warptile()},
        {"hybrid", "kernel", true, hand_hybrid, threads_per_block_hybrid(),
         blocks_per_sm_hybrid()},
    };
    if (a.sweep) {
        for (Entry& e : make_sweep()) entries.push_back(e);
        for (Entry& e : make_combo()) entries.push_back(e);
    }
    entries.push_back({"cublas_sgemm", "cublas", false, cublas_default, -1, -1});
    entries.push_back({"cublas_pedantic", "cublas", false, cublas_pedantic, -1, -1});

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<float> hrow(static_cast<size_t>(D));
    bool all_pass = true;

    for (Entry& e : entries) {
        const float* in_d = e.uses_dt ? dDT : dD;

        // Correctness first, on NaN-poisoned output.
        CUDA_CHECK(cudaMemset(dS, 0xFF, s_n * sizeof(float)));
        e.fn(dQ, in_d, dS, Q, D, K, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        double diff_sq = 0.0;
        bool finite = true;
        for (int r = 0; r < nrows; ++r) {
            CUDA_CHECK(cudaMemcpy(hrow.data(),
                                  dS + static_cast<size_t>(rows[r]) * D,
                                  static_cast<size_t>(D) * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            const double* rr = ref.data() + static_cast<size_t>(r) * D;
            for (int j = 0; j < D; ++j) {
                if (!std::isfinite(hrow[j])) finite = false;
                const double d = static_cast<double>(hrow[j]) - rr[j];
                diff_sq += d * d;
            }
        }
        e.rel_err = std::sqrt(diff_sq / std::max(ref_sq, 1e-300));
        e.pass = finite && e.rel_err <= kRelErrTol;
        all_pass = all_pass && e.pass;

        // Timing.
        for (int w = 0; w < a.warmup; ++w) e.fn(dQ, in_d, dS, Q, D, K, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<double> ms;
        ms.reserve(static_cast<size_t>(a.reps));
        for (int r = 0; r < a.reps; ++r) {
            CUDA_CHECK(cudaEventRecord(ev0, 0));
            e.fn(dQ, in_d, dS, Q, D, K, 0);
            CUDA_CHECK(cudaEventRecord(ev1, 0));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float t = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&t, ev0, ev1));
            ms.push_back(t);
        }
        e.t = compute_timing_stats(ms);
        std::printf("  ran %-16s %9.4f ms  %s\n", e.name.c_str(), e.t.median,
                    e.pass ? "PASS" : "FAIL");
        std::fflush(stdout);
    }

    // ---- Report.
    const double gflop = 2.0 * ops / 1e9;
    double cublas_ms = 0.0;
    for (const Entry& e : entries) {
        if (e.name == "cublas_sgemm") cublas_ms = e.t.median;
    }
    auto print_row = [&](const Entry& e) {
        const double gfs = gflop / (e.t.median / 1e3);
        char occ[32] = "-";
        if (e.threads > 0 && e.blocks_per_sm >= 0) {
            const double pct = 100.0 * e.threads * e.blocks_per_sm /
                               prop.maxThreadsPerMultiProcessor;
            std::snprintf(occ, sizeof(occ), "%dx%d %5.1f%%", e.blocks_per_sm,
                          e.threads, pct);
        }
        std::printf("%-16s %-7s %15s %10.4f %8.4f %9.1f %7.2f%% %8.1f%% %11.3e %s\n",
                    e.name.c_str(), e.group.c_str(), occ, e.t.median, e.t.iqr, gfs,
                    100.0 * gfs / kL4PeakGflops,
                    cublas_ms > 0 ? 100.0 * cublas_ms / e.t.median : 0.0, e.rel_err,
                    e.pass ? "PASS" : "FAIL");
    };
    std::printf("\n%-16s %-7s %15s %10s %8s %9s %8s %9s %11s %s\n", "name", "group",
                "blk/SM x thr occ", "median_ms", "iqr_ms", "GFLOP/s", "%L4pk",
                "%cuBLAS", "rel_err", "check");
    for (const Entry& e : entries) print_row(e);

    const Entry* best_sweep = nullptr;
    const Entry* best_hand = nullptr;
    for (const Entry& e : entries) {
        if (!e.pass) continue;
        if (e.group == "sweep" && (!best_sweep || e.t.median < best_sweep->t.median))
            best_sweep = &e;
        if ((e.group == "sweep" || e.group == "combo" || e.group == "kernel") &&
            (!best_hand || e.t.median < best_hand->t.median))
            best_hand = &e;
    }
    std::printf("\n");
    if (best_sweep) {
        std::printf("Best sweep config: %s  %.4f ms\n", best_sweep->name.c_str(),
                    best_sweep->t.median);
    }
    if (best_hand && cublas_ms > 0) {
        std::printf("Best hand-written: %s  %.4f ms = %.1f%% of cuBLAS SGEMM "
                    "(%.4f ms)\n", best_hand->name.c_str(), best_hand->t.median,
                    100.0 * cublas_ms / best_hand->t.median, cublas_ms);
    }
    std::printf("OVERALL: %s\n", all_pass ? "PASS" : "FAIL");

    if (!a.csv.empty()) {
        FILE* f = std::fopen(a.csv.c_str(), "a");
        if (!f) {
            std::fprintf(stderr, "cannot open %s\n", a.csv.c_str());
            return EXIT_FAILURE;
        }
        std::fseek(f, 0, SEEK_END);
        if (std::ftell(f) == 0) {
            std::fprintf(f, "gpu,Q,D,K,seed,name,group,threads,blocks_per_sm,"
                            "median_ms,iqr_ms,min_ms,gflops,pct_l4_peak,"
                            "pct_cublas,rel_err,status\n");
        }
        for (const Entry& e : entries) {
            const double gfs = gflop / (e.t.median / 1e3);
            std::fprintf(f, "\"%s\",%d,%d,%d,%llu,%s,%s,%d,%d,%.6f,%.6f,%.6f,%.3f,"
                            "%.4f,%.3f,%.6e,%s\n",
                         prop.name, Q, D, K,
                         static_cast<unsigned long long>(a.seed), e.name.c_str(),
                         e.group.c_str(), e.threads, e.blocks_per_sm, e.t.median,
                         e.t.iqr, e.t.min, gfs, 100.0 * gfs / kL4PeakGflops,
                         cublas_ms > 0 ? 100.0 * cublas_ms / e.t.median : 0.0,
                         e.rel_err, e.pass ? "PASS" : "FAIL");
        }
        std::fclose(f);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUBLAS_CHECK(cublasDestroy(g_cublas));
    CUDA_CHECK(cudaFree(dQ));
    CUDA_CHECK(cudaFree(dD));
    CUDA_CHECK(cudaFree(dDT));
    CUDA_CHECK(cudaFree(dS));
    return all_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
