#pragma once

#include "common.cuh"

#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

struct CpuReferenceResult {
    std::vector<int> verify_rows;
    bool is_full_verify = true;
    std::vector<double> S_ref;  // verify_rows.size() x D, row-major
    double single_thread_ms = 0.0;
    double omp_ms = 0.0;
    double single_thread_full_ms = 0.0;
    double omp_full_ms = 0.0;
    int omp_threads = 1;
};

// Blocked FP64 CPU reference over the selected query rows.
// No external math libraries are used; inputs are promoted from FP32 to FP64.
inline void compute_cpu_reference_rows(const float* hQ, const float* hD,
                                       const std::vector<int>& verify_rows,
                                       int D, int K,
                                       std::vector<double>& S_ref,
                                       bool use_omp) {
    constexpr int kBlockJ = 64;
    constexpr int kBlockK = 64;

    const size_t num_rows = verify_rows.size();
    S_ref.assign(num_rows * static_cast<size_t>(D), 0.0);

    auto compute_row = [&](size_t r) {
        const int qi = verify_rows[r];
        const float* q_row = hQ + static_cast<size_t>(qi) * static_cast<size_t>(K);
        double* out_row = S_ref.data() + r * static_cast<size_t>(D);

        for (int j0 = 0; j0 < D; j0 += kBlockJ) {
            const int j_end = std::min(j0 + kBlockJ, D);
            const int j_len = j_end - j0;
            double acc[kBlockJ];
            for (int jj = 0; jj < j_len; ++jj) {
                acc[jj] = 0.0;
            }

            for (int k0 = 0; k0 < K; k0 += kBlockK) {
                const int k_end = std::min(k0 + kBlockK, K);
                for (int jj = 0; jj < j_len; ++jj) {
                    const float* d_row =
                        hD + static_cast<size_t>(j0 + jj) * static_cast<size_t>(K);
                    double sum = acc[jj];
                    for (int k = k0; k < k_end; ++k) {
                        sum += static_cast<double>(q_row[k]) *
                               static_cast<double>(d_row[k]);
                    }
                    acc[jj] = sum;
                }
            }

            for (int jj = 0; jj < j_len; ++jj) {
                out_row[j0 + jj] = acc[jj];
            }
        }
    };

    if (use_omp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
        for (size_t r = 0; r < num_rows; ++r) {
            compute_row(r);
        }
#else
        for (size_t r = 0; r < num_rows; ++r) {
            compute_row(r);
        }
#endif
    } else {
        for (size_t r = 0; r < num_rows; ++r) {
            compute_row(r);
        }
    }
}

// Runs both single-thread and OpenMP FP64 CPU reference timings on verify_rows.
inline CpuReferenceResult run_cpu_reference(const float* hQ, const float* hD,
                                            int Q, int D, int K, uint64_t seed,
                                            int requested_verify_rows) {
    CpuReferenceResult res;
    res.verify_rows = select_verify_rows(Q, D, K, seed, requested_verify_rows,
                                         res.is_full_verify);

#ifdef _OPENMP
    res.omp_threads = omp_get_max_threads();
#else
    res.omp_threads = 1;
#endif

    // Single-thread timing.
    std::vector<double> tmp_1t;
    auto t0_1t = std::chrono::steady_clock::now();
    compute_cpu_reference_rows(hQ, hD, res.verify_rows, D, K, tmp_1t, false);
    auto t1_1t = std::chrono::steady_clock::now();
    res.single_thread_ms =
        std::chrono::duration<double, std::milli>(t1_1t - t0_1t).count();

    // OpenMP timing (stores authoritative S_ref).
    auto t0_omp = std::chrono::steady_clock::now();
    compute_cpu_reference_rows(hQ, hD, res.verify_rows, D, K, res.S_ref, true);
    auto t1_omp = std::chrono::steady_clock::now();
    res.omp_ms =
        std::chrono::duration<double, std::milli>(t1_omp - t0_omp).count();

    const double scale =
        res.is_full_verify
            ? 1.0
            : (static_cast<double>(Q) /
               static_cast<double>(res.verify_rows.size()));
    res.single_thread_full_ms = res.single_thread_ms * scale;
    res.omp_full_ms = res.omp_ms * scale;
    return res;
}

// Computes global relative L2 error: ||S_gpu - S_ref||_2 / ||S_ref||_2
// across all verified rows. Non-finite GPU outputs yield +infinity.
inline double compute_rel_err(const float* hS, const CpuReferenceResult& ref,
                              int D) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    const size_t num_rows = ref.verify_rows.size();

    for (size_t r = 0; r < num_rows; ++r) {
        const int qi = ref.verify_rows[r];
        const float* gpu_row = hS + static_cast<size_t>(qi) * static_cast<size_t>(D);
        const double* ref_row =
            ref.S_ref.data() + r * static_cast<size_t>(D);
        for (int j = 0; j < D; ++j) {
            double g = static_cast<double>(gpu_row[j]);
            if (!std::isfinite(g)) {
                return std::numeric_limits<double>::infinity();
            }
            double target = ref_row[j];
            double d = g - target;
            diff_sq += d * d;
            ref_sq += target * target;
        }
    }

    if (ref_sq == 0.0) {
        return std::sqrt(diff_sq);
    }
    return std::sqrt(diff_sq) / std::sqrt(ref_sq);
}
