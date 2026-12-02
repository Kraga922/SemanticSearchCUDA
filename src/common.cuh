#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Hardware & verification constants for NVIDIA L4 (sm_89).
constexpr double kL4PeakGflops = 30300.0;
constexpr double kL4PeakBwGBs = 300.0;
constexpr double kRelErrTol = 1e-4;
constexpr uint64_t kFullVerifyOpLimit = 4000000000ULL;
constexpr int kDefaultVerifyRows = 256;
constexpr double kPi = 3.14159265358979323846;

// Distinct counter-based RNG stream IDs for deterministic, thread-count-independent generation.
constexpr uint64_t kStreamQueryU1 = 1ULL;
constexpr uint64_t kStreamQueryU2 = 2ULL;
constexpr uint64_t kStreamDocU1 = 3ULL;
constexpr uint64_t kStreamDocU2 = 4ULL;
constexpr uint64_t kStreamPlantFlag = 5ULL;
constexpr uint64_t kStreamPlantQuery = 6ULL;
constexpr uint64_t kStreamVerifyRows = 7ULL;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__,   \
                         __LINE__, #call, cudaGetErrorString(err__));          \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

__host__ __device__ inline int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

// SplitMix64 mixing function for counter-based PRNG.
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Deterministic counter-based RNG keyed by (seed, stream, index).
inline uint64_t cbrng_u64(uint64_t seed, uint64_t stream, uint64_t index) {
    uint64_t h = splitmix64(seed ^ (stream * 0x9e3779b97f4a7c15ULL));
    return splitmix64(h ^ index);
}

// Maps a 64-bit integer to strictly open (0, 1) using 53-bit precision.
inline double u64_to_unit_open(uint64_t u) {
    return (static_cast<double>(u >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// Standard normal variate via Box-Muller using two independent counter streams.
inline double cbrng_gaussian(uint64_t seed, uint64_t stream_u1,
                             uint64_t stream_u2, uint64_t index) {
    double u1 = u64_to_unit_open(cbrng_u64(seed, stream_u1, index));
    double u2 = u64_to_unit_open(cbrng_u64(seed, stream_u2, index));
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
}

// Generates L2-normalized FP32 query (Q x K) and document (D x K) matrices.
// ~5% of documents are planted near a random query: normalize(Q[m] + 0.3 * noise).
inline void generate_dataset(int Q, int D, int K, uint64_t seed,
                             std::vector<float>& hQ, std::vector<float>& hD) {
    hQ.resize(static_cast<size_t>(Q) * static_cast<size_t>(K));
    hD.resize(static_cast<size_t>(D) * static_cast<size_t>(K));

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < Q; ++i) {
        std::vector<double> tmp(static_cast<size_t>(K));
        double norm_sq = 0.0;
        uint64_t base = static_cast<uint64_t>(i) * static_cast<uint64_t>(K);
        for (int k = 0; k < K; ++k) {
            double v = cbrng_gaussian(seed, kStreamQueryU1, kStreamQueryU2,
                                      base + static_cast<uint64_t>(k));
            tmp[static_cast<size_t>(k)] = v;
            norm_sq += v * v;
        }
        double inv_norm = (norm_sq > 0.0) ? (1.0 / std::sqrt(norm_sq)) : 0.0;
        float* row = hQ.data() + static_cast<size_t>(i) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            row[k] = static_cast<float>(tmp[static_cast<size_t>(k)] * inv_norm);
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < D; ++j) {
        std::vector<double> tmp(static_cast<size_t>(K));
        double p = u64_to_unit_open(
            cbrng_u64(seed, kStreamPlantFlag, static_cast<uint64_t>(j)));
        bool plant = (p < 0.05);
        int m = 0;
        if (plant) {
            m = static_cast<int>(
                cbrng_u64(seed, kStreamPlantQuery, static_cast<uint64_t>(j)) %
                static_cast<uint64_t>(Q));
        }
        const float* planted_q =
            plant ? (hQ.data() + static_cast<size_t>(m) * static_cast<size_t>(K))
                  : nullptr;

        double norm_sq = 0.0;
        uint64_t base = static_cast<uint64_t>(j) * static_cast<uint64_t>(K);
        for (int k = 0; k < K; ++k) {
            double noise = cbrng_gaussian(seed, kStreamDocU1, kStreamDocU2,
                                          base + static_cast<uint64_t>(k));
            double v = plant
                           ? (static_cast<double>(planted_q[k]) + 0.3 * noise)
                           : noise;
            tmp[static_cast<size_t>(k)] = v;
            norm_sq += v * v;
        }
        double inv_norm = (norm_sq > 0.0) ? (1.0 / std::sqrt(norm_sq)) : 0.0;
        float* row = hD.data() + static_cast<size_t>(j) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            row[k] = static_cast<float>(tmp[static_cast<size_t>(k)] * inv_norm);
        }
    }
}

// Selects either all Q rows (when Q*D*K <= 4e9 or requested_rows >= Q) or a
// deterministic seeded random subset of rows for tractable CPU verification.
inline std::vector<int> select_verify_rows(int Q, int D, int K, uint64_t seed,
                                           int requested_rows,
                                           bool& is_full_verify) {
    int n = 0;
    if (requested_rows > 0) {
        n = std::min(requested_rows, Q);
    } else {
        // Overflow-safe check for Q * D * K <= kFullVerifyOpLimit.
        bool fits =
            (static_cast<uint64_t>(Q) <=
             kFullVerifyOpLimit / static_cast<uint64_t>(D)) &&
            (static_cast<uint64_t>(Q) * static_cast<uint64_t>(D) <=
             kFullVerifyOpLimit / static_cast<uint64_t>(K));
        n = fits ? Q : std::min(kDefaultVerifyRows, Q);
    }

    is_full_verify = (n == Q);
    std::vector<int> rows(static_cast<size_t>(Q));
    std::iota(rows.begin(), rows.end(), 0);
    if (is_full_verify) {
        return rows;
    }

    // Partial Fisher-Yates shuffle for the first n elements.
    for (int i = 0; i < n; ++i) {
        uint64_t r = cbrng_u64(seed, kStreamVerifyRows, static_cast<uint64_t>(i));
        int swap_idx = i + static_cast<int>(r % static_cast<uint64_t>(Q - i));
        std::swap(rows[static_cast<size_t>(i)],
                  rows[static_cast<size_t>(swap_idx)]);
    }
    rows.resize(static_cast<size_t>(n));
    std::sort(rows.begin(), rows.end());
    return rows;
}

struct TimingStats {
    double median = 0.0;
    double min = 0.0;
    double max = 0.0;
    double q1 = 0.0;
    double q3 = 0.0;
    double iqr = 0.0;
};

inline double sorted_quantile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    if (sorted.size() == 1) {
        return sorted[0];
    }
    double pos = p * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = static_cast<size_t>(std::ceil(pos));
    double frac = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline TimingStats compute_timing_stats(std::vector<double> samples) {
    TimingStats stats;
    if (samples.empty()) {
        return stats;
    }
    std::sort(samples.begin(), samples.end());
    stats.min = samples.front();
    stats.max = samples.back();
    stats.q1 = sorted_quantile(samples, 0.25);
    stats.median = sorted_quantile(samples, 0.50);
    stats.q3 = sorted_quantile(samples, 0.75);
    stats.iqr = stats.q3 - stats.q1;
    return stats;
}
