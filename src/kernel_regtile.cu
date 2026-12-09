#include <cstdint>

#include "common.cuh"
#include "kernels.cuh"

// Optimization 4 (Shared-Memory Tiling + 2D Register Tiling + float4)
// Each block computes a BM x BN = 128 x 128 tile of S with 256 threads
// (16 x 16); each thread owns a TM x TN = 8 x 8 sub-tile held in 64 registers.
//
// Hypothesis: ncu shows `coarsened` is shared-memory bound (L1/TEX 74.7%,
// issue slots only ~24% busy) at 1.25 shared loads per FMA. Per k-step, a
// thread here loads 8 Q values + 8 D_T values from shared memory (as 4 x
// LDS.128) and reuses them across 8 x 8 = 64 FMAs:
//   - shared loads per FMA: 16 / 64 = 0.25 (5x fewer than `coarsened`), and
//     4x fewer shared-load *instructions* again thanks to 128-bit LDS;
//   - each global element is reused 128x from shared memory (vs 32x / 128x),
//     halving global read traffic vs `coarsened` (AI ~ 2x higher);
//   - 64 independent FMA chains per thread give ample ILP, so 2 blocks/SM
//     (16 warps, 33% occupancy) are enough to keep the FMA pipes fed.
//
// Layout details:
//   - Q tile is stored transposed (Qs[k][m]) so a thread's 8 rows are
//     contiguous and readable as float4. Row stride BM + 4 keeps both the
//     transposing scalar stores bank-conflict-free and 16-byte alignment.
//   - A thread's 8 rows/cols are split as two groups of 4 spaced BM/2 (BN/2)
//     apart (rows ty*4 + {0..3} and 64 + ty*4 + {0..3}). Each LDS.128 phase
//     (8 threads) then reads 128 contiguous bytes -> no bank conflicts, and a
//     warp's float4 stores to S cover contiguous 256-byte row segments.
//   - kVec=true (K % 4 == 0, D % 4 == 0, 16-byte aligned pointers) uses
//     LDG.128 / STG.128; kVec=false uses scalar bounds-checked accesses so
//     ragged shapes (e.g. 97x211x131) stay correct. Out-of-range elements are
//     zero-filled, so the inner loop needs no bounds checks.
// Accumulation is plain FP32 fmaf, same as every other kernel.

namespace {

constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 8;
constexpr int kTM = 8;
constexpr int kTN = 8;
constexpr int kThreadsX = kBN / kTN;               // 16
constexpr int kThreadsY = kBM / kTM;               // 16
constexpr int kThreads = kThreadsX * kThreadsY;    // 256
constexpr int kQsStride = kBM + 4;                 // 132 floats (528 B)

static_assert(kBM * kBK == 4 * kThreads, "one float4 of Q per thread");
static_assert(kBK * kBN == 4 * kThreads, "one float4 of D_T per thread");
static_assert(kTM == 8 && kTN == 8, "thread tile is split as 2 x float4");

template <bool kVec>
__global__ void __launch_bounds__(kThreads, 2)
regtile_kernel(const float* __restrict__ Q_mat,
               const float* __restrict__ DT_mat,
               float* __restrict__ S_mat,
               int Q, int D, int K) {
    __shared__ __align__(16) float Qs[kBK][kQsStride];
    __shared__ __align__(16) float Ds[kBK][kBN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kThreadsX + tx;

    const int row_block_base = blockIdx.y * kBM;
    const int col_block_base = blockIdx.x * kBN;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t d_stride = static_cast<size_t>(D);

    // Global -> shared load mapping (one float4-sized chunk per thread).
    // Q tile (BM x BK): 2 chunks of 4 along k per row.
    const int q_ld_row = tid / (kBK / 4);          // 0..127
    const int q_ld_col = (tid % (kBK / 4)) * 4;    // 0 or 4
    // D_T tile (BK x BN): 32 chunks of 4 along d per k-row.
    const int d_ld_row = tid / (kBN / 4);          // 0..7
    const int d_ld_col = (tid % (kBN / 4)) * 4;    // 0..124

    const int g_q_row = row_block_base + q_ld_row;
    const int g_d_col = col_block_base + d_ld_col;

    float acc[kTM][kTN];
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kTN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (int t0 = 0; t0 < K; t0 += kBK) {
        // ---- Q tile: global (row-major, along k) -> Qs[k][m] (transposed).
        float qv[4];
        const int g_q_k = t0 + q_ld_col;
        if constexpr (kVec) {
            // K % 4 == 0 => the 4-wide chunk is either fully in or fully out.
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (g_q_row < Q && g_q_k < K) {
                v = *reinterpret_cast<const float4*>(
                    Q_mat + static_cast<size_t>(g_q_row) * k_stride + g_q_k);
            }
            qv[0] = v.x; qv[1] = v.y; qv[2] = v.z; qv[3] = v.w;
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int k = g_q_k + e;
                qv[e] = (g_q_row < Q && k < K)
                            ? Q_mat[static_cast<size_t>(g_q_row) * k_stride +
                                    static_cast<size_t>(k)]
                            : 0.0f;
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            Qs[q_ld_col + e][q_ld_row] = qv[e];
        }

        // ---- D_T tile: global (row-major, along d) -> Ds[k][n] (same order).
        const int g_d_k = t0 + d_ld_row;
        if constexpr (kVec) {
            // D % 4 == 0 => the 4-wide chunk is either fully in or fully out.
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (g_d_k < K && g_d_col < D) {
                v = *reinterpret_cast<const float4*>(
                    DT_mat + static_cast<size_t>(g_d_k) * d_stride + g_d_col);
            }
            *reinterpret_cast<float4*>(&Ds[d_ld_row][d_ld_col]) = v;
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c = g_d_col + e;
                Ds[d_ld_row][d_ld_col + e] =
                    (g_d_k < K && c < D)
                        ? DT_mat[static_cast<size_t>(g_d_k) * d_stride +
                                 static_cast<size_t>(c)]
                        : 0.0f;
            }
        }

        __syncthreads();

        // ---- Outer-product accumulation over the BK slice.
#pragma unroll
        for (int k = 0; k < kBK; ++k) {
            const float4 a_lo =
                *reinterpret_cast<const float4*>(&Qs[k][ty * 4]);
            const float4 a_hi =
                *reinterpret_cast<const float4*>(&Qs[k][kBM / 2 + ty * 4]);
            const float4 b_lo =
                *reinterpret_cast<const float4*>(&Ds[k][tx * 4]);
            const float4 b_hi =
                *reinterpret_cast<const float4*>(&Ds[k][kBN / 2 + tx * 4]);

            const float a[kTM] = {a_lo.x, a_lo.y, a_lo.z, a_lo.w,
                                  a_hi.x, a_hi.y, a_hi.z, a_hi.w};
            const float b[kTN] = {b_lo.x, b_lo.y, b_lo.z, b_lo.w,
                                  b_hi.x, b_hi.y, b_hi.z, b_hi.w};
#pragma unroll
            for (int i = 0; i < kTM; ++i) {
#pragma unroll
                for (int j = 0; j < kTN; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }

        __syncthreads();
    }

    // ---- Write the 8 x 8 thread tile (2 row groups x 2 col groups of 4).
#pragma unroll
    for (int i = 0; i < kTM; ++i) {
        const int row = row_block_base + (i / 4) * (kBM / 2) + ty * 4 + (i % 4);
        if (row >= Q) continue;
        float* s_row = S_mat + static_cast<size_t>(row) * d_stride;
#pragma unroll
        for (int jg = 0; jg < 2; ++jg) {
            const int col = col_block_base + jg * (kBN / 2) + tx * 4;
            if constexpr (kVec) {
                if (col < D) {
                    *reinterpret_cast<float4*>(s_row + col) =
                        make_float4(acc[i][jg * 4 + 0], acc[i][jg * 4 + 1],
                                    acc[i][jg * 4 + 2], acc[i][jg * 4 + 3]);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (col + e < D) {
                        s_row[col + e] = acc[i][jg * 4 + e];
                    }
                }
            }
        }
    }
}

bool is_aligned16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
}

}  // namespace

bool launch_regtile(const float* dQ, const float* dDT, float* dS,
                    int Q, int D, int K, cudaStream_t s) {
    const dim3 block(kThreadsX, kThreadsY, 1);
    const dim3 grid(ceil_div(D, kBN), ceil_div(Q, kBM), 1);
    const bool vec = (K % 4 == 0) && (D % 4 == 0) && is_aligned16(dQ) &&
                     is_aligned16(dDT) && is_aligned16(dS);
    if (vec) {
        regtile_kernel<true><<<grid, block, 0, s>>>(dQ, dDT, dS, Q, D, K);
    } else {
        regtile_kernel<false><<<grid, block, 0, s>>>(dQ, dDT, dS, Q, D, K);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

int blocks_per_sm_regtile() {
    // Both instantiations have the same block size and shared memory; report
    // the vectorized one used for the benchmark sizes.
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, regtile_kernel<true>, kThreads, 0));
    return blocks;
}

int threads_per_block_regtile() {
    return kThreads;
}
