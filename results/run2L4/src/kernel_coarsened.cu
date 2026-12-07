#include "common.cuh"
#include "kernels.cuh"

// Optimization 3 (Shared-Memory Tiling + 1D Register Thread Coarsening)
// Each thread computes COARSE_C output columns along D, keeping its Q value
// in a register across all COARSE_C FMAs for each k-step t.
//
// Hypothesis for coarsened (C=4, BM=32, BK=32, BLOCK_X=32):
//   - Cuts shared-memory loads per FMA from 2.0 (tiled) to (1 + 4)/(2*4) = 0.625
//     loads per FLOP (1.25 shared loads per FMA).
//   - Increases reuse of each Q element from 32x to 128x (BM x BN = 32 x 128).
//   - Exposes 4 independent FMA accumulation chains per thread for ILP.
//
// Negative-result experiment for miss (over-aggressive coarsening):
//   Measured sweep on L4 (Q=1000, D=50000, K=384) with nvcc --ptxas-options=-v:
//     - C=16  <16,16,16,16> :  72 regs, 0 spills, 17472 B smem, 50.0% occ -> 24.42 ms
//     - C=32  <16,16,16,32> :  96 regs, 0 spills, 33856 B smem, 33.3% occ -> 22.82 ms
//     - C=64  <16, 8,16,64> : 127 regs, 0 spills, 33344 B smem, 33.3% occ -> 23.15 ms
//     - C=128 < 8, 4,16,128>: 168 regs, 0 spills, 32928 B smem, 25.0% occ -> 27.01 ms
//     - C=256 < 8, 2,16,256>: 255 regs, 248 B spill stores/loads, 32864 B smem,
//                             16.7% occ -> 80.15 ms (3.4x regression vs coarsened C=4)
//   C=16 and C=32 did not spill on sm_89 and still hid latency; pushing to C=256
//   saturates the 255-reg/thread hardware cap, forces local-memory spills, and
//   collapses theoretical occupancy to 16.7% (2 blocks/SM x 128 threads).
template <int BM, int BK, int BLOCK_X, int COARSE_C>
__global__ void coarsened_tiled_kernel(const float* __restrict__ Q_mat,
                                       const float* __restrict__ DT_mat,
                                       float* __restrict__ S_mat,
                                       int Q, int D, int K) {
    constexpr int BN = BLOCK_X * COARSE_C;
    constexpr int kNumThreads = BM * BLOCK_X;

    __shared__ float Qs[BM][BK + 1];
    __shared__ float Ds[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BLOCK_X + tx;

    const int row_block_base = blockIdx.y * BM;
    const int col_block_base = blockIdx.x * BN;
    const int row = row_block_base + ty;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t d_stride = static_cast<size_t>(D);

    float acc[COARSE_C];
#pragma unroll
    for (int c = 0; c < COARSE_C; ++c) {
        acc[c] = 0.0f;
    }

    for (int t0 = 0; t0 < K; t0 += BK) {
        for (int idx = tid; idx < BM * BK; idx += kNumThreads) {
            const int qr = idx / BK;
            const int qc = idx % BK;
            const int g_r = row_block_base + qr;
            const int g_k = t0 + qc;
            Qs[qr][qc] = (g_r < Q && g_k < K)
                             ? Q_mat[static_cast<size_t>(g_r) * k_stride +
                                     static_cast<size_t>(g_k)]
                             : 0.0f;
        }

        for (int idx = tid; idx < BK * BN; idx += kNumThreads) {
            const int dr = idx / BN;
            const int dc = idx % BN;
            const int g_k = t0 + dr;
            const int g_c = col_block_base + dc;
            Ds[dr][dc] = (g_k < K && g_c < D)
                             ? DT_mat[static_cast<size_t>(g_k) * d_stride +
                                      static_cast<size_t>(g_c)]
                             : 0.0f;
        }

        __syncthreads();

#pragma unroll
        for (int t = 0; t < BK; ++t) {
            const float q_reg = Qs[ty][t];
#pragma unroll
            for (int c = 0; c < COARSE_C; ++c) {
                acc[c] = fmaf(q_reg, Ds[t][tx + c * BLOCK_X], acc[c]);
            }
        }

        __syncthreads();
    }

    if (row < Q) {
#pragma unroll
        for (int c = 0; c < COARSE_C; ++c) {
            const int col = col_block_base + tx + c * BLOCK_X;
            if (col < D) {
                S_mat[static_cast<size_t>(row) * d_stride +
                      static_cast<size_t>(col)] = acc[c];
            }
        }
    }
}

constexpr int kCoarseBM = 32;
constexpr int kCoarseBK = 32;
constexpr int kCoarseBlockX = 32;
constexpr int kCoarseC = 4;

constexpr int kMissBM = 8;
constexpr int kMissBK = 2;
constexpr int kMissBlockX = 16;
constexpr int kMissC = 256;

bool launch_coarsened(const float* dQ, const float* dDT, float* dS,
                      int Q, int D, int K, cudaStream_t s) {
    const dim3 block(kCoarseBlockX, kCoarseBM, 1);
    const dim3 grid(ceil_div(D, kCoarseBlockX * kCoarseC),
                    ceil_div(Q, kCoarseBM), 1);
    coarsened_tiled_kernel<kCoarseBM, kCoarseBK, kCoarseBlockX, kCoarseC>
        <<<grid, block, 0, s>>>(dQ, dDT, dS, Q, D, K);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

int blocks_per_sm_coarsened() {
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks,
        coarsened_tiled_kernel<kCoarseBM, kCoarseBK, kCoarseBlockX, kCoarseC>,
        kCoarseBlockX * kCoarseBM, 0));
    return blocks;
}

int threads_per_block_coarsened() {
    return kCoarseBlockX * kCoarseBM;
}

bool launch_miss(const float* dQ, const float* dDT, float* dS,
                 int Q, int D, int K, cudaStream_t s) {
    const dim3 block(kMissBlockX, kMissBM, 1);
    const dim3 grid(ceil_div(D, kMissBlockX * kMissC),
                    ceil_div(Q, kMissBM), 1);
    coarsened_tiled_kernel<kMissBM, kMissBK, kMissBlockX, kMissC>
        <<<grid, block, 0, s>>>(dQ, dDT, dS, Q, D, K);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

int blocks_per_sm_miss() {
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks,
        coarsened_tiled_kernel<kMissBM, kMissBK, kMissBlockX, kMissC>,
        kMissBlockX * kMissBM, 0));
    return blocks;
}

int threads_per_block_miss() {
    return kMissBlockX * kMissBM;
}
