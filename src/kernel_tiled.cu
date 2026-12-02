#include "common.cuh"
#include "kernels.cuh"

constexpr int kTileSize = 32;

// Optimization 2 (Shared-Memory Tiling)
// Hypothesis: Tiling both Q (Q x K) and D_T (K x D) into 32x32 shared-memory
// tiles with coalesced global loads allows each loaded element to be reused 32
// times from on-chip shared memory, reducing global memory traffic by roughly
// the tile factor (~32x vs. the un-tiled coalesced kernel).
__global__ void tiled_kernel(const float* __restrict__ Q_mat,
                             const float* __restrict__ DT_mat,
                             float* __restrict__ S_mat,
                             int Q, int D, int K) {
    // +1 padding avoids bank conflicts on column-wise accesses to Qs.
    __shared__ float Qs[kTileSize][kTileSize + 1];
    __shared__ float Ds[kTileSize][kTileSize];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * kTileSize + ty;
    const int col = blockIdx.x * kTileSize + tx;

    const size_t k_stride = static_cast<size_t>(K);
    const size_t d_stride = static_cast<size_t>(D);

    float acc = 0.0f;
    for (int t0 = 0; t0 < K; t0 += kTileSize) {
        const int q_k = t0 + tx;
        const int d_k = t0 + ty;

        // Coalesced global reads with zero-fill outside ragged boundaries.
        Qs[ty][tx] = (row < Q && q_k < K)
                         ? Q_mat[static_cast<size_t>(row) * k_stride +
                                 static_cast<size_t>(q_k)]
                         : 0.0f;
        Ds[ty][tx] = (d_k < K && col < D)
                         ? DT_mat[static_cast<size_t>(d_k) * d_stride +
                                  static_cast<size_t>(col)]
                         : 0.0f;

        __syncthreads();

#pragma unroll
        for (int t = 0; t < kTileSize; ++t) {
            acc = fmaf(Qs[ty][t], Ds[t][tx], acc);
        }

        __syncthreads();
    }

    if (row < Q && col < D) {
        S_mat[static_cast<size_t>(row) * d_stride + static_cast<size_t>(col)] =
            acc;
    }
}

bool launch_tiled(const float* dQ, const float* dDT, float* dS,
                  int Q, int D, int K, cudaStream_t s) {
    const dim3 block(kTileSize, kTileSize, 1);
    const dim3 grid(ceil_div(D, kTileSize), ceil_div(Q, kTileSize), 1);
    tiled_kernel<<<grid, block, 0, s>>>(dQ, dDT, dS, Q, D, K);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

int blocks_per_sm_tiled() {
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, tiled_kernel, kTileSize * kTileSize, 0));
    return blocks;
}

int threads_per_block_tiled() {
    return kTileSize * kTileSize;
}
