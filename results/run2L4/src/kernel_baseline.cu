#include "common.cuh"
#include "kernels.cuh"

constexpr int kBaselineBlockX = 32;
constexpr int kBaselineBlockY = 8;

// Naive defensible baseline: one thread per output score S[i][j].
// threadIdx.x maps to document index j:
//   - Q[i][k] is a broadcast read across the warp.
//   - D[j][k] is strided by K across adjacent threads (uncoalesced).
//   - S[i][j] writes are coalesced across adjacent threads.
__global__ void baseline_kernel(const float* __restrict__ Q_mat,
                                const float* __restrict__ D_mat,
                                float* __restrict__ S_mat,
                                int Q, int D, int K) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Q || j >= D) {
        return;
    }

    const float* q_row = Q_mat + static_cast<size_t>(i) * static_cast<size_t>(K);
    const float* d_row = D_mat + static_cast<size_t>(j) * static_cast<size_t>(K);

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc = fmaf(q_row[k], d_row[k], acc);
    }
    S_mat[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(j)] = acc;
}

void launch_baseline(const float* dQ, const float* dD, float* dS,
                     int Q, int D, int K, cudaStream_t s) {
    const dim3 block(kBaselineBlockX, kBaselineBlockY, 1);
    const dim3 grid(ceil_div(D, kBaselineBlockX),
                    ceil_div(Q, kBaselineBlockY), 1);
    baseline_kernel<<<grid, block, 0, s>>>(dQ, dD, dS, Q, D, K);
    CUDA_CHECK(cudaGetLastError());
}

int blocks_per_sm_baseline() {
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, baseline_kernel, kBaselineBlockX * kBaselineBlockY, 0));
    return blocks;
}

int threads_per_block_baseline() {
    return kBaselineBlockX * kBaselineBlockY;
}
