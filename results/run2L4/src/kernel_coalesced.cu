#include "common.cuh"
#include "kernels.cuh"

constexpr int kTileDim = 32;
constexpr int kTransposeBlockRows = 8;

constexpr int kCoalescedBlockX = 32;
constexpr int kCoalescedBlockY = 8;

// Bounds-safe shared-memory transpose: D (D x K) -> D_T (K x D).
// +1 padding on the inner shared-memory dimension prevents 32-way bank conflicts
// when warps read columns out of the tile.
__global__ void transpose_kernel(const float* __restrict__ D_mat,
                                 float* __restrict__ DT_mat,
                                 int D, int K) {
    __shared__ float tile[kTileDim][kTileDim + 1];

    const int in_c = blockIdx.x * kTileDim + threadIdx.x;
    const int in_r_base = blockIdx.y * kTileDim + threadIdx.y;

    for (int offset = 0; offset < kTileDim; offset += kTransposeBlockRows) {
        const int r = in_r_base + offset;
        if (r < D && in_c < K) {
            tile[threadIdx.y + offset][threadIdx.x] =
                D_mat[static_cast<size_t>(r) * static_cast<size_t>(K) +
                      static_cast<size_t>(in_c)];
        }
    }

    __syncthreads();

    const int out_c = blockIdx.y * kTileDim + threadIdx.x;
    const int out_r_base = blockIdx.x * kTileDim + threadIdx.y;

    for (int offset = 0; offset < kTileDim; offset += kTransposeBlockRows) {
        const int r = out_r_base + offset;
        if (r < K && out_c < D) {
            DT_mat[static_cast<size_t>(r) * static_cast<size_t>(D) +
                   static_cast<size_t>(out_c)] =
                tile[threadIdx.x][threadIdx.y + offset];
        }
    }
}

void launch_transpose(const float* dD, float* dDT, int D, int K, cudaStream_t s) {
    const dim3 block(kTileDim, kTransposeBlockRows, 1);
    const dim3 grid(ceil_div(K, kTileDim), ceil_div(D, kTileDim), 1);
    transpose_kernel<<<grid, block, 0, s>>>(dD, dDT, D, K);
    CUDA_CHECK(cudaGetLastError());
}

// Coalesced similarity kernel: same math as baseline, but reads D_T[k * D + j]
// so adjacent threads in a warp (consecutive j) read adjacent global addresses.
__global__ void coalesced_kernel(const float* __restrict__ Q_mat,
                                 const float* __restrict__ DT_mat,
                                 float* __restrict__ S_mat,
                                 int Q, int D, int K) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Q || j >= D) {
        return;
    }

    const float* q_row = Q_mat + static_cast<size_t>(i) * static_cast<size_t>(K);
    const size_t d_stride = static_cast<size_t>(D);

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float d_val = DT_mat[static_cast<size_t>(k) * d_stride +
                                   static_cast<size_t>(j)];
        acc = fmaf(q_row[k], d_val, acc);
    }
    S_mat[static_cast<size_t>(i) * d_stride + static_cast<size_t>(j)] = acc;
}

void launch_coalesced(const float* dQ, const float* dDT, float* dS,
                      int Q, int D, int K, cudaStream_t s) {
    const dim3 block(kCoalescedBlockX, kCoalescedBlockY, 1);
    const dim3 grid(ceil_div(D, kCoalescedBlockX),
                    ceil_div(Q, kCoalescedBlockY), 1);
    coalesced_kernel<<<grid, block, 0, s>>>(dQ, dDT, dS, Q, D, K);
    CUDA_CHECK(cudaGetLastError());
}

int blocks_per_sm_coalesced() {
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, coalesced_kernel, kCoalescedBlockX * kCoalescedBlockY, 0));
    return blocks;
}

int threads_per_block_coalesced() {
    return kCoalescedBlockX * kCoalescedBlockY;
}
