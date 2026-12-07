#include "common.cuh"
#include "kernels.cuh"
#include "warptile.cuh"

// `warptile`: the warp-tiled kernel from warptile.cuh at its default
// configuration, 128 x 128 block tile, BK = 8, 8 warps (256 threads).
// bench/gemm_bench.cu sweeps BM x BN and BK around this point.

namespace {
constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 8;
}  // namespace

bool launch_warptile(const float* dQ, const float* dDT, float* dS,
                     int Q, int D, int K, cudaStream_t s) {
    warptile::launch_cfg<kBM, kBN, kBK>(dQ, dDT, dS, Q, D, K, s);
    return true;
}

int blocks_per_sm_warptile() {
    return warptile::blocks_per_sm_cfg<kBM, kBN, kBK>();
}

int threads_per_block_warptile() {
    return warptile::threads_of<kBM, kBN>();
}
