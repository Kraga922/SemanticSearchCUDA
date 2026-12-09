#include "common.cuh"
#include "kernels.cuh"
#include "warptile.cuh"

// Optimization 6 (Combined): warp tiling + 2D register tiling + float4 +
// double-buffered shared memory, on a 256 x 128 block tile (BK = 8, 16 warps).
//
// Every earlier optimization stacks here: shared-memory tiling (`tiled`),
// 64 outputs per thread in registers with 128-bit shared loads (`regtile`),
// the 64 x 32 warp-tile lane layout (`warptile`), plus one new method, a
// 2-stage shared-memory pipeline (warptile.cuh, kStages = 2): each thread
// issues the global loads of tile t+1 into 8 staging registers before the FMAs
// of tile t and writes them to the other shared buffer afterwards.
//
// Hypothesis: a 256 x 128 tile reads each global element 2x less often per
// output than 128 x 128 (higher AI), but at 512 threads x 128 regs only one
// block fits per SM, so with a single buffer every __syncthreads idles the whole
// SM (no second block to switch to): measured 6.1 ms vs 5.6 ms for 128 x 128 on
// an RTX 3070. Double buffering hides the global latency inside the block and
// halves the barriers per BK step, so the bigger tile pays off: 5.1 ms (-17%).
// The 8 staging registers still fit (128 regs, 0 spills on sm_89); at BK = 16
// the 16 staging registers spill and double buffering is slower, which is why
// BK stays at 8. gemm_bench's "combo" group measures every combination
// ({warp, regtile} layout x {1, 2} stages x tile sizes) head to head.

namespace {
constexpr int kBM = 256;
constexpr int kBN = 128;
constexpr int kBK = 8;
constexpr bool kSplit = false;  // warp-tile lane layout
constexpr int kStages = 2;      // double-buffered shared memory
}  // namespace

bool launch_hybrid(const float* dQ, const float* dDT, float* dS,
                   int Q, int D, int K, cudaStream_t s) {
    warptile::launch_cfg<kBM, kBN, kBK, kSplit, kStages>(dQ, dDT, dS, Q, D, K, s);
    return true;
}

int blocks_per_sm_hybrid() {
    return warptile::blocks_per_sm_cfg<kBM, kBN, kBK, kSplit, kStages>();
}

int threads_per_block_hybrid() {
    return warptile::threads_of<kBM, kBN>();
}
