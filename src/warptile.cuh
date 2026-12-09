#pragma once

#include <cstdint>

#include "common.cuh"

// Optimization 5 (Warp Tiling), ported from Colin's Lab 3 (MLP option) v4 kernel
// and adapted to this project: reads D_T (K x D) instead of the out x in weight
// matrix, adds the float4 global load/store path from `regtile`, uses size_t
// indexing and fmaf, and drops the MLP's fused bias + ReLU (S has neither).
//
// Three tile levels:
//   block  BM x BN   staged in shared memory per BK step (like `regtile`)
//   warp   WM x WN = 64 x 32   the part of the block tile one warp computes
//   thread 2 x 2 sub-tiles of 4 x 4 = 64 outputs per thread (like `regtile`)
// Lanes of a warp are laid out 8 (rows) x 4 (cols); lane (lr, lc) owns sub-tiles
// starting at warp rows im*32 + lr*4 and warp cols jn*16 + lc*4 (im, jn in {0,1}).
//
// Hypothesis: shared loads per FMA stay at 0.25 (16 loads per 64 FMAs), but the
// warp's footprint shrinks from 16 rows x 128 cols (`regtile`) to 64 x 32. Per
// k-step a warp now reads 8 + 4 distinct float4s from shared memory instead of
// 4 + 32, i.e. 4 instead of 6 shared-memory wavefronts per 2048 FMAs (~1.5x less
// shared bandwidth per FMA), so more of the issue bandwidth goes to FMAs.
//
// Combining methods (`hybrid` kernel + gemm_bench "combo" group). The same
// template also takes two orthogonal switches, so every combination of the
// optimizations runs through one code path and can be measured head to head:
//   kSplit   false: warp-tile lane layout above (`warptile`).
//            true:  `regtile`'s layout. Threads form a (BN/8) x (BM/8) grid and
//                   thread (tx, ty) owns rows {0, BM/2} + ty*4 + 0..3 and cols
//                   {0, BN/2} + tx*4 + 0..3. At 128x128x8 / 1 stage this is
//                   exactly `regtile` (same loads, same smem layout, same math).
//   kStages  1: load tile -> sync -> compute -> sync (as `regtile`/`warptile`).
//            2: double buffering with register staging. Global loads for tile
//               t+1 are issued before computing tile t from the other smem
//               buffer and stored after it, so global latency overlaps the FMAs
//               and only one __syncthreads per BK step is needed. Costs the
//               staging registers (8 at BK=8, 16 at BK=16 on the float4 path)
//               and 2x shared memory.
//
// `warptile` = <128,128,8, kSplit=false, 1 stage>; bench/gemm_bench.cu sweeps
// BM x BN x BK and the combo switches, so all of them run exactly the same code.

namespace warptile {

constexpr int kWM = 64;                 // rows of S per warp
constexpr int kWN = 32;                 // cols of S per warp
constexpr int kLM = 8;                  // lanes along rows
constexpr int kLN = 4;                  // lanes along cols
constexpr int kTM = 4;                  // rows of one thread sub-tile
constexpr int kTN = 4;                  // cols of one thread sub-tile
constexpr int kWSubM = kLM * kTM;       // 32
constexpr int kWSubN = kLN * kTN;       // 16
constexpr int kWMIter = kWM / kWSubM;   // 2
constexpr int kWNIter = kWN / kWSubN;   // 2
constexpr int kPad = 4;                 // Qs row padding (keeps 16 B alignment)
constexpr int kMaxStaticSmem = 48 * 1024;
static_assert(kLM * kLN == 32, "a warp has 32 lanes");
static_assert(kTM == 4 && kTN == 4, "sub-tile rows/cols are read as one float4");

// 64 outputs per thread in both layouts, so the thread count only depends on
// the block tile.
template <int BM, int BN>
__host__ __device__ constexpr int threads_of() {
    return (BM / kWM) * (BN / kWN) * 32;
}

// Ask for enough resident blocks that 128 regs/thread x threads fill the 64K-reg
// file (256 thr -> 2 blocks), i.e. cap every config at 128 regs. (Before the
// Stager refactor the 128x128x8 float4 path compiled to 143 regs uncapped and
// only 1 block fit per SM; it now needs 127 either way, but larger BK / 2-stage
// configs would still exceed 128 without the cap.)
template <int BM, int BN>
__host__ __device__ constexpr int min_blocks_of() {
    return (512 / threads_of<BM, BN>()) > 0 ? (512 / threads_of<BM, BN>()) : 1;
}

template <int BM, int BN, int BK, int kStages>
__host__ __device__ constexpr int smem_bytes_of() {
    return kStages * (BK * (BM + kPad) + BK * BN) * 4;
}

__host__ __device__ constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

// Global -> register -> shared staging of one BK step. Splitting the load
// (registers) from the store (shared) is what lets kStages = 2 overlap the
// global latency of tile t+1 with the FMAs of tile t.
template <int BM, int BN, int BK, int NT, bool kVec>
struct Stager {
    static constexpr int kQChunks = kVec ? BM * BK / 4 : BM * BK;
    static constexpr int kDChunks = kVec ? BK * BN / 4 : BK * BN;
    static constexpr int kQIt = cdiv(kQChunks, NT);
    static constexpr int kDIt = cdiv(kDChunks, NT);
    static constexpr int kW = kVec ? 4 : 1;  // floats per chunk

    float q[kQIt * kW];
    float d[kDIt * kW];

    __device__ __forceinline__ void load(const float* __restrict__ Q_mat,
                                         const float* __restrict__ DT_mat,
                                         int tid, int row0, int col0, int k0,
                                         int Q, int D, int K) {
        const size_t k_stride = static_cast<size_t>(K);
        const size_t d_stride = static_cast<size_t>(D);
#pragma unroll
        for (int u = 0; u < kQIt; ++u) {
            const int c = tid + u * NT;
            if (kQChunks % NT == 0 || c < kQChunks) {
                if constexpr (kVec) {
                    const int gr = row0 + c / (BK / 4);
                    const int gk = k0 + (c % (BK / 4)) * 4;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (gr < Q && gk < K) {  // K % 4 == 0: chunk fully in or out
                        v = *reinterpret_cast<const float4*>(
                            Q_mat + static_cast<size_t>(gr) * k_stride + gk);
                    }
                    q[u * 4 + 0] = v.x;
                    q[u * 4 + 1] = v.y;
                    q[u * 4 + 2] = v.z;
                    q[u * 4 + 3] = v.w;
                } else {
                    const int gr = row0 + c / BK;
                    const int gk = k0 + c % BK;
                    q[u] = (gr < Q && gk < K)
                               ? Q_mat[static_cast<size_t>(gr) * k_stride +
                                       static_cast<size_t>(gk)]
                               : 0.0f;
                }
            }
        }
#pragma unroll
        for (int u = 0; u < kDIt; ++u) {
            const int c = tid + u * NT;
            if (kDChunks % NT == 0 || c < kDChunks) {
                if constexpr (kVec) {
                    const int gk = k0 + c / (BN / 4);
                    const int gc = col0 + (c % (BN / 4)) * 4;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (gk < K && gc < D) {  // D % 4 == 0: chunk fully in or out
                        v = *reinterpret_cast<const float4*>(
                            DT_mat + static_cast<size_t>(gk) * d_stride + gc);
                    }
                    d[u * 4 + 0] = v.x;
                    d[u * 4 + 1] = v.y;
                    d[u * 4 + 2] = v.z;
                    d[u * 4 + 3] = v.w;
                } else {
                    const int gk = k0 + c / BN;
                    const int gc = col0 + c % BN;
                    d[u] = (gk < K && gc < D)
                               ? DT_mat[static_cast<size_t>(gk) * d_stride +
                                        static_cast<size_t>(gc)]
                               : 0.0f;
                }
            }
        }
    }

    // Qs[k][r] = Q[row0 + r][k0 + k] (transposed), Ds[k][c] = D_T[k0 + k][col0 + c].
    __device__ __forceinline__ void store(float (*Qs)[BM + kPad], float (*Ds)[BN],
                                          int tid) const {
#pragma unroll
        for (int u = 0; u < kQIt; ++u) {
            const int c = tid + u * NT;
            if (kQChunks % NT == 0 || c < kQChunks) {
                if constexpr (kVec) {
                    const int r = c / (BK / 4);
                    const int kc = (c % (BK / 4)) * 4;
                    Qs[kc + 0][r] = q[u * 4 + 0];
                    Qs[kc + 1][r] = q[u * 4 + 1];
                    Qs[kc + 2][r] = q[u * 4 + 2];
                    Qs[kc + 3][r] = q[u * 4 + 3];
                } else {
                    Qs[c % BK][c / BK] = q[u];
                }
            }
        }
#pragma unroll
        for (int u = 0; u < kDIt; ++u) {
            const int c = tid + u * NT;
            if (kDChunks % NT == 0 || c < kDChunks) {
                if constexpr (kVec) {
                    *reinterpret_cast<float4*>(&Ds[c / (BN / 4)][(c % (BN / 4)) * 4]) =
                        make_float4(d[u * 4 + 0], d[u * 4 + 1], d[u * 4 + 2],
                                    d[u * 4 + 3]);
                } else {
                    Ds[c / BN][c % BN] = d[u];
                }
            }
        }
    }
};

template <int BM, int BN, int BK, bool kVec, bool kSplit = false, int kStages = 1>
__global__ void __launch_bounds__(threads_of<BM, BN>(), min_blocks_of<BM, BN>())
warptile_kernel(const float* __restrict__ Q_mat,
                const float* __restrict__ DT_mat,
                float* __restrict__ S_mat,
                int Q, int D, int K) {
    constexpr int NT = threads_of<BM, BN>();
    static_assert(BM % kWM == 0 && BN % kWN == 0, "block tile = whole warp tiles");
    static_assert(BK % 4 == 0, "BK must be a multiple of 4 (float4 chunks along k)");
    static_assert(kStages == 1 || kStages == 2, "1 or 2 shared-memory stages");
    static_assert(smem_bytes_of<BM, BN, BK, kStages>() <= kMaxStaticSmem,
                  "static shared memory is limited to 48 KB");

    __shared__ __align__(16) float Qs[kStages][BK][BM + kPad];
    __shared__ __align__(16) float Ds[kStages][BK][BN];

    const int tid = threadIdx.x;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    // First row / col (within the block tile) of each of the thread's 2 x 2
    // sub-tiles of 4 x 4. Everything below only uses these.
    int rb[kWMIter];
    int cb[kWNIter];
    if constexpr (kSplit) {
        const int tx = tid % (BN / 8);
        const int ty = tid / (BN / 8);
#pragma unroll
        for (int im = 0; im < kWMIter; ++im) rb[im] = im * (BM / 2) + ty * kTM;
#pragma unroll
        for (int jn = 0; jn < kWNIter; ++jn) cb[jn] = jn * (BN / 2) + tx * kTN;
    } else {
        const int warp = tid / 32;
        const int lane = tid % 32;
        const int wm0 = (warp / (BN / kWN)) * kWM;  // warp tile origin in the block
        const int wn0 = (warp % (BN / kWN)) * kWN;
        const int lr = lane / kLN;
        const int lc = lane % kLN;
#pragma unroll
        for (int im = 0; im < kWMIter; ++im) rb[im] = wm0 + im * kWSubM + lr * kTM;
#pragma unroll
        for (int jn = 0; jn < kWNIter; ++jn) cb[jn] = wn0 + jn * kWSubN + lc * kTN;
    }

    float acc[kWMIter * kTM][kWNIter * kTN];
#pragma unroll
    for (int i = 0; i < kWMIter * kTM; ++i) {
#pragma unroll
        for (int j = 0; j < kWNIter * kTN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    // Outer products over one staged BK slice.
    auto compute = [&](int buf) {
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[kWMIter * kTM];
            float b[kWNIter * kTN];
#pragma unroll
            for (int im = 0; im < kWMIter; ++im) {
                const float4 v = *reinterpret_cast<const float4*>(&Qs[buf][k][rb[im]]);
                a[im * kTM + 0] = v.x;
                a[im * kTM + 1] = v.y;
                a[im * kTM + 2] = v.z;
                a[im * kTM + 3] = v.w;
            }
#pragma unroll
            for (int jn = 0; jn < kWNIter; ++jn) {
                const float4 v = *reinterpret_cast<const float4*>(&Ds[buf][k][cb[jn]]);
                b[jn * kTN + 0] = v.x;
                b[jn * kTN + 1] = v.y;
                b[jn * kTN + 2] = v.z;
                b[jn * kTN + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < kWMIter * kTM; ++i) {
#pragma unroll
                for (int j = 0; j < kWNIter * kTN; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }
    };

    Stager<BM, BN, BK, NT, kVec> st;
    if constexpr (kStages == 1) {
        for (int k0 = 0; k0 < K; k0 += BK) {
            st.load(Q_mat, DT_mat, tid, row0, col0, k0, Q, D, K);
            st.store(Qs[0], Ds[0], tid);
            __syncthreads();
            compute(0);
            __syncthreads();
        }
    } else {
        // Prologue: tile 0 -> buffer 0.
        st.load(Q_mat, DT_mat, tid, row0, col0, 0, Q, D, K);
        st.store(Qs[0], Ds[0], tid);
        __syncthreads();
        int buf = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = k0 + BK < K;
            if (has_next) st.load(Q_mat, DT_mat, tid, row0, col0, k0 + BK, Q, D, K);
            compute(buf);
            // buf ^ 1 was last read in the previous step, which every thread
            // finished before that step's __syncthreads -> safe to overwrite.
            if (has_next) st.store(Qs[buf ^ 1], Ds[buf ^ 1], tid);
            __syncthreads();
            buf ^= 1;
        }
    }

    // ---- Write the 2 x 2 sub-tiles of 4 x 4.
#pragma unroll
    for (int im = 0; im < kWMIter; ++im) {
#pragma unroll
        for (int i = 0; i < kTM; ++i) {
            const int gr = row0 + rb[im] + i;
            if (gr >= Q) continue;
            float* s_row = S_mat + static_cast<size_t>(gr) * static_cast<size_t>(D);
            const int ai = im * kTM + i;
#pragma unroll
            for (int jn = 0; jn < kWNIter; ++jn) {
                const int gc = col0 + cb[jn];
                const int bj = jn * kTN;
                if constexpr (kVec) {
                    if (gc < D) {
                        *reinterpret_cast<float4*>(s_row + gc) =
                            make_float4(acc[ai][bj + 0], acc[ai][bj + 1],
                                        acc[ai][bj + 2], acc[ai][bj + 3]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < kTN; ++j) {
                        if (gc + j < D) {
                            s_row[gc + j] = acc[ai][bj + j];
                        }
                    }
                }
            }
        }
    }
}

inline bool aligned16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0;
}

// float4 path only when every row start and pointer is 16-byte aligned.
inline bool use_vec_path(const float* dQ, const float* dDT, const float* dS,
                         int D, int K) {
    return (K % 4 == 0) && (D % 4 == 0) && aligned16(dQ) && aligned16(dDT) &&
           aligned16(dS);
}

template <int BM, int BN, int BK, bool kSplit = false, int kStages = 1>
void launch_cfg(const float* dQ, const float* dDT, float* dS, int Q, int D,
                int K, cudaStream_t s) {
    const dim3 grid(ceil_div(D, BN), ceil_div(Q, BM), 1);
    const dim3 block(threads_of<BM, BN>(), 1, 1);
    if (use_vec_path(dQ, dDT, dS, D, K)) {
        warptile_kernel<BM, BN, BK, true, kSplit, kStages>
            <<<grid, block, 0, s>>>(dQ, dDT, dS, Q, D, K);
    } else {
        warptile_kernel<BM, BN, BK, false, kSplit, kStages>
            <<<grid, block, 0, s>>>(dQ, dDT, dS, Q, D, K);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int BK, bool kSplit = false, int kStages = 1>
int blocks_per_sm_cfg() {
    int blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, warptile_kernel<BM, BN, BK, true, kSplit, kStages>,
        threads_of<BM, BN>(), 0));
    return blocks;
}

}  // namespace warptile
