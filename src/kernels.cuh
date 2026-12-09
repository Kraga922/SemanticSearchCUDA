#pragma once

#include <cuda_runtime.h>

// Kernel launch interface (fixed for Part 1 & Part 2; main.cu never changes).
// D: D x K row-major, D_T: K x D row-major, Q: Q x K row-major, S: Q x D row-major.
void launch_transpose(const float* dD, float* dDT, int D, int K, cudaStream_t s);
void launch_baseline (const float* dQ, const float* dD,  float* dS, int Q, int D, int K, cudaStream_t s);
void launch_coalesced(const float* dQ, const float* dDT, float* dS, int Q, int D, int K, cudaStream_t s);
bool launch_tiled    (const float* dQ, const float* dDT, float* dS, int Q, int D, int K, cudaStream_t s);
bool launch_coarsened(const float* dQ, const float* dDT, float* dS, int Q, int D, int K, cudaStream_t s);
bool launch_miss     (const float* dQ, const float* dDT, float* dS, int Q, int D, int K, cudaStream_t s);
bool launch_regtile  (const float* dQ, const float* dDT, float* dS, int Q, int D, int K, cudaStream_t s);
bool launch_warptile (const float* dQ, const float* dDT, float* dS, int Q, int D, int K, cudaStream_t s);
bool launch_hybrid   (const float* dQ, const float* dDT, float* dS, int Q, int D, int K, cudaStream_t s);

// Theoretical occupancy query: active blocks per SM (stubs return -1).
int blocks_per_sm_baseline();
int blocks_per_sm_coalesced();
int blocks_per_sm_tiled();
int blocks_per_sm_coarsened();
int blocks_per_sm_miss();
int blocks_per_sm_regtile();
int blocks_per_sm_warptile();
int blocks_per_sm_hybrid();

// Block size query for theoretical occupancy percentage (stubs return -1).
int threads_per_block_baseline();
int threads_per_block_coalesced();
int threads_per_block_tiled();
int threads_per_block_coarsened();
int threads_per_block_miss();
int threads_per_block_regtile();
int threads_per_block_warptile();
int threads_per_block_hybrid();
