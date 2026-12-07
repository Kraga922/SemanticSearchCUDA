NVCC ?= nvcc
TARGET := doc_sim
BENCH := gemm_bench

SRCS := src/main.cu \
        src/kernel_baseline.cu \
        src/kernel_coalesced.cu \
        src/kernel_tiled.cu \
        src/kernel_coarsened.cu \
        src/kernel_regtile.cu \
        src/kernel_warptile.cu \
        src/kernel_hybrid.cu

OBJS := $(SRCS:.cu=.o)
KERNEL_OBJS := $(filter-out src/main.o,$(OBJS))
HEADERS := src/common.cuh src/kernels.cuh src/reference.hpp src/warptile.cuh

# Declared precision & architecture flags: FP32 only, sm_89 (L4), C++17,
# NO --use_fast_math, NO TF32, NO FP16.
COMMON_FLAGS := -arch=sm_89 -std=c++17 -Xcompiler "-fopenmp -Wall -Wextra"
RELEASE_FLAGS := -O3 -lineinfo $(COMMON_FLAGS)
DEBUG_FLAGS := -G -g $(COMMON_FLAGS)

NVCCFLAGS ?= $(RELEASE_FLAGS)

.PHONY: all clean debug test bench

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $(OBJS)

src/%.o: src/%.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Separate measurement tool, NOT part of doc_sim: warptile tile-size sweep +
# cuBLAS SGEMM (strict FP32) as an external reference ceiling. See bench/gemm_bench.cu.
bench: $(BENCH)

$(BENCH): bench/gemm_bench.cu $(KERNEL_OBJS) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -Isrc -o $@ bench/gemm_bench.cu $(KERNEL_OBJS) -lcublas

debug:
	$(MAKE) clean
	$(MAKE) NVCCFLAGS='$(DEBUG_FLAGS)' $(TARGET)

clean:
	rm -f $(TARGET) $(BENCH) $(OBJS)

test:
	bash scripts/run_correctness.sh
