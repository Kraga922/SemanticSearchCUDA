NVCC ?= nvcc
TARGET := doc_sim

SRCS := src/main.cu \
        src/kernel_baseline.cu \
        src/kernel_coalesced.cu \
        src/kernel_tiled.cu \
        src/kernel_coarsened.cu

OBJS := $(SRCS:.cu=.o)
HEADERS := src/common.cuh src/kernels.cuh src/reference.hpp

# Declared precision & architecture flags: FP32 only, sm_89 (L4), C++17,
# NO --use_fast_math, NO TF32, NO FP16.
COMMON_FLAGS := -arch=sm_89 -std=c++17 -Xcompiler "-fopenmp -Wall -Wextra"
RELEASE_FLAGS := -O3 -lineinfo $(COMMON_FLAGS)
DEBUG_FLAGS := -G -g $(COMMON_FLAGS)

NVCCFLAGS ?= $(RELEASE_FLAGS)

.PHONY: all clean debug test

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) -o $@ $(OBJS)

src/%.o: src/%.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

debug:
	$(MAKE) clean
	$(MAKE) NVCCFLAGS='$(DEBUG_FLAGS)' $(TARGET)

clean:
	rm -f $(TARGET) $(OBJS)

test:
	bash scripts/run_correctness.sh
