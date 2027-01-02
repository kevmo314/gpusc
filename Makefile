CXX       ?= g++
CXXFLAGS  ?= -std=c++17 -O3 -Wall -Wextra -Iinclude
LDFLAGS   ?= -ldl -lpthread
ROCM_CXX  ?= /opt/rocm/bin/amdclang++
AMD_ARCH  ?= gfx1100
NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CUDA_ARCH ?= sm_89

B := build
HDRS := include/gpusc.h src/defs.hpp src/bitstream.hpp src/dxil_ir.hpp \
        src/emit_rdna.hpp src/emit_sass.hpp src/pipeline.hpp src/rdna3_elf.bin src/sass_elf.bin
KERNELS := $(if $(wildcard $(ROCM_CXX)),$(B)/gpusc_kernel.hsaco) \
           $(if $(wildcard $(NVCC)),$(B)/gpusc_kernel.cubin)

.PHONY: all test test-sass bench tune clean

all: $(B)/gpusc $(KERNELS)

$(B):
	@mkdir -p $(B)

$(B)/runtime.o: src/runtime.cpp $(HDRS) | $(B)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(B)/gpusc: src/main.cpp $(B)/runtime.o $(HDRS) | $(B)
	$(CXX) $(CXXFLAGS) src/main.cpp $(B)/runtime.o $(LDFLAGS) -o $@

$(B)/gpusc_kernel.hsaco: src/kernel.cpp $(HDRS) | $(B)
	$(ROCM_CXX) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$(AMD_ARCH) -O3 -Iinclude src/kernel.cpp -o $@

$(B)/gpusc_kernel.cubin: src/kernel.cpp $(HDRS) | $(B)
	$(NVCC) -x cu -cubin -O3 -arch=$(CUDA_ARCH) -Iinclude src/kernel.cpp -o $@

$(B)/%: tests/%.cpp $(B)/runtime.o $(HDRS) | $(B)
	$(CXX) $(CXXFLAGS) $< $(B)/runtime.o $(LDFLAGS) -o $@

$(B)/ref_amdclang.hsaco: tests/ref_amdclang.hip | $(B)
	$(ROCM_CXX) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$(AMD_ARCH) -O3 -ffast-math $< -o $@

$(B)/ref_nvcc.cubin: tests/ref_amdclang.hip | $(B)
	$(NVCC) -x cu -cubin -O3 -use_fast_math -arch=$(CUDA_ARCH) $< -o $@

test: all $(B)/test_rdna_exec
	./$(B)/test_rdna_exec

test-sass: all $(B)/test_sass_exec
	./$(B)/test_sass_exec

bench: all $(B)/bench_bulk
	./$(B)/bench_bulk

# Search better code generator settings: make tune TUNE_TARGET=1 TRAIN=dir HELDOUT=dir
TUNE_TARGET ?= 1
tune: all $(B)/tune_search
	./$(B)/tune_search $(TUNE_TARGET) $(TRAIN) $(HELDOUT)

clean:
	rm -rf $(B)
