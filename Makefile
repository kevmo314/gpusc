CXX       ?= g++
CXXFLAGS  ?= -std=c++17 -O3 -Wall -Wextra -Iinclude
LDFLAGS   ?= -ldl -lpthread
ROCM_CXX  ?= /opt/rocm/bin/amdclang++
AMD_ARCH  ?= gfx1100
NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CUDA_ARCH ?= sm_80

B := build
HDRS := include/gpusc.h src/defs.hpp src/bitstream.hpp src/dxil_ir.hpp \
        src/emit_rdna3.hpp src/emit_ptx.hpp src/pipeline.hpp src/rdna3_elf.bin

.PHONY: all cuda test test-cuda bench clean

all: $(B)/gpusc $(B)/gpusc_kernel.hsaco

$(B):
	@mkdir -p $(B)

$(B)/runtime.o: src/runtime.cpp $(HDRS) | $(B)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(B)/gpusc: src/main.cpp $(B)/runtime.o $(HDRS) | $(B)
	$(CXX) $(CXXFLAGS) src/main.cpp $(B)/runtime.o $(LDFLAGS) -o $@

$(B)/gpusc_kernel.hsaco: src/kernel.cpp $(HDRS) | $(B)
	@if [ -x "$(ROCM_CXX)" ]; then \
		$(ROCM_CXX) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$(AMD_ARCH) -O3 -Iinclude src/kernel.cpp -o $@; \
	fi

$(B)/ref_amdclang.hsaco: tests/ref_amdclang.hip | $(B)
	$(ROCM_CXX) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$(AMD_ARCH) -O3 $< -o $@

cuda: $(B)/gpusc $(B)/gpusc_kernel.ptx

$(B)/gpusc_kernel.ptx: src/kernel.cpp $(HDRS) | $(B)
	$(NVCC) -x cu -ptx -O3 -arch=$(CUDA_ARCH) -Iinclude src/kernel.cpp -o $@

$(B)/gpusc_kernel.cubin: src/kernel.cpp $(HDRS) | $(B)
	$(NVCC) -x cu -cubin -O3 -arch=$(CUDA_ARCH) -Iinclude src/kernel.cpp -o $@

$(B)/test_rdna3_exec: tests/test_rdna3_exec.cpp tests/shader_cases.hpp $(B)/runtime.o $(HDRS) | $(B)
	$(CXX) $(CXXFLAGS) tests/test_rdna3_exec.cpp $(B)/runtime.o $(LDFLAGS) -o $@

$(B)/test_ptx_exec: tests/test_ptx_exec.cpp tests/shader_cases.hpp $(B)/runtime.o $(HDRS) | $(B)
	$(CXX) $(CXXFLAGS) tests/test_ptx_exec.cpp $(B)/runtime.o $(LDFLAGS) -o $@

$(B)/bench_bulk: tests/bench_bulk.cpp $(B)/runtime.o $(HDRS) | $(B)
	$(CXX) $(CXXFLAGS) tests/bench_bulk.cpp $(B)/runtime.o $(LDFLAGS) -o $@

$(B)/bench_exec_eff: tests/bench_exec_eff.cpp $(B)/runtime.o $(HDRS) | $(B)
	$(CXX) $(CXXFLAGS) tests/bench_exec_eff.cpp $(B)/runtime.o $(LDFLAGS) -o $@

test: all $(B)/test_rdna3_exec
	./$(B)/test_rdna3_exec

test-cuda: cuda $(B)/test_ptx_exec
	./$(B)/test_ptx_exec

bench: all $(B)/bench_bulk
	./$(B)/bench_bulk

clean:
	rm -rf $(B)
