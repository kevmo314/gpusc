# gpusc

[English](README.md) | [简体中文](README.zh-CN.md)

GPU-accelerated bulk DXIL-to-native-ISA shader compiler (~2,300 LOC, Apache-2.0, zero external host dependencies). Compiles thousands of DirectX DXIL compute shaders in parallel on AMD (ROCm HIP) or NVIDIA (CUDA) GPUs directly to **native binary hardware machine code** — **AMD RDNA2/3/4 (`gfx1030`/`gfx1100`/`gfx1200`)** or **NVIDIA Turing/Ampere/Ada SASS (`sm_75`/`sm_80`/`sm_86`/`sm_89`)** — with no SPIR-V, no PTX, and no driver JIT.

![End-to-End Benchmark](docs/benchmark.svg)

## Motivation

I was inspired by [gpucc](https://github.com/kklemon/gpucc), could you do the same for shader compilation? Shaders are typically massively parallel (there are a lot of them per video game) and you already have a GPU available to play games on. While investigating how to speed up shader compilation in some of my favorite games (ahem GTA 6) I wondered if a similar approach was viable.

## Build

```bash
# Auto-detects ROCm (builds .hsaco kernel) and/or CUDA (builds .cubin kernel); host gpusc has zero deps
make

# Override GPU compiler kernel architecture if needed
make AMD_ARCH=gfx1100 CUDA_ARCH=sm_89
```

## Usage

```bash
# Compile DXIL shader(s) to raw native ISA or wrap into directly executable .hsaco / .cubin ELF
./build/gpusc --target rdna3 --hsaco shaders/compiled/dxil/cs_lighting_pbr.dxil -o out.hsaco
./build/gpusc --target sm89  --cubin shaders/compiled/dxil/cs_lighting_pbr.dxil -o out.cubin

# Bulk-compile a directory of DXIL shaders to any supported native architecture
# Targets: rdna2 (gfx1030), rdna3 (gfx1100), rdna4 (gfx1200), sm75, sm80, sm86, sm89
./build/gpusc --target rdna3 shaders/compiled/dxil -o out_rdna3/
./build/gpusc --target sm89  shaders/compiled/dxil -o out_sm89/

# Select backend explicitly (default: auto -> HIP -> CUDA -> CPU)
./build/gpusc --backend hip  --target rdna3 --repeat 512 shaders/compiled/dxil
./build/gpusc --backend cuda --target sm89  --repeat 512 shaders/compiled/dxil
./build/gpusc --backend cpu  --target sm75  shaders/compiled/dxil
```

### Tests & Benchmarks

```bash
make test                                                                      # 7/7 targets bit-exact + 20/20 live RX 7900 XTX RDNA3 execution
make test-sass                                                                 # 4/4 SASS targets bit-exact + 20/20 live RTX 4090 (sm_89) & RTX 2070 SUPER (sm_75) execution
make bench                                                                     # End-to-end bulk throughput (256..16,384 shaders, RDNA3 & SASS)
make build/ref_amdclang.hsaco build/bench_exec_eff && ./build/bench_exec_eff   # Emitted RDNA3 runtime vs AMD LLVM -O3
```

## Emitted ISA Performance

Execution speed of `gpusc`-emitted native machine code relative to AMD LLVM `-O3` (RDNA3) and NVIDIA `nvcc -O3` (SASS `sm_89`) — higher is better, 100% = parity:

![Emitted ISA Performance (higher is better)](docs/efficiency.svg)

## Test Suite Compliance

- **Bundled compute execution suite** ([`shaders/hlsl/`](shaders/hlsl/)): **20/20 passed** live hardware execution against CPU reference on **AMD RX 7900 XTX** (`gfx1100` `.hsaco`), **NVIDIA RTX 4090** (`sm_89` direct `.cubin`, zero PTX/JIT), and **NVIDIA RTX 2070 SUPER** (`sm_75` direct `.cubin`, zero PTX/JIT), plus **20/20** clean disassembly across all 7 targets (`llvm-objdump` on `gfx1030`/`gfx1100`/`gfx1200` and `nvdisasm` on `sm_75`/`sm_80`/`sm_86`/`sm_89`, zero WAR hazards).
  - `cs_atomic_cas`, `cs_atomic_hist`, `cs_bitfield_ops`, `cs_bitonic_compare`, `cs_bitops_hash`, `cs_bloom_threshold`, `cs_branch_select`, `cs_frustum_cull`, `cs_lighting_pbr`, `cs_loop_reduce`, `cs_mandelbrot`, `cs_matrix_skinning`, `cs_noise_fbm`, `cs_particle_sim`, `cs_raw_buffer`, `cs_sdf_raymarch`, `cs_sine_affine`, `cs_switch_material`, `cs_trig_suite`, `cs_vector_math`.
- **Differential HLSL fuzzer**: **2,240/2,400** random control-flow/loop/switch/barrier compute shaders compiled and matched scalar DXIL reference live on RX 7900 XTX with **0 mismatches** (remaining 160 rejected cleanly).
- **[Microsoft DirectXShaderCompiler (DXC)](https://github.com/microsoft/DirectXShaderCompiler) `HLSLFileCheck` compute suite** (213 SM 6.0–6.6 compute shaders): **23/213** compile cleanly to all 7 targets and disassemble with zero invalid instructions under AMD `llvm-objdump` (`gfx1030`/`gfx1100`/`gfx1200`) and NVIDIA `nvdisasm` (`sm_75`/`sm_80`/`sm_86`/`sm_89`) — including real DirectX samples `samples/MiniEngine/ParticleOuterSortCS` and `samples/d3d11/FluidCS11_{BuildGridCS,ClearGridIndicesCS,DensityCS_Simple}` (remaining 190 reject explicitly with zero silent miscompiles: 144 multi-resource/2D-3D bindings, 16 `groupshared`/LDS, 10 16/64-bit types, 5 SM 6.6 bindless heaps, 5 >768 insts, 10 wave/texture ops).

## License

[Apache-2.0](LICENSE)
