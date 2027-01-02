# gpusc

[English](README.md) | [简体中文](README.zh-CN.md)

GPU-accelerated bulk DXIL-to-native-ISA shader compiler

![End-to-End Benchmark](docs/benchmark.svg)

## Motivation

I was inspired by [gpucc](https://github.com/kklemon/gpucc), could you do the same for shader compilation? Shaders are typically massively parallel (there are a lot of them per video game) and you already have a GPU available to play games on. While investigating how to speed up shader compilation in some of my favorite games (ahem GTA 6) I wondered if a similar approach was viable.

It's a shader compiler shader! Ok fine it's a shader compiler kernel. That doesn't sound as cool though :(

## Build

```bash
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

# Compile each shader under N code generator settings in parallel and keep the one estimated to run fastest
./build/gpusc --target rdna3 --search 32 shaders/compiled/dxil -o out_rdna3/
```

### Tests & Benchmarks

```bash
make test                                                                      # 7/7 targets bit-exact + 21/21 live RX 7900 XTX RDNA3 execution
make test-sass                                                                 # 4/4 SASS targets bit-exact + 21/21 live RTX 4090 (sm_89) & RTX 2070 SUPER (sm_75) execution
make bench                                                                     # End-to-end bulk throughput (256..16,384 shaders, RDNA3 & SASS)
make build/ref_amdclang.hsaco build/bench_exec_eff && ./build/bench_exec_eff   # Emitted RDNA3 runtime vs AMD LLVM -O3 -ffast-math
make tune TUNE_TARGET=1 TRAIN=dir HELDOUT=dir                                  # Evolve better default settings on the GPU (10,240 settings x 48 shaders in ~4 s)
```

## Emitted ISA Performance

Execution speed of `gpusc`-emitted native machine code relative to AMD LLVM `-O3 -ffast-math` (RDNA3) and NVIDIA `nvcc -O3 -use_fast_math` (SASS `sm_89`) — higher is better, 100% = parity. Medians over 4M threads on an RX 7900 XTX and an RTX 4090. At this size most of these shaders are limited by memory bandwidth, so parity is the practical ceiling:

![Emitted ISA Performance (higher is better)](docs/efficiency.svg)

On 96 generated compute-bound shaders (arithmetic in a loop, little memory traffic), geometric mean speed relative to the same vendor compilers is 104% on the RX 7900 XTX, and 101% on both the RTX 4090 and the RTX 2070 SUPER. Individual shaders range from about 0.83x to 1.4x. Small counted loops are unrolled up to 4x by default (`unroll` in `GpuscTune`), which makes their code larger and slower to compile; `--search` also tries 8x.

Unrelated shaders sharing a wave or warp mostly run one after the other, so the compiler gives each shader a wave of its own while there is room, starts the largest first, and lets every worker fetch its next shader as soon as it is free. Only copies of a shader, `--search` settings of one shader, and very large batches put more lanes of a wave to work.

## Test Suite Compliance

- **Bundled compute execution suite** ([`shaders/hlsl/`](shaders/hlsl/)): **21/21 passed** live hardware execution against CPU reference on **AMD RX 7900 XTX** (`gfx1100` `.hsaco`), **NVIDIA RTX 4090** (`sm_89` direct `.cubin`, zero PTX/JIT), and **NVIDIA RTX 2070 SUPER** (`sm_75` direct `.cubin`, zero PTX/JIT), plus **21/21** clean disassembly across all 7 targets (`llvm-objdump` on `gfx1030`/`gfx1100`/`gfx1200` and `nvdisasm` on `sm_75`/`sm_80`/`sm_86`/`sm_89`, zero WAR hazards).
  - `cs_atomic_cas`, `cs_atomic_hist`, `cs_bitfield_ops`, `cs_bitonic_compare`, `cs_bitops_hash`, `cs_bloom_threshold`, `cs_branch_select`, `cs_const_divide`, `cs_frustum_cull`, `cs_lighting_pbr`, `cs_loop_reduce`, `cs_mandelbrot`, `cs_matrix_skinning`, `cs_noise_fbm`, `cs_particle_sim`, `cs_raw_buffer`, `cs_sdf_raymarch`, `cs_sine_affine`, `cs_switch_material`, `cs_trig_suite`, `cs_vector_math`.
- **Differential HLSL fuzzer**: **2,240/2,400** random control-flow/loop/switch/barrier compute shaders compiled and matched scalar DXIL reference live on RX 7900 XTX with **0 mismatches** (remaining 160 rejected cleanly).
- **Adversarial live hardware probe suite**: **53/53** targeted probes (nested loops, PHI coalescing swaps, scalarized loop bounds/exits, 64-bit signed div/rem & CAS, `groupshared` LDS + `cmpxchg`, local `alloca` arrays, constant globals, 2D/3D `numthreads`, SM 6.6 `createHandleFromBinding`, multi-resource pointer tables, >64-BB CFGs) passed live on RX 7900 XTX or rejected unsupported ops explicitly with **0 mismatches**.
- **[Microsoft DirectXShaderCompiler (DXC)](https://github.com/microsoft/DirectXShaderCompiler) `HLSLFileCheck` compute suite** (213 SM 6.0–6.6 compute shaders): **132/213** compile cleanly to all 7 targets (**924/924** outputs disassemble with zero invalid instructions under AMD `llvm-mc` on `gfx1030`/`gfx1100`/`gfx1200` and NVIDIA `nvdisasm -c` on `sm_75`/`sm_80`/`sm_86`/`sm_89`) — including real DirectX samples `samples/MiniEngine/{AdaptExposure,FXAAResolveWorkQueue,Particle*Sort*,ParticleBinCulling}CS`, `samples/d3d11/{BC7Decode,ComputeShaderSort11*,FluidCS11_*,NBodyGravityCS11,OIT_CreatePrefixSum_Pass1_CS,ReduceToSingleCS,TessellatorCS40_*}`, and `samples/d3d12/d12_nBodyGravityCS` (remaining 81 reject explicitly with zero silent miscompiles: texture/sampler descriptors, wave/quad/derivative ops, `f64`/`f16`/`i16` scalar arithmetic, and SM 6.6 bindless resource heaps).

## License

[Apache-2.0](LICENSE)
