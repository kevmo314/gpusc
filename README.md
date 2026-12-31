[English](README.md) | [简体中文](README.zh-CN.md)

# gpusc

GPU-accelerated bulk DXIL-to-native-ISA shader compiler (~1,880 LOC, Apache-2.0). Compiles thousands of DirectX DXIL compute shaders in parallel on AMD (ROCm HIP) or NVIDIA (CUDA) GPUs directly to **AMD RDNA3 (`gfx1100`) binary machine code** or **NVIDIA PTX 8.0** (JITs to native SASS), with no SPIR-V intermediate layer.

![End-to-End Benchmark](docs/benchmark.svg)

## Build

```bash
# AMD ROCm (builds gpusc + gfx1100 HIP compiler kernel)
make

# NVIDIA CUDA (builds gpusc + PTX/CUBIN compiler kernel)
make cuda CUDA_ARCH=sm_89
```

## Usage

```bash
# Compile DXIL shader(s) to raw RDNA3 machine code (or wrap into executable .hsaco ELF)
./build/gpusc --target rdna3 --hsaco shaders/compiled/dxil/cs_lighting_pbr.dxil -o out.hsaco

# Bulk-compile a directory of DXIL shaders to RDNA3 or PTX
./build/gpusc --target rdna3 shaders/compiled/dxil -o out_rdna3/
./build/gpusc --target ptx   shaders/compiled/dxil -o out_ptx/

# Select backend explicitly (default: auto -> HIP -> CUDA -> CPU)
./build/gpusc --backend hip  --target rdna3 --repeat 512 shaders/compiled/dxil
./build/gpusc --backend cuda --target ptx   --repeat 512 shaders/compiled/dxil
./build/gpusc --backend cpu  --target rdna3 shaders/compiled/dxil
```

### Tests & Benchmarks

```bash
make test                                              # 20/20 live RX 7900 XTX RDNA3 execution + GPU==CPU check
make test-cuda CUDA_ARCH=sm_89                         # 20/20 live RTX 4090 PTX->SASS execution + GPU==CPU check
make bench                                             # End-to-end bulk throughput (256..16,384 shaders)
make build/ref_amdclang.hsaco build/bench_exec_eff && ./build/bench_exec_eff   # Emitted RDNA3 runtime vs AMD LLVM -O3
```

## Emitted RDNA3 Shader Efficiency

Measured over 4,194,304 threads (200 iterations) on an AMD Radeon RX 7900 XTX against equivalent kernels compiled with `amdclang++ -O3 -ffast-math --offload-arch=gfx1100`:

| Shader | Code Size | VGPRs | `gpusc` | AMD LLVM `-O3` | Efficiency |
|---|---:|---:|---:|---:|---:|
| `cs_sdf_raymarch` | 844 B | 28 | 0.069 ms | 0.089 ms | **129.6%** |
| `cs_sine_affine` | 348 B | 13 | 0.025 ms | 0.027 ms | **106.1%** |
| `cs_matrix_skinning` | 696 B | 30 | 0.165 ms | 0.169 ms | **102.2%** |
| `cs_bloom_threshold` | 1,248 B | 19 | 0.183 ms | 0.181 ms | **99.2%** |
| `cs_lighting_pbr` | 1,556 B | 28 | 0.172 ms | 0.168 ms | **97.5%** |
| `cs_mandelbrot` | 620 B | 22 | 0.107 ms | 0.069 ms | **64.1%** |

## Test Suite Compliance

- **Bundled compute execution suite** ([`shaders/hlsl/`](shaders/hlsl/)): **20/20 passed** live hardware execution against CPU reference on **AMD RX 7900 XTX** (`gfx1100` `.hsaco`, `llvm-objdump` clean) and **NVIDIA RTX 4090** (`sm_89` SASS via `cuModuleLoadDataEx` & `ptxas -arch=sm_89`), plus **20/20** on **RTX 2070 SUPER** (`sm_75`).
  - `cs_atomic_cas`, `cs_atomic_hist`, `cs_bitfield_ops`, `cs_bitonic_compare`, `cs_bitops_hash`, `cs_bloom_threshold`, `cs_branch_select`, `cs_frustum_cull`, `cs_lighting_pbr`, `cs_loop_reduce`, `cs_mandelbrot`, `cs_matrix_skinning`, `cs_noise_fbm`, `cs_particle_sim`, `cs_raw_buffer`, `cs_sdf_raymarch`, `cs_sine_affine`, `cs_switch_material`, `cs_trig_suite`, `cs_vector_math`.
- **Differential HLSL fuzzer**: **2,240/2,400** random control-flow/loop/switch/barrier compute shaders compiled and matched scalar DXIL reference live on RX 7900 XTX with **0 mismatches** (remaining 160 rejected cleanly).
- **[HansKristian-Work/dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv) public compute suite** (153 DXC-compiled SM 6.0–6.6 `.comp` shaders): **24/153** compile cleanly to RDNA3 + PTX and **24/24** disassemble with zero invalid instructions under AMD `llvm-objdump -d --mcpu=gfx1100` (unsupported SM 6.6 bindless/multi-resource/LDS/texture/wave shaders reject explicitly with zero silent miscompiles):
  - Control flow: `conditional-break-into-if-else-if-ladder`, `conditional-break-into-if-else-if-ladder-2`, `interleaved-unrolled-loop-breaks`, `loop-continue`
  - Builtins: `atomic-bin-op` (`root-descriptor`), `atomic-compare-exchange` (`root-descriptor`), `attributes` (`denorm-ftz`, `denorm-preserve`), `fast-mul-div-pair`, `sdiv-by-zero-loop`
  - Raw & structured buffers: `bab-float1`, `structured-float{1,2,3,4,4x4}`, `structured-half1`, `structured-uint{1,2,3,4}`, `raw-buffer-addressing` (+ `ssbo`), `root-bda` (`sm60`)

## License

[Apache-2.0](LICENSE)
