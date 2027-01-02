# gpusc

[English](README.md) | [简体中文](README.zh-CN.md)

基于 GPU 的批量 DXIL 到原生指令集（ISA）着色器编译器（约 5,430 行代码，Apache-2.0 协议，宿主程序零外部依赖）。可在 AMD（ROCm HIP）或 NVIDIA（CUDA）GPU 上并行将数千个 DirectX DXIL 计算着色器直接编译为**原生硬件二进制机器码**——支持 **AMD RDNA2/3/4 (`gfx1030`/`gfx1100`/`gfx1200`)** 与 **NVIDIA Turing/Ampere/Ada SASS (`sm_75`/`sm_80`/`sm_86`/`sm_89`)**，不经过 SPIR-V、不经过 PTX、无需驱动 JIT。

![端到端性能基准测试](docs/benchmark.svg)

## 动机

受 [gpucc](https://github.com/kklemon/gpucc) 的启发，我想到能否对着色器编译做类似的事情？着色器编译天然具有高度并行性（一款游戏通常包含大量着色器），而玩家电脑上本来就装有一张用于玩游戏的 GPU。在研究如何加速我最喜欢的一些游戏（咳咳，GTA 6）的着色器编译时，我想知道类似的方法是否可行。

## 编译

```bash
# 自动检测 ROCm（构建 .hsaco 编译内核）与/或 CUDA（构建 .cubin 编译内核）；宿主程序无外部依赖
make

# 如需指定 GPU 编译内核架构
make AMD_ARCH=gfx1100 CUDA_ARCH=sm_89
```

## 使用方法

```bash
# 将 DXIL 着色器编译为原生机器码，或直接封装为可执行的 .hsaco / .cubin ELF
./build/gpusc --target rdna3 --hsaco shaders/compiled/dxil/cs_lighting_pbr.dxil -o out.hsaco
./build/gpusc --target sm89  --cubin shaders/compiled/dxil/cs_lighting_pbr.dxil -o out.cubin

# 批量编译目录中的所有 DXIL 着色器为任意目标原生指令集
# 目标架构：rdna2 (gfx1030), rdna3 (gfx1100), rdna4 (gfx1200), sm75, sm80, sm86, sm89
./build/gpusc --target rdna3 shaders/compiled/dxil -o out_rdna3/
./build/gpusc --target sm89  shaders/compiled/dxil -o out_sm89/

# 手动指定后端（默认 auto：HIP -> CUDA -> CPU）
./build/gpusc --backend hip  --target rdna3 --repeat 512 shaders/compiled/dxil
./build/gpusc --backend cuda --target sm89  --repeat 512 shaders/compiled/dxil
./build/gpusc --backend cpu  --target sm75  shaders/compiled/dxil

# 并行尝试 N 组代码生成参数，保留预计运行最快的结果
./build/gpusc --target rdna3 --search 32 shaders/compiled/dxil -o out_rdna3/
```

### 测试与基准测试

```bash
make test                                                                      # 7/7 目标架构校验 + 21/21 RX 7900 XTX RDNA3 实机执行测试
make test-sass                                                                 # 4/4 SASS 目标校验 + 21/21 RTX 4090 (sm_89) 与 RTX 2070 SUPER (sm_75) 实机执行测试
make bench                                                                     # 端到端批量编译吞吐测试（256..16,384 着色器，RDNA3 & SASS）
make build/ref_amdclang.hsaco build/bench_exec_eff && ./build/bench_exec_eff   # 生成的 RDNA3 指令执行性能 vs AMD LLVM -O3 -ffast-math
```

## 生成指令执行性能

`gpusc` 生成的原生硬件机器码相对于 AMD LLVM `-O3 -ffast-math`（RDNA3）与 NVIDIA `nvcc -O3 -use_fast_math`（SASS `sm_89`）的执行速度（越高越好，100% = 持平）。数据为 RX 7900 XTX 与 RTX 4090 在 400 万线程下的实测中位数。在此规模下多数着色器受显存带宽限制，因此持平即为实际上限：

![生成指令执行性能（越高越好）](docs/efficiency.svg)

在 96 个随机生成的计算密集型着色器（循环内算术，几乎不访问显存）上，相对于同样的厂商编译器，几何平均速度在 RX 7900 XTX 上为 104%，在 RTX 4090 与 RTX 2070 SUPER 上均为 101%；单个着色器约在 0.83 至 1.4 倍之间。小型计数循环默认最多展开 4 倍（`GpuscTune` 的 `unroll`），代码因此变大，编译也更慢；`--search` 还会尝试 8 倍。

共用一个 wave/warp 的不同着色器基本上只能依次执行，因此只要还有空位，编译器就让每个着色器独占一个 wave，从最大的开始，并让每个工作者空闲后立即领取下一个着色器。只有同一着色器的多个副本、`--search` 对同一着色器的不同设置以及非常大的批次，才会同时启用一个 wave 中的更多通道。

## 测试套件合规性

- **内置计算着色器实机测试集**（[`shaders/hlsl/`](shaders/hlsl/)）：**21/21 全部通过** **AMD RX 7900 XTX**（`gfx1100` `.hsaco`）、**NVIDIA RTX 4090**（`sm_89` 原生 `.cubin`，零 PTX / 零 JIT）以及 **NVIDIA RTX 2070 SUPER**（`sm_75` 原生 `.cubin`，零 PTX / 零 JIT）实机数值校验，且全部 7 个目标架构 **21/21** 反汇编零错误（`llvm-objdump` 验证 `gfx1030`/`gfx1100`/`gfx1200`，`nvdisasm` 验证 `sm_75`/`sm_80`/`sm_86`/`sm_89`，零 WAR 冒险）。
  - `cs_atomic_cas`, `cs_atomic_hist`, `cs_bitfield_ops`, `cs_bitonic_compare`, `cs_bitops_hash`, `cs_bloom_threshold`, `cs_branch_select`, `cs_const_divide`, `cs_frustum_cull`, `cs_lighting_pbr`, `cs_loop_reduce`, `cs_mandelbrot`, `cs_matrix_skinning`, `cs_noise_fbm`, `cs_particle_sim`, `cs_raw_buffer`, `cs_sdf_raymarch`, `cs_sine_affine`, `cs_switch_material`, `cs_trig_suite`, `cs_vector_math`。
- **差分模糊测试（Differential Fuzzer）**：随机生成的 2,400 个含嵌套循环 / `switch` / 屏障的 HLSL 计算着色器中，**2,240/2,400** 在 RX 7900 XTX 上与标量 DXIL 参考解释器 **0 误差匹配**（其余 160 个显式返回不支持或资源超限）。
- **对抗式实机探针测试集**：**53/53** 专项硬件探针（嵌套循环、PHI 合并交换、标量化循环边界/退出、64 位有符号除余与 CAS、`groupshared` LDS 与 `cmpxchg`、局部 `alloca` 数组、常量全局表、2D/3D `numthreads`、SM 6.6 `createHandleFromBinding`、多资源指针表、>64 基本块 CFG）在 RX 7900 XTX 上实机通过或显式拒绝不支持操作，**0 误编译**。
- **[Microsoft DirectXShaderCompiler (DXC)](https://github.com/microsoft/DirectXShaderCompiler) `HLSLFileCheck` 官方计算着色器测试集**（213 个 SM 6.0–6.6 计算着色器）：**132/213** 成功编译为全部 7 个原生目标架构（**924/924** 产出通过 AMD `llvm-mc` 与 NVIDIA `nvdisasm -c` 零错误反汇编）——包含 DirectX 官方示例 `samples/MiniEngine/{AdaptExposure,FXAAResolveWorkQueue,Particle*Sort*,ParticleBinCulling}CS`、`samples/d3d11/{BC7Decode,ComputeShaderSort11*,FluidCS11_*,NBodyGravityCS11,OIT_CreatePrefixSum_Pass1_CS,ReduceToSingleCS,TessellatorCS40_*}` 以及 `samples/d3d12/d12_nBodyGravityCS`（其余 81 个均显式拒绝，无静默误编译：纹理/采样器描述符、Wave/Quad/导数操作、`f64`/`f16`/`i16` 标量算术及 SM 6.6 无绑定资源堆）。

## 许可证

[Apache-2.0](LICENSE)
