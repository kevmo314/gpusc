# gpusc

[English](README.md) | [简体中文](README.zh-CN.md)

基于 GPU 的批量 DXIL 到原生指令集（ISA）着色器编译器（约 1,880 行代码，Apache-2.0 协议）。可在 AMD（ROCm HIP）或 NVIDIA（CUDA）GPU 上并行将数千个 DirectX DXIL 计算着色器直接编译为 **AMD RDNA3 (`gfx1100`) 原生二进制机器码** 或 **NVIDIA PTX 8.0**（由驱动 / `ptxas` 编译为原生 SASS），不经过 SPIR-V 中间层。

![端到端性能基准测试](docs/benchmark.svg)

## 动机

受 [gpucc](https://github.com/kklemon/gpucc) 的启发，我想到能否对着色器编译做类似的事情？着色器编译天然具有高度并行性（一款游戏通常包含大量着色器），而玩家电脑上本来就装有一张用于玩游戏的 GPU。在研究如何加速我最喜欢的一些游戏（咳咳，GTA 6）的着色器编译时，我想知道类似的方法是否可行。

## 编译

```bash
# AMD ROCm（编译 gpusc 及 gfx1100 HIP 编译内核）
make

# NVIDIA CUDA（编译 gpusc 及 PTX/CUBIN 编译内核）
make cuda CUDA_ARCH=sm_89
```

## 使用方法

```bash
# 将 DXIL 着色器编译为原生 RDNA3 机器码（加 --hsaco 可封装为直接可执行的 .hsaco ELF）
./build/gpusc --target rdna3 --hsaco shaders/compiled/dxil/cs_lighting_pbr.dxil -o out.hsaco

# 批量编译目录中的所有 DXIL 着色器为 RDNA3 或 PTX
./build/gpusc --target rdna3 shaders/compiled/dxil -o out_rdna3/
./build/gpusc --target ptx   shaders/compiled/dxil -o out_ptx/

# 手动指定后端（默认 auto：HIP -> CUDA -> CPU）
./build/gpusc --backend hip  --target rdna3 --repeat 512 shaders/compiled/dxil
./build/gpusc --backend cuda --target ptx   --repeat 512 shaders/compiled/dxil
./build/gpusc --backend cpu  --target rdna3 shaders/compiled/dxil
```

### 测试与基准测试

```bash
make test                                              # 20/20 RX 7900 XTX RDNA3 实机执行测试 + GPU==CPU 校验
make test-cuda CUDA_ARCH=sm_89                         # 20/20 RTX 4090 PTX->SASS 实机执行测试 + GPU==CPU 校验
make bench                                             # 端到端批量编译吞吐测试（256..16,384 着色器）
make build/ref_amdclang.hsaco build/bench_exec_eff && ./build/bench_exec_eff   # 生成的 RDNA3 指令执行效率 vs AMD LLVM -O3
```

## 生成指令执行性能

`gpusc` 生成的原生 RDNA3 机器码相对于 AMD LLVM `-O3` 的执行速度（越高越好，100% = 持平）：

![生成指令执行性能 vs LLVM -O3（越高越好）](docs/efficiency.svg)

## 测试套件合规性

- **内置计算着色器实机测试集**（[`shaders/hlsl/`](shaders/hlsl/)）：**20/20 全部通过** **AMD RX 7900 XTX**（`gfx1100` `.hsaco`，`llvm-objdump` 零错误）和 **NVIDIA RTX 4090**（`cuModuleLoadDataEx` 实时编译为 `sm_89` SASS 并通过 `ptxas -arch=sm_89`）实机数值校验，以及 **RTX 2070 SUPER** (`sm_75`) **20/20** 通过。
  - `cs_atomic_cas`, `cs_atomic_hist`, `cs_bitfield_ops`, `cs_bitonic_compare`, `cs_bitops_hash`, `cs_bloom_threshold`, `cs_branch_select`, `cs_frustum_cull`, `cs_lighting_pbr`, `cs_loop_reduce`, `cs_mandelbrot`, `cs_matrix_skinning`, `cs_noise_fbm`, `cs_particle_sim`, `cs_raw_buffer`, `cs_sdf_raymarch`, `cs_sine_affine`, `cs_switch_material`, `cs_trig_suite`, `cs_vector_math`。
- **差分模糊测试（Differential Fuzzer）**：随机生成的 2,400 个含嵌套循环 / `switch` / 屏障的 HLSL 计算着色器中，**2,240/2,400** 在 RX 7900 XTX 上与标量 DXIL 参考解释器 **0 误差匹配**（其余 160 个显式返回不支持或资源超限）。
- **[HansKristian-Work/dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv) 公开计算着色器测试集**（153 个 DXC 编译的 SM 6.0–6.6 `.comp` 着色器）：**24/153** 成功编译为 RDNA3 + PTX，且 **24/24** 全部通过 AMD `llvm-objdump -d --mcpu=gfx1100` 反汇编验证（零非法指令；其余含 SM 6.6 无绑定堆 / 多资源 / LDS / 纹理 / Wave 指令的着色器均显式拒绝，无静默误编译）：
  - 控制流：`conditional-break-into-if-else-if-ladder`、`conditional-break-into-if-else-if-ladder-2`、`interleaved-unrolled-loop-breaks`、`loop-continue`
  - 内建指令：`atomic-bin-op`（`root-descriptor`）、`atomic-compare-exchange`（`root-descriptor`）、`attributes`（`denorm-ftz`、`denorm-preserve`）、`fast-mul-div-pair`、`sdiv-by-zero-loop`
  - 原始与结构化缓冲区：`bab-float1`、`structured-float{1,2,3,4,4x4}`、`structured-half1`、`structured-uint{1,2,3,4}`、`raw-buffer-addressing`（含 `ssbo`）、`root-bda`（`sm60`）

## 许可证

[Apache-2.0](LICENSE)
