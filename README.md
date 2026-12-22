# CudaKernelOpt
Some Common Operators From Naive to SOTA

## 目录

```
CudaKernelOptExercise
├── CMakeLists.txt              # 根构建：C++20/CUDA 20、Release 默认、告警选项、按需加 test/
├── .clang-format               # Google 基础 + 2 空格 + 100 列，配合 docs/CPP_STYLE_GUIDE.md
├── .github/workflows/ci.yml    # GitHub Actions：ubuntu-24.04 + CUDA 12.8，构建 + ctest
├── scripts/run_all.sh          # 配置 + 构建 + ctest + 跑一次 gemm
├── docs/
│   ├── CPP_STYLE_GUIDE.md      # 编码规范（与 CVModelDeploy 一致，含本项目偏离项）
│   ├── g0_naive.md             # g0_naive 的 ncu 分析
│   ├── g1_smem.md              # g1_smem 的 ncu 分析
│   ├── g2_dbuf.md              # g2_dbuf 的 ncu 分析
│   └── g3_streamk.md           # g3_streamk 的 ncu 分析
├── ncuFile/                    # ncu 报告（.ncu-repz，Nsight Compute 直接打开）
├── src/
│   ├── common/
│   │   ├── CudaCheck.h         # CUDAKERNELOPTEXERCISE_CUDA_CHECK 宏，失败抛 std::runtime_error
│   │   └── Bench.h             # 命令行解析、计时、随机数据填充，纯 header
│   └── gemm/
│       ├── CMakeLists.txt      # gemm_kernels / gemm_common 静态库，gemm / gemm_bench 可执行
│       ├── GemmKernels.h       # 启动函数声明，纯 host 头
│       ├── GemmCpAsync.cuh     # cp.async 的 inline __device__ 封装，g2 / g3 共用
│       ├── GemmG0Naive.cu      # 每个 kernel 一个文件：常量、kernel、Launch 函数，device 代码只放这里
│       ├── GemmG1Smem.cu
│       ├── GemmG2Dbuf.cu
│       ├── GemmG3Streamk.cu
│       ├── GemmCommon.h/.cpp   # cuBLAS 参考、校验、计时，gemm 和 gemm_bench 共用，纯 host
│       ├── GemmMain.cpp        # -> build/gemm，固定跑 1024 一组
│       └── GemmBenchMain.cpp   # -> build/gemm_bench，可配置的 benchmark
└── test/                       # GoogleTest，目录与 src/ 一一对应
    ├── CMakeLists.txt          # CudaKernelOptExerciseTests 可执行，注册给 ctest
    ├── main.cpp                # gtest main
    ├── GpuTest.h               # GPU 测试基类，无显卡时 GTEST_SKIP
    ├── common/test_Bench.cpp
    └── gemm/
        ├── test_GemmCommon.cpp
        └── test_GemmKernels.cpp  # 每个 kernel x 形状的参数化测试：block 边界、非方阵、单行/单列、1024、4096
```

## 构建

依赖 CUDA Toolkit（含 nvcc 和 cuBLAS）、CMake >= 3.28、GoogleTest（Ubuntu：`sudo apt install libgtest-dev`）。

```
cmake -S . -B build
cmake --build build -j
```

可执行文件输出到 `build/` 根目录，测试可执行在 `build/test/`。默认按本机显卡的架构编译（`CMAKE_CUDA_ARCHITECTURES=native`）；没有显卡的机器上用 `-DCMAKE_CUDA_ARCHITECTURES=89` 之类的值指定架构。Release 构建带 `-lineinfo`，ncu 能把 SASS 对应回源码行。`-DCUDAKERNELOPTEXERCISE_BUILD_TESTS=OFF` 可跳过测试（此时不需要 GoogleTest）。

一键脚本（首次会自动配置，之后增量构建、跑 ctest 和 gemm）：

```
./scripts/run_all.sh
```

CI（`.github/workflows/ci.yml`）在 ubuntu-24.04 上装 CUDA 12.8 apt 包和 `libgtest-dev`，以 `-DCMAKE_CUDA_ARCHITECTURES=89` 构建，跑 `ctest`。apt 装的 `cuda-nvcc-12-8` 不在 PATH 里，也没有 `/usr/local/cuda` 软链，所以 Configure 显式传 `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`（`CUDAToolkit_ROOT` 只对 `find_package(CUDAToolkit)` 生效，不参与编译器探测）。runner 没有显卡，GPU 测试通过 `GpuTest` 基类自动 `GTEST_SKIP()`，CPU 测试照常执行。

## GEMM

`src/gemm/`：C[M x N] = A[M x K] * B[K x N]，行主序，FP32。以 cuBLAS `cublasSgemm` 的结果为参考做正确性校验和性能对比。

输入先四舍五入到 FP16 可表示的值再以 float 存储，手写 kernel 与 cuBLAS 之间的误差只来自乘加顺序；相对误差 = 最大绝对误差 / 参考结果最大值。cuBLAS 关闭 TF32，按列主序算行主序的 `C[N x M]^T = B^T x A^T`。`cublas*` 是参考本身，不参与校验。

按优化顺序逐版推进，每版一个 kernel、一份 ncu 报告（`ncuFile/<kernel>.ncu-repz`）和一份分析（`docs/<kernel>.md`），下一版只针对上一版 ncu 实测的瓶颈：

| kernel | 做法 | 1024³ TFLOPS | 分析 |
|---|---|---|---|
| `g0_naive` | 一线程一输出，直接读全局内存，block 32 x 8 | 0.72 | `docs/g0_naive.md` |
| `g1_smem` | 128 x 128 x 8 tile 经 float4 搬进 shared memory，256 线程每线程 8 x 8 寄存器块，单缓冲 | 6.32 | `docs/g1_smem.md` |
| `g2_dbuf` | `cp.async` 双缓冲 + B 列交错映射，全局加载延迟被计算遮住，无 bank conflict | 8.00 | `docs/g2_dbuf.md` |
| `g3_streamk` | stream-K 调度消除尾波，BK 16 + 三级 cp.async 流水盖住 DRAM 延迟 | 9.36 | `docs/g3_streamk.md` |

`g0_naive` 保留作为基线。所有版本在 1024³ 上以 `cublasSgemm`（8.5 TFLOPS）为目标，`g3_streamk` 到 110%，整体变化见下面的「性能变化」。

新增 kernel：`GemmKernels.h` 加一行声明，新建 `GemmG<N><Variant>.cu` 放 kernel（命名 `g<N>_<variant>`）、它的常量和启动函数 `Launch...`，并加进 `src/gemm/CMakeLists.txt`，`GemmCase::Kernels()` 注册一项并给出容差；在 `test/gemm/test_GemmKernels.cpp` 的 `kKernels` 里加一项，会自动跑 `kShapes` 的全部形状。

```
./build/gemm                                   # 固定 1024 x 1024 x 1024，每个 kernel 校验一次 + 计时，不接受参数

./build/gemm_bench                             # 默认 M=N=K=4096，校验 + 计时
./build/gemm_bench -k g0_naive                 # 只跑指定的 kernel（逗号分隔）
./build/gemm_bench -s 1024,4096                # 指定 M=N=K 的多组规模
./build/gemm_bench --mnk 100                   # 只跑 M=N=K=100 这一组
./build/gemm_bench -s 1 --m 33 --n 65 --k 17   # 单独指定 M、N、K（-s 只决定重复几组）
./build/gemm_bench --csv                       # CSV 输出
./build/gemm_bench --nocheck                   # 跳过正确性校验
./build/gemm_bench --iters 50 --warmup 10      # 计时次数、预热次数
./build/gemm_bench --rounds 3                  # 多轮交错计时，取最好的一轮（屏蔽桌面负载的突发干扰）
./build/gemm_bench --profile                   # 每个 kernel 只启动一次（给 ncu 用）

ctest --test-dir build --output-on-failure     # 单元测试
./build/test/CudaKernelOptExerciseTests         # 直接跑 gtest，可加 --gtest_filter 等
```

退出码：校验失败的 kernel 数，全部通过为 0；参数错误、CUDA/cuBLAS 失败时打印异常并返回 1。

表格列：`med_ms` 中位数、`min_ms` 最小值、`TFLOPS = 2*M*N*K / med`、`spread = med / min`（大于 1 说明计时受干扰）、`relerr` 相对误差、`ok` 是否通过校验。CSV 每行 `gemm,<kernel>,<MxNxK>,med_ms,min_ms,tflops,ok,spread,relerr`。

用 ncu 看某个 kernel（`--profile` 下只有 1 次启动；不加时是 1 次校验 + warmup + iters 次）。ncu 报告放在 `ncuFile/`（`.ncu-repz`，Nsight Compute 直接打开）：

```
ncu --kernel-name regex:g0_naive ./build/gemm_bench -k g0_naive -s 2048 --profile
ncu --set full --kernel-name regex:g1_smem --launch-skip 6 --launch-count 1 -o ncuFile/g1_smem ./build/gemm
```

第二条是 `docs/` 里各版分析用的采集方式：`./build/gemm` 固定 1024，`--launch-skip 6` 跳过 1 次校验 + 5 次 warmup，取第 1 次计时 launch。

## 性能变化

1024³ 取 `./build/gemm_bench --mnk 1024 --rounds 3` 的 med，4096³ 取 `./build/gemm_bench --rounds 3`，RTX 4060（24 SM，FP32 峰值 15.2 TFLOPS）。每版只针对上一版 ncu 实测的瓶颈，细节在 `docs/<kernel>.md`。

| kernel | 消除的瓶颈 | 1024³ ms | 1024³ TFLOPS | 相对上一版 | 相对 cublas | 4096³ TFLOPS |
|---|---|---|---|---|---|---|
| `g0_naive` | 基线：每条 FFMA 配 2 次 LDG，L1TEX / LSU 97% | 3.001 | 0.72 | 1.00 | 0.08 | 0.63 |
| `g1_smem` | L1TEX 饱和：shared memory 分块，加载 / 乘加比 1:4 | 0.341 | 6.30 | 8.80 | 0.74 | 4.18 |
| `g2_dbuf` | 单缓冲的全局加载延迟（long_scoreboard 28%）、B 片段 bank conflict | 0.267 | 8.04 | 1.28 | 0.94 | 6.12 |
| `g3_streamk` | 尾波（2.67 wave，SM active 88%）：stream-K 调度；BK 16 + 三级流水盖住 DRAM 延迟 | 0.229 | 9.36 | 1.17 | 1.10 | 6.22 |
| `cublasSgemm` | 参考 | 0.252 | 8.53 | | 1.00 | 6.33 |

1024³ 从 g0 到 g3 共 13 倍，g3 比 cublas 快 10%。g3 的 FMA 管线 60% 活跃、每 scheduler 0.60 FFMA/cycle（寄存器操作数带宽上限 0.65），寄存器分块的 FFMA 路径已经到顶；4096³ 各版本都在 6.2 TFLOPS 左右，受 DRAM 带宽限制，与 cublas 持平。
