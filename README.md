# CudaKernelOpt
Some Common Operators From Naive to SOTA

## 目录

```
CudaKernelOptExercise
├── CMakeLists.txt              # 根构建：C++20/CUDA 20、Release 默认、告警选项、按需加 test/
├── cmake/References.cmake      # 可选对标库：cuDNN / CUTLASS / CUB 探测，找不到就只编手写 kernel
├── .clang-format               # Google 基础 + 2 空格 + 100 列，配合 docs/CPP_STYLE_GUIDE.md
├── .github/workflows/ci.yml    # GitHub Actions：ubuntu-24.04 + CUDA 12.8，构建 + ctest
├── scripts/run_all.sh          # 配置 + 构建 + ctest + 跑一次 gemm / relu / softmax
├── docs/
│   ├── CPP_STYLE_GUIDE.md      # 编码规范（与 CVModelDeploy 一致，含本项目偏离项）
│   ├── g0_naive.md ~ g3_streamk.md        # GEMM 各版的 ncu 分析
│   ├── relu_v0_naive.md ~ relu_opt1.md    # ReLU 各版的 ncu 分析
│   ├── softmax_v0_naive.md ~ softmax_opt1.md # Softmax 各版的 ncu 分析
│   └── <op>_v<N>_<variant>.md             # 其他算子同一格式
├── ncuFile/                    # ncu 报告（<kernel>.ncu-repz，Nsight Compute 直接打开）
├── src/
│   ├── common/                 # 多算子共用的 harness
│   │   ├── CMakeLists.txt
│   │   ├── CudaCheck.h         # CUDAKERNELOPTEXERCISE_CUDA_CHECK 宏，失败抛 std::runtime_error
│   │   ├── Bench.h             # 命令行解析、计时、随机数据填充，纯 header
│   │   ├── OpBench.h           # OpKernelDef 注册、校验、计时、CSV 输出，算子只需提供 Case，纯 header
│   │   ├── DeviceBuffer.h      # RAII 设备缓冲（Alloc / Upload / Download / FillNan）
│   │   └── CudnnHandle.h/.cpp  # cuDNN 句柄与描述符 RAII，cudnn_handle 静态库
│   ├── gemm/                   # C[M x N] = A * B，对标 cuBLAS
│   │   ├── CMakeLists.txt      # gemm_kernels / gemm_common 静态库，gemm / gemm_bench 可执行
│   │   ├── GemmKernels.h       # 启动函数声明，纯 host 头
│   │   ├── GemmCpAsync.cuh     # cp.async 的 inline __device__ 封装，g2 / g3 共用
│   │   ├── GemmG0Naive.cu      # 每个 kernel 一个文件：常量、kernel、Launch 函数，device 代码只放这里
│   │   ├── GemmG1Smem.cu
│   │   ├── GemmG2Dbuf.cu
│   │   ├── GemmG3Streamk.cu
│   │   ├── GemmCommon.h/.cpp   # cuBLAS 参考、校验、计时，gemm 和 gemm_bench 共用，纯 host
│   │   ├── GemmMain.cpp        # -> build/gemm，固定跑 1024 一组
│   │   └── GemmBenchMain.cpp   # -> build/gemm_bench，可配置的 benchmark
│   ├── relu/                   # y = max(x, 0)，对标 cuDNN / Thrust / CUB
│   │   ├── CMakeLists.txt      # relu_kernels / relu_common 静态库，relu / relu_bench 可执行
│   │   ├── ReluKernels.h       # 启动函数声明，纯 host 头
│   │   ├── ReluDetail.cuh      # kernel 间共用的 inline __device__ 函数
│   │   ├── ReluV0Naive.cu      # 每个 kernel 一个文件，命名 relu_v<N>_<variant>
│   │   ├── ...                 # ReluV1Fmaxf ~ ReluV5Streaming、ReluOpt1
│   │   ├── ReluScalar.cu       # 多版本共用的回退 kernel（未对齐指针）
│   │   ├── ReluRef.cu          # 对标库 kernel：cuDNN / Thrust / CUB / copy / memcpy，HAS_<LIB> 宏保护
│   │   ├── ReluCommon.h/.cpp   # 形状、校验、注册表，纯 host
│   │   ├── ReluMain.cpp        # -> build/relu，固定 8 组形状
│   │   └── ReluBenchMain.cpp   # -> build/relu_bench，可配置的 benchmark
│   ├── softmax/                # y = softmax(x)，按行归一化，对标 cuDNN / CUB
│   │   ├── CMakeLists.txt      # softmax_kernels / softmax_common 静态库，softmax / softmax_bench 可执行
│   │   ├── SoftmaxKernels.h    # 启动函数声明，纯 host 头
│   │   ├── SoftmaxDetail.cuh   # kernel 间共用的 inline __device__ 函数和 Launch 模板声明
│   │   ├── SoftmaxV0Naive.cu   # 每个 kernel 一个文件，命名 softmax_v<N>_<variant>
│   │   ├── ...                 # SoftmaxV1Smem ~ SoftmaxV16RegInterleave、SoftmaxOpt1
│   │   ├── SoftmaxRef.cu       # 对标库 kernel：cuDNN / CUB / copy，HAS_<LIB> 宏保护
│   │   ├── SoftmaxCommon.h/.cpp # 形状、校验、注册表，纯 host
│   │   ├── SoftmaxMain.cpp     # -> build/softmax，固定 9 组形状
│   │   └── SoftmaxBenchMain.cpp # -> build/softmax_bench，可配置的 benchmark
└── test/                       # GoogleTest，目录与 src/ 一一对应
    ├── CMakeLists.txt          # CudaKernelOptExerciseTests 可执行，注册给 ctest
    ├── main.cpp                # gtest main
    ├── GpuTest.h               # GPU 测试基类，无显卡时 GTEST_SKIP
    ├── common/                 # test_Bench / test_DeviceBuffer / test_OpBench
    ├── gemm/                   # test_GemmCommon / test_GemmKernels
    ├── relu/                   # test_ReluCommon / test_ReluKernels：每个 kernel x 形状 x 输入模式 x 对齐模式的参数化测试
    └── softmax/                # test_SoftmaxCommon / test_SoftmaxKernels：每个 kernel x 形状 x 输入模式 x 运行模式（原地 / 未对齐）的参数化测试
```
## 构建

依赖 CUDA Toolkit（含 nvcc 和 cuBLAS）、CMake >= 3.28、GoogleTest（Ubuntu：`sudo apt install libgtest-dev`）。

```
cmake -S . -B build
cmake --build build -j
```

可执行文件输出到 `build/` 根目录，测试可执行在 `build/test/`。默认按本机显卡的架构编译（`CMAKE_CUDA_ARCHITECTURES=native`）；没有显卡的机器上用 `-DCMAKE_CUDA_ARCHITECTURES=89` 之类的值指定架构。Release 构建带 `-lineinfo`，ncu 能把 SASS 对应回源码行。`-DCUDAKERNELOPTEXERCISE_BUILD_TESTS=OFF` 可跳过测试（此时不需要 GoogleTest）。

对标库是可选的（`cmake/References.cmake`）：cuDNN、CUTLASS 在 `third_party/<lib>`（symlink，已 gitignore）或 `-DCUDAKERNELOPTEXERCISE_<LIB>_ROOT=<dir>` 下找，CUB 来自 CUDA Toolkit 自带的 CCCL，用 `check_source_compiles` 探测。找到的库以 `CUDAKERNELOPTEXERCISE_HAS_<LIB>` 宏打开对应的参考 kernel，找不到就不编，benchmark 表里少几行参考，手写 kernel 和 `memcpy` 不受影响。

```
ln -s /path/to/cudnn third_party/cudnn        # 含 include/cudnn.h、lib/libcudnn.so
ln -s /path/to/cutlass third_party/cutlass    # header-only
```

一键脚本（首次会自动配置，之后增量构建、跑 ctest 和各算子的固定形状回归）：

```
./scripts/run_all.sh
```

CI（`.github/workflows/ci.yml`）在 ubuntu-24.04 上装 CUDA 12.8 apt 包和 `libgtest-dev`，以 `-DCMAKE_CUDA_ARCHITECTURES=89` 构建，跑 `ctest`。apt 装的 `cuda-nvcc-12-8` 不在 PATH 里，也没有 `/usr/local/cuda` 软链，所以 Configure 显式传 `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`（`CUDAToolkit_ROOT` 只对 `find_package(CUDAToolkit)` 生效，不参与编译器探测）。runner 没有显卡，GPU 测试通过 `GpuTest` 基类自动 `GTEST_SKIP()`，CPU 测试照常执行。

## 多算子共用的 harness

`src/common/`：gemm 之外算子的通用部分，`<Op>Common.h/.cpp` 只需提供一个 Case 类（`Kernels()` 返回 `OpKernelDef` 列表、`ClearOutput()`、`Verify(name, tol)`、`RelErr()`、`Metric()`），`RunOpCase` 负责选择 kernel、校验、计时和表格 / CSV 输出。

- `OpKernelDef{name, fn, tol, is_ref, check}`：`is_ref` 的 kernel 不校验（库参考本身），`check = false` 的只计时（roofline）。
- `--rounds N` 多轮交错计时取最好的一轮，屏蔽桌面负载的突发干扰；`spread = 最差一轮的 med / 最好一轮的 med`。
- 命令行：`-k` 选 kernel，`-s` 规模，`--iters/--warmup`，`--csv`，`--nocheck`，`--profile`（每个 kernel 只启动一次，给 ncu 用）。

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

## RELU

`src/relu/`：y = max(x, 0)，FP32，n 个元素没有数据复用，读写 8n 字节，是纯带宽算子。以 cuDNN `cudnnActivationForward`、Thrust `transform`、CUB `DeviceTransform` 为库参考，`memcpy` D2D 和手写 `copy` 为 roofline。手写 kernel 与参考逐元素精确相等（容差 0）。`cudnn` / `thrust` / `cub` / `copy` / `memcpy` 都是参考，不参与校验。

固定 8 组形状覆盖三个区间：`llm_1x4096`、`llm_8x4096` 小于 32 KB 是启动延迟主导；`cnn_1x64x56x56`（1.6 MB）、`cnn_1x256x56x56`（6.4 MB）读写全在 24 MB L2 里；`cnn_16x256x56x56`（102 MB）、`llm_4096x4096`（64 MB）、`gen_16M`、`gen_64M` 走 DRAM。

| kernel | 做法 | L2 区间 GB/s | DRAM 区间 GB/s | 分析 |
|---|---|---|---|---|
| `relu_v0_naive` | 一线程一元素，`x > 0 ? x : 0` | 697 | 251 | `docs/relu_v0_naive.md` |
| `relu_v1_fmaxf` | 条件判断换成 `fmaxf(x, 0.f)`，去掉谓词分支，指令 -12.5% | 784 | 251 | `docs/relu_v1_fmaxf.md` |
| `relu_v2_float4` | 一线程一个 float4，128 位加载 / 写回，尾部标量处理，指令 -73% | 896 | 251 | `docs/relu_v2_float4.md` |
| `relu_v3_gridstride` | 固定 144 block + grid-stride 循环消尾波，负优化 | 896 | 249 | `docs/relu_v3_gridstride.md` |
| `relu_v4_ilp4` | 循环内 4 条独立 float4 加载提高 MLP，负优化 | 784 | 249 | `docs/relu_v4_ilp4.md` |
| `relu_v5_streaming` | `__ldcs` / `__stcs` 流式提示，负优化 | 784 | 249 | `docs/relu_v5_streaming.md` |
| `relu_opt1` | 直接走 v2，指针未对齐退回标量 kernel | 896 | 251 | `docs/relu_opt1.md` |

L2 区间取 `cnn_1x256x56x56`（`./build/relu_bench -s 802816 --rounds 5`），DRAM 区间取 `gen_64M`。RTX 4060 显存理论 272 GB/s，`memcpy` 实测 251 GB/s（92%）；v0 在 DRAM 区间已经等于 `memcpy`，优化只发生在 L2 区间：697 -> 896 GB/s，与 `cub` / `memcpy` 持平，比 cudnn 快 14%。

新增 kernel：`ReluKernels.h` 加一行声明，新建 `ReluV<N><Variant>.cu` 放 kernel（命名 `relu_v<N>_<variant>`）和启动函数 `LaunchRelu...`，加进 `src/relu/CMakeLists.txt`，`ReluCase::Kernels()` 注册一项并给出容差；在 `test/relu/test_ReluKernels.cpp` 的 `kKernels` 里加一项，会自动跑 `kShapes` 的全部形状。

```
./build/relu                                    # 固定 8 组形状，每个 kernel 校验一次 + 计时，参数同 relu_bench
./build/relu --rounds 3 --csv
./build/relu_bench                              # 默认 n = 2^26，校验 + 计时
./build/relu_bench -k relu_v2_float4            # 只跑指定的 kernel（逗号分隔）
./build/relu_bench -s 802816,67108864           # 多组 n
./build/relu_bench --rounds 5                   # 多轮取最好
./build/relu_bench --profile                    # 每个 kernel 只启动一次（给 ncu 用）
```

表格列：`med_ms`、`min_ms`、`GB/s = 8n / med`、`spread`、`relerr`（手写 kernel 恒为 0）、`ok`。CSV 每行 `relu,<kernel>,<n>,med_ms,min_ms,gb_s,ok,spread,relerr`。

```
ncu --set full --kernel-name regex:relu_v2_float4 --launch-count 1 -f -o ncuFile/relu_v2_float4 ./build/relu_bench -k relu_v2_float4 -s 67108864 --profile
```

`docs/relu_*.md` 里的 ncu 数据都按这条命令采集（`-k`、`-s`、报告名换成对应版本），DRAM 区间用 `-s 67108864`。

## SOFTMAX

`src/softmax/`：y = exp(x - max) / sum(exp(x - max))，沿每行（cols 维）归一化，FP32。v0 三遍循环 3 读 1 写 16n 字节，上限是 `copy` 的一半；优化先把流量降到 1 读 1 写 8n 字节（online 归约、L2 分块、整行进寄存器），再压 L2 区间的指令数和 sector 数。以 cuDNN `cudnnSoftmaxForward`、CUB `DeviceSegmentedReduce` 为库参考，手写 `copy` 为 roofline。手写 kernel 与 cuDNN 的结果比较，容差 atol 1e-7 / rtol 1e-5（v5 的 `__expf` 放宽 10 倍）。`cudnn` / `cub` / `copy` 都是参考，不参与校验。

固定 9 组形状覆盖三个区间：`llm_vocab_512x128256`（526 MB，一行 513 KB 放不进 L2）、`cnn_nchw_16x64x56x56`（3.2M x 64，1.6 GB）、`cnn_nchw_16x128x28x28`（12544 x 128，13 MB）、`llm_hidden_4096x4096`（134 MB，一行 16 KB 留在 L1 / L2）、`attn_1x8x2048x2048`（268 MB）走 DRAM；`llm_vocab_8x128256`、`gen_1024x1024`（各 8 MB）全在 24 MB L2 里；`llm_vocab_1x128256`、`cnn_cls_16x1000` 只有 1 ~ 16 行，是启动延迟主导。

按优化顺序逐版推进，每版一个 kernel、一份 ncu 报告（`ncuFile/<kernel>.ncu-repz`）和一份分析（`docs/<kernel>.md`），下一版只针对上一版 ncu 实测的瓶颈。各版只在自己的列数区间有收益，三列取 DRAM 区间的 512x128256 和 L2 区间的 12544x128、1024x1001：

| kernel | 做法 | 512x128256 GB/s | 12544x128 GB/s | 1024x1001 GB/s | 分析 |
|---|---|---|---|---|---|
| `softmax_v0_naive` | 一行一个 block，三遍循环直接读写全局内存，3 读 1 写 | 126 | 172 | 465 | `docs/softmax_v0_naive.md` |
| `softmax_v1_smem` | 整行搬进 shared memory，后两遍读 smem，负优化 | 126 | 165 | 421 | `docs/softmax_v1_smem.md` |
| `softmax_v2_reg_float4` | 整行进寄存器，float4 加载，三遍都在寄存器里做（cols <= 4096） | 126 | 167 | 421 | `docs/softmax_v2_reg_float4.md` |
| `softmax_v3_online` | online softmax，边扫边维护 running max / sum，2 读 1 写 | 167 | 167 | 421 | `docs/softmax_v3_online.md` |
| `softmax_v4_warp` | cols <= 128 一个 warp 一行，每 lane 4 个元素，shuffle 归约 | 167 | 965 | 421 | `docs/softmax_v4_warp.md` |
| `softmax_v5_fastexp` | v4 换 `__expf`，无收益 | 167 | 1032 | 425 | `docs/softmax_v5_fastexp.md` |
| `softmax_v6_split` | cols > 8192 按 2048 列分块，partial / combine / write 三个 kernel | 167 | 965 | 421 | `docs/softmax_v6_split.md` |
| `softmax_v7_warp_float4` | cols <= 128 子 warp 分组（4 / 8 / 16 / 32 个 lane 一行）+ float4 | 167 | 1045 | 421 | `docs/softmax_v7_warp_float4.md` |
| `softmax_v8_split2` | combine 合进 write，每个线程重复合并整行，负优化 | 134 | 1045 | 421 | `docs/softmax_v8_split2.md` |
| `softmax_v9_reg16` | 寄存器版上限 4096 -> 16384 列，每线程 16 个 float4 | 167 | 167 | 421 | `docs/softmax_v9_reg16.md` |
| `softmax_v10_l2tile` | 按 8 MB 的 L2 块分块，块内 partial -> combine -> write，第二遍读命中 L2 | 217 | 167 | 421 | `docs/softmax_v10_l2tile.md` |
| `softmax_v11_tile_fused` | combine 合进 write kernel 的 warp 0，每块 2 个 launch | 244 | 167 | 421 | `docs/softmax_v11_tile_fused.md` |
| `softmax_v12_reg_scalar` | 寄存器版支持非 4 倍数列：每线程 4 个连续标量拼 float4 | 244 | 1045 | 320 | `docs/softmax_v12_reg_scalar.md` |
| `softmax_v13_warp_multi` | 128 < cols <= 1024 一个 warp 一行，每 lane 2 / 4 / 8 组 float4 | 244 | 1045 | 237 | `docs/softmax_v13_warp_multi.md` |
| `softmax_v14_warp_interleave` | 标量路径改 lane 交错 `row[lane + 32j]`，一条 LDG.32 读连续 128 B | 244 | 1045 | 537 | `docs/softmax_v14_warp_interleave.md` |
| `softmax_v15_warp_exact` | 槽数按 ceil(cols / 32) 精确取，没有 -inf 空槽，指令 -44% | 244 | 1045 | 536 | `docs/softmax_v15_warp_exact.md` |
| `softmax_v16_reg_interleave` | 768 < cols <= 16384 一行一个 block，lane 交错标量进寄存器 | 244 | 1045 | 728 | `docs/softmax_v16_reg_interleave.md` |
| `softmax_opt1` | 按 cols 分派：<= 128 v7，<= 768 v15，<= 16384 v16，否则 v11 | 244 | 1045 | 728 | `docs/softmax_opt1.md` |

三列取 `./build/softmax_bench -s 512x128256,12544x128,1024x1001 --rounds 3` 的 med：512x128256（526 MB，一行 513 KB 放不进 L2）走 DRAM，12544x128（13 MB）、1024x1001（8 MB）全在 24 MB L2 里。RTX 4060 显存实测 `copy` 249 GB/s，L2 驻留时 890 ~ 1020 GB/s。v0 在 DRAM 区间是 `copy` 的 51%（3 读 1 写 16n 字节），128 列只有 `copy` 的 17%（一个 block 256 线程只有 32 个有活干）。v1 把行搬进 shared memory，流量不变，负优化。v2 整行进寄存器 + float4，1024x2048 712 -> 1092 GB/s 等于 `copy`；非 4 倍数列走不了。v3 online 归约 2 读 1 写，512x128256 126 -> 167 GB/s。v4 128 列一个 warp 一行，12544x128 167 -> 965。v5 `__expf` 无收益。v6 2048 列分块，1x128256 98 -> 12 us，512x128256 流量不变。v7 子 warp 分组 + float4，12544x128 到 1045 GB/s，等于 `copy`。v8 每线程重复合并，负优化。v9 寄存器上限 16384 列，1024x16384 167 -> 251。v10 按 8 MB L2 分块，512x128256 167 -> 217。v11 combine 合进 write，512x128256 244 GB/s，`copy` 的 98%。v12 寄存器版标量路径，8192x8193 168 -> 249，1024x1001 反而 421 -> 320。v13 129 ~ 1024 列一个 warp 一行，12544x129 162 -> 351。v14 标量路径 lane 交错，12544x129 692，1024x1001 537。v15 槽数精确，12544x129 903，cudnn 的 108%。v16 一行一个 block 的 lane 交错，1024x1001 728 GB/s，cudnn 的 2.2 倍。opt1 按 cols 分派：<= 128 v7，<= 768 v15，<= 16384 v16，否则 v11；三列 244 / 1045 / 728 GB/s，等于 `copy` 的 98% / 100% / 82%，cudnn 的 2.5 / 1.0 / 2.2 倍。负优化 v1 / v5 / v8 说明：DRAM 区间 smem 不改变流量，L2 区间 exp 不是瓶颈，合并不能按线程重复。v9 ~ v11 把 cols <= 16384 全部接管，12544x128 一度回退到 167 GB/s（K = 1 只有 32 个线程有活干），v12 起交还 v7。

新增 kernel：`SoftmaxKernels.h` 加一行声明，新建 `SoftmaxV<N><Variant>.cu` 放 kernel（命名 `softmax_v<N>_<variant>`）、它的常量和启动函数 `Launch...`，并加进 `src/softmax/CMakeLists.txt`，`SoftmaxCase::Kernels()` 注册一项并给出容差；在 `test/softmax/test_SoftmaxKernels.cpp` 的 `kKernels` 里加一项，会自动跑全部形状、输入模式和运行模式。

```
./build/softmax                                   # 固定 9 组形状，每个 kernel 校验一次 + 计时，参数同 softmax_bench
./build/softmax --rounds 3 --csv
./build/softmax_bench                             # 默认 512x128256，校验 + 计时
./build/softmax_bench -k softmax_opt1             # 只跑指定的 kernel（逗号分隔）
./build/softmax_bench -s 512x128256,1024x1001     # 多组 rows x cols
./build/softmax_bench --rounds 3                  # 多轮取最好
./build/softmax_bench --profile                   # 每个 kernel 只启动一次（给 ncu 用）
```

表格列：`med_ms`、`min_ms`、`GB/s = rows x cols x 8 / med`（按 1 读 1 写的流量算）、`spread`、`relerr`（按容差归一化的最大误差，1.00 刚好通过）、`ok`。CSV 每行 `softmax,<kernel>,<shape>,med_ms,min_ms,gb_s,ok,spread,relerr`。

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v16_reg_interleave ./build/softmax_bench -k softmax_v16_reg_interleave -s 1024x1001 --profile
ncu --set full --cache-control none --kernel-name regex:softmax --launch-count 3 -f -o ncuFile/softmax_v11_tile_fused ./build/softmax_bench -k softmax_v11_tile_fused -s 512x128256 --profile
```

`docs/softmax_*.md` 里的 ncu 数据都按第一条命令采集（`-k`、`-s`、报告名换成对应版本）；v6 / v8 / v10 / v11 是多 kernel，用第二条：`--cache-control none` 让 write kernel 读到 partial 刚写过的 L2 块，`--launch-count 3` 抓齐一组 launch。ncu 每次回放前会清缓存，L2 驻留形状报告里的 DRAM 读是冷态数字，计时循环里的流量以 nsys 为准。`cnn_nchw_16x64x56x56` 上 `cub` 在本机 OOM（x / y / ref 2.5 GB + cub 的 exp 缓冲 0.8 GB，桌面占了 4 GB 显存），这一行没有数；`./build/softmax` 全量跑需要 7.4 GB 空闲显存，`scripts/run_all.sh` 只跑 `-k softmax_opt1,cudnn,copy`。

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

### RELU

L2 区间取 `./build/relu_bench -s 802816 --rounds 5`，DRAM 区间取 `./build/relu --rounds 3` 的 `gen_64M`，RTX 4060（显存理论 272 GB/s，`memcpy` 251 GB/s）。每版只针对上一版 ncu 实测的瓶颈，细节在 `docs/relu_<kernel>.md`。

| kernel | 消除的瓶颈 | L2 区间 ms | GB/s | 相对上一版 | 相对 v0 | gen_64M GB/s |
|---|---|---|---|---|---|---|
| `relu_v0_naive` | 基线：每元素 5 条指令 + 谓词分支；DRAM 区间已到 `memcpy` 上限 | 0.0092 | 697 | 1.00 | 1.00 | 251 |
| `relu_v1_fmaxf` | 谓词分支：`fmaxf` 编成一条 FMNMX，指令 -12.5% | 0.0082 | 784 | 1.12 | 1.12 | 251 |
| `relu_v2_float4` | 指令开销：float4 向量化，一线程 4 个元素，指令 -73% | 0.0072 | 896 | 1.14 | 1.28 | 251 |
| `relu_v3_gridstride` | 固定 grid 消尾波：负优化，驻留 warp 变少，DRAM 区间 -1% | 0.0072 | 896 | 1.00 | 1.28 | 249 |
| `relu_v4_ilp4` | MLP：负优化，LSU 队列本来就满（lg_throttle） | 0.0082 | 784 | 0.86 | 1.10 | 249 |
| `relu_v5_streaming` | L2 冲刷：负优化，L2 区间的工作集被提前驱逐 | 0.0082 | 784 | 1.00 | 1.10 | 249 |
| `relu_opt1` | 选 v2 | 0.0072 | 896 | 1.14 | 1.28 | 251 |
| `cub` | 参考 | 0.0072 | 896 | | 1.28 | 251 |
| `memcpy` | roofline | 0.0072 | 896 | | 1.28 | 251 |
| `cudnn` | 参考 | 0.0082 | 784 | | 1.12 | 251 |

L2 区间从 v0 到 opt1 共 1.28 倍，等于 `cub` 和 `memcpy`，比 cudnn 快 14%；DRAM 区间所有版本都是 251 GB/s，v0 已经到顶，剩下的 8% 是 `memcpy` 也拿不到的显存物理开销。v3 ~ v5 三个负优化说明：DRAM 瓶颈下 block 调度、ILP、缓存策略都不可见，向量化是唯一有效的手段。

### SOFTMAX

三列同上，取 `./build/softmax_bench -s 512x128256,12544x128,1024x1001 --rounds 3` 的 med。相对上一版取该版目标形状上的 GB/s 比值，目标形状不在这三列里的写在瓶颈一栏。每版只针对上一版 ncu 实测的瓶颈，细节在 `docs/softmax_<kernel>.md`。

| kernel | 消除的瓶颈 | 512x128256 ms | GB/s | 12544x128 GB/s | 1024x1001 GB/s | 相对上一版 |
|---|---|---|---|---|---|---|
| `softmax_v0_naive` | 基线：3 读 1 写 16n 字节，DRAM 区间 `copy` 的 51%；128 列一个 block 256 线程只有 32 个有活干 | 4.177 | 126 | 172 | 465 | 1.00 |
| `softmax_v1_smem` | 行进 shared memory：负优化，DRAM 区间流量不变，12544x128 慢 4% | 4.177 | 126 | 165 | 421 | 0.96 |
| `softmax_v2_reg_float4` | 指令数：整行进寄存器 + float4，指令 -40%；1024x2048 712 -> 1092 GB/s | 4.177 | 126 | 167 | 421 | 1.53 |
| `softmax_v3_online` | 128256 列的一次 DRAM 重读：online 归约，16n -> 12n 字节 | 3.153 | 167 | 167 | 421 | 1.32 |
| `softmax_v4_warp` | 128 列的空闲线程 + block 归约：一个 warp 一行，指令 1391 万 -> 218 万 | 3.154 | 167 | 965 | 421 | 5.8 |
| `softmax_v5_fastexp` | exp 指令：`__expf` 指令 -12%，无收益（min 持平） | 3.153 | 167 | 1032 | 425 | 1.07 |
| `softmax_v6_split` | 128256 列一个 block 串行：2048 列分块，1x128256 98 -> 12 us；512x128256 流量不变 | 3.141 | 167 | 965 | 421 | 1.00 |
| `softmax_v7_warp_float4` | 128 列的 load 指令数：子 warp 分组 + float4，L1 请求 50.2K -> 12.5K；25088x64 627 -> 1045 | 3.141 | 167 | 1045 | 421 | 1.08 |
| `softmax_v8_split2` | launch 数：combine 合进 write，每线程重复合并 63 组，负优化 | 3.910 | 134 | 1045 | 421 | 0.80 |
| `softmax_v9_reg16` | 8192 ~ 16384 列走分段的 2 读：寄存器上限提到 16 个 float4；1024x16384 167 -> 251 | 3.143 | 167 | 167 | 421 | 1.50 |
| `softmax_v10_l2tile` | write 的 DRAM 重读：8 MB L2 分块，第二遍读命中 L2 | 2.423 | 217 | 167 | 421 | 1.30 |
| `softmax_v11_tile_fused` | 每块 3 次 launch：combine 合进 write 的 warp 0 | 2.151 | 244 | 167 | 421 | 1.13 |
| `softmax_v12_reg_scalar` | 非 4 倍数列走不了寄存器版：标量拼 float4；8192x8193 168 -> 249，1024x1001 反而 421 -> 320 | 2.151 | 244 | 1045 | 320 | 1.48 |
| `softmax_v13_warp_multi` | 129 ~ 1024 列 K = 1 的空闲线程：一个 warp 一行；12544x129 162 -> 351，1024x1001 更慢 | 2.151 | 244 | 1045 | 237 | 2.2 |
| `softmax_v14_warp_interleave` | 标量路径 4 倍 sector：lane 交错，一条 LDG.32 读 128 B；12544x129 351 -> 692 | 2.151 | 244 | 1045 | 537 | 2.0 |
| `softmax_v15_warp_exact` | 空槽算 -inf 的指令：槽数按 ceil(cols / 32) 精确取，指令 -44%；12544x129 692 -> 903 | 2.151 | 244 | 1045 | 536 | 1.3 |
| `softmax_v16_reg_interleave` | 768 列以上的 4 倍 sector：一行一个 block 的 lane 交错标量 | 2.151 | 244 | 1045 | 728 | 1.36 |
| `softmax_opt1` | 按 cols 分派 | 2.151 | 244 | 1045 | 728 | |
| `cudnn` | 参考 | 5.277 | 100 | 1043 | 325 | |
| `cub` | 参考 | 6.222 | 84 | 92 | 195 | |
| `copy` | roofline | 2.112 | 249 | 1019 | 890 | |

512x128256 从 v0 到 opt1 1.94 倍，`copy` 的 98%、cudnn 的 2.5 倍；12544x128 6.1 倍，等于 `copy` 和 cudnn；1024x1001 1.57 倍，cudnn 的 2.2 倍，剩下的 18% 是两次 block 归约的同步和每元素 2 次 exp。三个负优化 v1 / v5 / v8 说明：DRAM 区间 smem 不改变流量，L2 区间 exp 不是瓶颈，合并不能按线程重复。v9 ~ v11 把 cols <= 16384 全部接管，12544x128 一度回退到 167 GB/s（K = 1 只有 32 个线程有活干），v12 起交还 v7。
