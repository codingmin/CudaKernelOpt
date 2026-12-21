# CudaKernelOptExercise
Learn how to improve kernel perf with ncu

## 构建

依赖 CUDA Toolkit（含 nvcc）和 CMake >= 3.24。

```
cmake -S . -B build
cmake --build build -j
```

可执行文件输出到 `build/bin/`（直接放 `build/` 会和子目录的构建目录 `build/gemm/` 同名冲突）。默认按本机显卡的架构编译（`CMAKE_CUDA_ARCHITECTURES=native`）；没有显卡的机器上用 `-DCMAKE_CUDA_ARCHITECTURES=89` 之类的值指定架构。Release 构建带 `-lineinfo`，ncu 能把 SASS 对应回源码行。

## GEMM

`gemm/`：C[M x N] = A[M x K] * B[K x N]，行主序，FP32。以 cuBLAS `cublasSgemm` 的结果为参考做正确性校验和性能对比。

输入先四舍五入到 FP16 可表示的值再以 float 存储，手写 kernel 与 cuBLAS 之间的误差只来自乘加顺序；相对误差 = 最大绝对误差 / 参考结果最大值。cuBLAS 关闭 TF32，按列主序算行主序的 `C[N x M]^T = B^T x A^T`。`cublas*` 是参考本身，不参与校验。

- `gemm/kernels.cu`：所有手写 kernel 和启动函数，device 代码只放在这里，nvcc 编译成静态库 `gemm_kernels`。当前只有最朴素的版本 `g0_naive`：一个线程算一个输出元素，直接从全局内存读 A 的一行和 B 的一列。
- `gemm/kernels.cuh`：启动函数声明，纯 host 头。
- `gemm/gemm_common.cuh`：cuBLAS 参考、校验、计时，`gemm` 和 `test_gemm` 共用，纯 host。
- `gemm/main.cpp` -> `build/bin/gemm`：固定跑 1024 x 1024 x 1024 一组，校验 + 计时，不接受参数。g++ 编译。
- `gemm/testMain.cpp` -> `build/bin/test_gemm`：无参数时是固定形状矩阵（按 `g0_naive` 的 block 32 x 8 取边界，加非方阵、1024、4096）的正确性测试，只校验不计时；带参数时是可配置的 benchmark。g++ 编译。

新增 kernel：`kernels.cuh` 加一行声明，`kernels.cu` 加 kernel 和启动函数，`GemmCase::kernels()` 注册一项。

```
./build/bin/gemm                                # 固定 1024，每个 kernel 校验一次，计时
./build/bin/test_gemm                           # 固定矩阵（block 边界、非方阵、1024、4096），只校验不计时，失败返回非零
ctest --test-dir build --output-on-failure      # 同上，通过 ctest 跑

./build/bin/test_gemm -k g0_naive               # 带参数：只跑指定的 kernel（逗号分隔）
./build/bin/test_gemm -s 1024,4096              # 指定 M=N=K 的规模（不加时默认 4096）
./build/bin/test_gemm --mnk 100                 # 只跑 M=N=K=100 这一组
./build/bin/test_gemm -s 1 --m 33 --n 65 --k 17 # 单独指定 M、N、K（-s 只决定重复几组）
./build/bin/test_gemm --csv                     # CSV 输出
./build/bin/test_gemm --nocheck                 # 跳过正确性校验
./build/bin/test_gemm --iters 50 --warmup 10    # 计时次数、预热次数
./build/bin/test_gemm --rounds 3                # 多轮交错计时，取最好的一轮（屏蔽桌面负载的突发干扰）
./build/bin/test_gemm --profile                 # 每个 kernel 只启动一次（给 ncu 用）
```

退出码：校验失败的 kernel 数，全部通过为 0。

用 ncu 看某个 kernel（`--profile` 下只有 1 次启动；不加时是 1 次校验 + warmup + iters 次）。ncu 报告放在 `ncuFile/`（`.ncu-repz`，Nsight Compute 直接打开）：

```
ncu --kernel-name regex:g0_naive ./build/bin/test_gemm -k g0_naive -s 2048 --profile
```
