# CudaKernelOptExercise
Learn how to improve kernel perf with ncu

## 构建

依赖 CUDA Toolkit（含 nvcc）和 CMake >= 3.24。

```
cmake -S . -B build
cmake --build build -j
```

可执行文件输出到 `build/`。默认按本机显卡的架构编译（`CMAKE_CUDA_ARCHITECTURES=native`）；没有显卡的机器上用 `-DCMAKE_CUDA_ARCHITECTURES=89` 之类的值指定架构。

## GEMM

`Gemm/gemm.cu`：C[M x N] = A[M x K] * B[K x N]，行主序，FP32。以 cuBLAS `cublasSgemm` 的结果为参考做正确性校验和性能对比。

当前只有最朴素的版本 `g0_naive`：一个线程算一个输出元素，直接从全局内存读 A 的一行和 B 的一列。

```
./build/gemm                          # 默认 M=N=K 为 512、2048、4096 三个规模；每个 kernel 校验一次，多轮计时取最好的一轮
./build/gemm -k g0_naive              # 只跑指定的 kernel（逗号分隔）
./build/gemm -s 1024,4096             # 指定 M=N=K 的规模
./build/gemm --mnk 100                # 只跑 M=N=K=100 这一组
./build/gemm -s 1 --m 33 --n 65 --k 17  # 单独指定 M、N、K（-s 只决定重复几组，不加时按默认 3 组重复）
./build/gemm --csv                    # CSV 输出
./build/gemm --nocheck                # 跳过正确性校验
./build/gemm --iters 50 --warmup 10   # 计时次数、预热次数
./build/gemm --profile                # 每个 kernel 只启动一次（给 ncu 用）
```

用 ncu 看某个 kernel：

```
ncu --kernel-name regex:g0_naive ./build/gemm -k g0_naive -s 2048 --profile
```
