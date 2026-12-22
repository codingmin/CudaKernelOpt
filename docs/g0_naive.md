# 理论分析

cublas 0.2516 ms，作为理论上可以达到的性能，作为目标，去优化。当前还有很大的空间。

kernel                          N      med_ms      min_ms    TFLOPS spread    relerr   ok
g0_naive                     1024      2.9829      2.1092      0.72   1.00  1.40e-06   ok
cublasSgemm                  1024      0.2516      0.2502      8.53   1.00  0.00e+00   ok

RTX 4060：24 个 SM，FP32 峰值 = 24 x 128 x 2 x 2.47 GHz = 15.2 TFLOPS。cublas 8.5 TFLOPS 是峰值的 56%，
g0_naive 0.72 TFLOPS 是峰值的 5%，差 cublas 12 倍。

1024^3 的数据量 A + B + C = 12 MB，按 cublas 的 0.25 ms 算只需要 48 GB/s，远低于 272 GB/s 的显存带宽，
所以这是纯算力问题，不缺带宽。

# 瓶颈分析

报告：`ncuFile/g0_naive.ncu-repz`，来自 `./build/gemm`（固定 1024，跳过 1 次校验 + 5 次 warmup，取第 1 次计时 launch，`--set full`）。

```
ncu --set full --kernel-name regex:g0_naive --launch-skip 6 --launch-count 1 -o ncuFile/g0_naive ./build/gemm
```

结论：瓶颈在 L1TEX/LSU 管线（每周期只能处理 1 个 wavefront 的加载），FMA 大量闲置，DRAM 几乎没用上。

| 指标 | 值 | 说明 |
|---|---|---|
| Duration | 2.34 ms，SM 2.47 GHz | 0.92 TFLOPS，峰值的 6% |
| L1TEX Throughput / LSU 管线 | 97.1% / 97.4% | 瓶颈所在 |
| FMA 管线 | 19.0% | 算力闲置 |
| DRAM Throughput | 4.8%（读 23 MB，写 6.5 MB） | A、B 各 4 MB 全在 L2 里（L2 hit 96.8%），不是带宽问题 |
| Occupancy | 96.6%（48 warp/SM，40 寄存器限制到 6 block） | 并行度够，但救不了 |
| Warp 停顿 | lg_throttle 26.8 / 40.8 周期 = 65.7% | warp 在等 L1 的加载队列，确认 LSU 饱和 |
| 发射 | 0.28 inst/scheduler/cycle | 每 3.5 周期才发 1 条 |

原因：一个线程算一个输出，K = 1024 次循环，每次 2 条 LDG（A 的一个元素 + B 的一个元素）只配 1 条 FFMA。
全局加载共 2^26 = 6711 万条 warp 级指令，每条 1 个 wavefront，24 个 SM 跑 5.78M 周期正好 0.97 wavefront/cycle，
把 L1 打满了；FMA 峰值是 4 条 warp 级 FFMA/cycle，所以每次加载至少要喂 4 条 FFMA 才能到峰值，现在只有 0.5 条。

方向：提高每次加载的复用次数。先把 A、B 的 tile 分块搬进 shared memory，让一个线程算 TM x TN 个输出，
每次 k 只读 TM + TN 个数做 TM x TN 次乘加，把加载指令压到乘加的 1/4 以下，再用寄存器分块和向量化加载把 L1 的压力转给 FMA。

# 参考资料

https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf
