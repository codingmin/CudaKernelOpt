# 理论分析

kernel                          N      med_ms      min_ms    TFLOPS spread    relerr   ok
g0_naive                     1024      2.9829      2.0972      0.72   1.00  1.40e-06   ok
g1_smem                      1024      0.3400      0.3379      6.32   1.00  1.40e-06   ok
cublasSgemm                  1024      0.2509      0.2499      8.56   1.00  0.00e+00   ok

g1_smem：block tile 128 x 128，K 方向每次 8，256 线程（16 x 16），每线程算 8 x 8 个输出。
A、B 的 tile 先用 float4 从全局内存搬进 shared memory，再从 shared 取片段做乘加。

每个 k 每线程：8 次 LDS（A 的 8 行）+ 2 次 LDS.128（B 的 8 列）配 64 条 FFMA，加载/乘加比从 g0 的 2:1 降到
1:4；每个 block 每搬 1 KB 全局数据做 16K 次乘加，g0 是搬 8 KB 做 1K 次。
结果 0.340 ms，6.32 TFLOPS，比 g0 快 8.8 倍，到 cublas 的 74%。

# 瓶颈分析

报告：`ncuFile/g1_smem.ncu-repz`，`./build/gemm`，跳过 g0 的 36 次和 g1 的校验 + warmup 6 次，取 g1 第 1 次计时 launch。

```
ncu --set full --kernel-name regex:g1_smem --launch-skip 6 --launch-count 1 -o ncuFile/g1_smem ./build/gemm
```

结论：所有管线占用都低于 40%，是延迟瓶颈而不是吞吐瓶颈。根因是单缓冲 + 低占用：每个 k-step 先搬再算，
全局加载的延迟每步都暴露，而每个 scheduler 只有 2 个 warp 可用来遮。

| 指标 | 值 | 说明 |
|---|---|---|
| Compute (SM) Throughput | 37.5%（FP32 峰值的 33%） | |
| L1TEX / LSU 管线 / DRAM | 55.5% / 21.1% / 12.9% | g0 的 L1TEX 97% 瓶颈已经消除 |
| Occupancy | 16.7%，8 warp/SM，2 warp/scheduler | 163 寄存器/线程，寄存器限制到 1 block/SM |
| 发射 | 0.40 inst/scheduler/cycle，可发射 warp 0.65 | 没 warp 可发 |
| 最大停顿 | long_scoreboard 1.46 / 5.14 周期 = 28% | 采样 25.4% 落在 `STS.128` 等 `LDG` 回来 |
| Shared load bank conflict | 4.19M / 10.49M wavefront = 40% | B 片段 `LDS.128` 8-way：16 个线程读 16B 块、块间距 32B |
| 尾波 | 2.67 wave，SM active 88% | 64 block / 24 SM，最后一波只有 16 个 block |
| 全局写 | 每个 sector 只用 16 / 32 B | 每线程 8 列 = 32 B，两条 float4 各写半个 sector |

下一步：
1. 双缓冲 + `cp.async`，搬下一个 tile 和算当前 tile 重叠，消掉 long_scoreboard。
2. B 的列映射改成 `64 * q + tx * 4`，8 个线程的 16B 块连续，消 bank conflict，写回也变成完整 sector。
3. 尾波损失 12%，等前两项做完再看 tile 形状。

# 参考资料

https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf
https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async
