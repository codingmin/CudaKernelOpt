# 理论分析

```
./build/relu_bench -s 802816,67108864 --rounds 5
```

kernel                          shape        med_ms      min_ms       GB/s spread    relerr   ok
relu_v2_float4                  802816       0.0072      0.0061     896.00   1.00  0.00e+00   ok
relu_v3_gridstride              802816       0.0072      0.0061     896.00   1.00  0.00e+00   ok
relu_v2_float4                  67108864     2.1371      2.1340     251.22   1.00  0.00e+00   ok
relu_v3_gridstride              67108864     2.1565      2.1545     248.95   1.00  0.00e+00   ok

v3_gridstride：grid 固定为 144 个 block（24 SM x 6），每个线程 grid-stride 循环处理多个 float4，
尾部 3 个元素由 block 0 的前 3 个线程标量处理。目的：v2 在 64M 上要发 65537 个 block，
每个 SM 跑 455 波，block 调度和最后一波的不齐有开销；固定 grid 后只有 1 波，没有尾波。

结果：L2 区间和 v2 持平（都是 896 GB/s），DRAM 区间反而慢 1%（251.2 -> 249.0 GB/s）。

# 瓶颈分析

报告：`ncuFile/relu_v3_gridstride.ncu-repz`，`./build/relu_bench -k relu_v3_gridstride -s 67108864 --profile`。

```
ncu --set full --kernel-name regex:relu_v3_gridstride --launch-count 1 -f -o ncuFile/relu_v3_gridstride ./build/relu_bench -k relu_v3_gridstride -s 67108864 --profile
```

结论：仍然 DRAM 带宽瓶颈，但 DRAM 吞吐从 95.3% 掉到 94.6%，原因是活跃 warp 少了（83.7% -> 75.5%）。
每个 warp 一轮循环只有 1 条未完成的 LDG.128（STG 依赖它），循环版同时驻留的 warp 更少、分支开销更多，
在 DRAM 队列上的并行度反而不如 v2 的一线程一 float4。

| 指标 | v2_float4 | v3_gridstride | 说明 |
|---|---|---|---|
| Duration | 2.07 ms | 2.11 ms | 慢 1.7% |
| DRAM Throughput | 95.3% | 94.6% | 带宽没填满 |
| Occupancy | 83.7% | 75.5% | 都是 6 block/SM，循环版实际活跃 warp 更少 |
| Waves / SM | 455 | 1.0 | 尾波被消除了，但不是瓶颈 |
| 指令数 | 8.91M | 4.91M | 每线程处理更多元素，指令少 45% |
| Warp 停顿 | long_scoreboard 467 | lg_throttle 594 / long_scoreboard 320 | LSU 队列满，说明 MLP 已经过量，不是不够 |

结论：负优化。v2 的 block 调度和尾波开销在 DRAM 瓶颈下不可见，循环换来的是更少的驻留 warp。
保留 v2，不在 grid 策略上继续投入。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#thread-and-block-heuristics
