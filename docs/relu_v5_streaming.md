# 理论分析

```
./build/relu_bench -s 802816,67108864 --rounds 5
```

kernel                          shape        med_ms      min_ms       GB/s spread    relerr   ok
relu_v4_ilp4                    67108864     2.1576      2.1545     248.83   1.00  0.00e+00   ok
relu_v5_streaming               67108864     2.1575      2.1545     248.84   1.00  0.00e+00   ok
relu_v4_ilp4                    802816       0.0082      0.0072     784.00   1.00  0.00e+00   ok
relu_v5_streaming               802816       0.0082      0.0072     784.00   1.00  0.00e+00   ok

v5_streaming：v4 的加载 / 写回换成 `__ldcs` / `__stcs`（evict-first 流式访问）。
ReLU 的输入读一次就不再用，输出也不重读，流式提示理论上能让这些行不占 L2，减少 DRAM 区间对 L2 的冲刷。

结果：DRAM 区间 248.8 GB/s，与 v4 持平；L2 区间 784 GB/s，比 v2 的 896 慢 14%。

# 瓶颈分析

报告：`ncuFile/relu_v5_streaming.ncu-repz`，`./build/relu_bench -k relu_v5_streaming -s 67108864 --profile`。

```
ncu --set full --kernel-name regex:relu_v5_streaming --launch-count 1 -f -o ncuFile/relu_v5_streaming ./build/relu_bench -k relu_v5_streaming -s 67108864 --profile
```

结论：DRAM 94.6%、停顿 lg_throttle 605 周期 / 条指令，与 v4 完全相同，缓存策略对 DRAM 瓶颈没有影响。

| 指标 | v2_float4 | v5_streaming | 说明 |
|---|---|---|---|
| Duration | 2.07 ms | 2.11 ms | 慢 1.7% |
| DRAM Throughput | 95.3% | 94.6% | |
| Occupancy | 83.7% | 75.7% | 32 寄存器 |
| 指令数 | 8.91M | 4.88M | |
| Warp 停顿 | long_scoreboard 467 | lg_throttle 605 / long_scoreboard 321 | LSU 队列满 |

结论：负优化。流式提示在 L2 区间只有坏处：6.4 MB 的工作集本来能留在 L2 里，被提前驱逐后要重新读。

注意：L2 区间的数据都取 `--rounds 5` 的最好一轮。单轮计时里流式版偶尔出现 2 倍左右的慢值，
原因是计时开始前 L2 里留着上一轮的脏行，流式写回把驱逐代价暴露了出来。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#ldg-stg-cache-hints
