# 理论分析

```
./build/relu_bench -s 802816,67108864 --rounds 5
```

kernel                          shape        med_ms      min_ms       GB/s spread    relerr   ok
relu_v3_gridstride              67108864     2.1565      2.1545     248.95   1.00  0.00e+00   ok
relu_v4_ilp4                    67108864     2.1576      2.1545     248.83   1.00  0.00e+00   ok
relu_v3_gridstride              802816       0.0072      0.0061     896.00   1.00  0.00e+00   ok
relu_v4_ilp4                    802816       0.0082      0.0072     784.00   1.00  0.00e+00   ok

v4_ilp4：在 v3 的固定 grid 上，每轮循环一次发 4 条独立的 float4 加载（a、b、c、d），再做 4 次写回，
用指令级并行把每个 warp 的未完成加载从 1 条提到 4 条，目标是补上 v3 掉的那 1% DRAM 吞吐。

结果：DRAM 区间 248.8 GB/s，与 v3 持平，仍比 v2 慢 1%；L2 区间 784 GB/s，比 v2 / v3 的 896 慢 14%。

# 瓶颈分析

报告：`ncuFile/relu_v4_ilp4.ncu-repz`，`./build/relu_bench -k relu_v4_ilp4 -s 67108864 --profile`。

```
ncu --set full --kernel-name regex:relu_v4_ilp4 --launch-count 1 -f -o ncuFile/relu_v4_ilp4 ./build/relu_bench -k relu_v4_ilp4 -s 67108864 --profile
```

结论：DRAM 94.6%，与 v3 一样没填满，但停顿已经变成 lg_throttle 548 周期 / 条指令：LSU 队列是满的，
说明限制不在每个 warp 的未完成加载数，加更多 ILP 只是让 warp 更早卡在 LSU 队列上。

| 指标 | v2_float4 | v4_ilp4 | 说明 |
|---|---|---|---|
| Duration | 2.07 ms | 2.11 ms | 慢 1.7% |
| DRAM Throughput | 95.3% | 94.6% | |
| Occupancy | 83.7% | 76.6% | 36 寄存器，仍是 6 block/SM |
| 指令数 | 8.91M | 5.04M | |
| Warp 停顿 | long_scoreboard 467 | lg_throttle 548 / long_scoreboard 359 | LSU 队列满 |

结论：负优化。固定 grid 少掉的驻留 warp 补不回来；L2 区间 4 条 128 位加载把 L1 的吞吐压住了（见 v5 同样现象）。
保留 v2。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#instruction-level-parallelism
