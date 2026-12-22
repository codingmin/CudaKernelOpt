# 理论分析

```
./build/relu_bench -s 802816,67108864 --rounds 5
```

kernel                          shape        med_ms      min_ms       GB/s spread    relerr   ok
relu_v1_fmaxf                   802816       0.0082      0.0080     784.00   1.00  0.00e+00   ok
relu_v2_float4                  802816       0.0072      0.0061     896.00   1.00  0.00e+00   ok
cub                             802816       0.0072      0.0072     896.00   1.02  0.00e+00   ok
memcpy                          802816       0.0072      0.0068     896.00   1.00  0.00e+00   ok
relu_v1_fmaxf                   67108864     2.1361      2.1340     251.34   1.00  0.00e+00   ok
relu_v2_float4                  67108864     2.1371      2.1340     251.22   1.00  0.00e+00   ok
cub                             67108864     2.1370      2.1350     251.22   1.00  0.00e+00   ok
memcpy                          67108864     2.1371      2.1350     251.22   1.00  0.00e+00   ok

v2_float4：x、y 都 16 字节对齐时一线程一个 float4，SASS 主路径是 `LDG.E.128` + 4 条 `FMNMX` + `STG.E.128`，一条加载、一条写回搬 64 字节；
尾部不足 4 个的元素由最后一个线程标量处理，指针没对齐退回 `ReluScalar`（v1 的 kernel）。block 数从 3136 降到 785。

结果：L2 区间 784 -> 896 GB/s（+14%，相对 v0 +28%），等于 `cub` 和 `memcpy`；DRAM 区间仍是 251 GB/s。

# 瓶颈分析

两份报告：`ncuFile/relu_v2_float4.ncu-repz`（DRAM 区间，67108864）和 `ncuFile/relu_v2_float4_l2.ncu-repz`（L2 区间，802816，`--cache-control none`，原因见 v1）。

```
ncu --set full --kernel-name regex:relu_v2_float4 --launch-count 1 -f -o ncuFile/relu_v2_float4 ./build/relu_bench -k relu_v2_float4 -s 67108864 --profile
ncu --set full --cache-control none --kernel-name regex:relu_v2_float4 --launch-count 1 -f -o ncuFile/relu_v2_float4_l2 ./build/relu_bench -k relu_v2_float4 -s 802816 --profile
```

结论（DRAM 区间）：DRAM 95.3%，不变。指令数 8.91M，是 v0 的 1/4，SM 吞吐只剩 2.5%；long_scoreboard 从 162 涨到 467 周期 / 条指令，
每条 LDG.128 等的数据是原来的 4 倍，但每 SM 未完成的字节数没变，所以 DRAM 吞吐也没变，2.07 ms。

结论（L2 区间）：DRAM 读 0 字节。指令数 401K -> 107K（-73%），L2 sector 吞吐 53.6% -> 68.3%，L2 吞吐 78.2% 是最高的单元；
时间 9.2 -> 7.2 us，与 `memcpy` / `cub` 相同。没有单元到 90%：7 us 的 kernel 里启动、收尾和尾波占固定比例，`memcpy` 也是这个数，
这就是这个尺寸的实际 L2 上限。

| 指标 | v1_fmaxf | v2_float4 | 说明 |
|---|---|---|---|
| Duration（L2 区间） | 8.2 us | 7.2 us | 784 -> 896 GB/s，= `memcpy` |
| 指令数（L2 区间） | 351K | 107K | -70% |
| Grid | 3136 x 256 | 785 x 256 | 一线程 4 个元素 |
| 寄存器 / Occupancy | 16 / 61.1% | 35 / 72.7% | 理论 75%（6 block/SM） |
| L2 / L1TEX / SM 吞吐 | 66.3% / 51.5% / 33.7% | 78.2% / 62.9% / 10.3% | |
| Warp 停顿 | long_scoreboard 19.8 | long_scoreboard 62 | 每条指令等的数据多了 4 倍 |
| Duration（DRAM 区间） | 2.08 ms | 2.07 ms | DRAM 95.3%，不变 |

两个区间都到了 `memcpy` 的数。后面三版验证 block 调度、ILP、缓存提示在 DRAM 区间是否还有空间（v3 ~ v5，结论是没有）。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
