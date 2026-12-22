# 理论分析

v15 把 v14 的槽数按 ceil(cols / 32) 精确取（kN = 5 ~ 24 对应 129 ~ 768 列，模板实例），每 lane 只有真正有数据的槽，
没有 -inf 的空转；输出用 `inv = 1 / s` 乘法代替每元素一次除法。范围 128 < cols <= 768（kWarpMidMaxCols），
其他走 v14。

```
./build/softmax_bench -s 12544x129,12544x257,1024x1001 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v14_warp_interleave 12544x129                   0.0187      0.0184    691.53   1.04  1.45e-02   ok
softmax_v15_warp_exact 12544x129                   0.0143      0.0133    903.00   1.00  1.51e-02   ok
cudnn              12544x129                   0.0155      0.0152    834.11   1.04  0.00e+00   ok
copy               12544x129                   0.0125      0.0123    1037.29   1.05  0.00e+00   ok
softmax_v14_warp_interleave 12544x257                   0.0635      0.0524    406.23   1.02  1.05e-02   ok
softmax_v15_warp_exact 12544x257                   0.0600      0.0573    429.84   1.01  1.07e-02   ok
cudnn              12544x257                   0.0604      0.0584    426.88   1.00  0.00e+00   ok
copy               12544x257                   0.0492      0.0471    524.71   1.02  0.00e+00   ok
softmax_v14_warp_interleave 1024x1001                   0.0164      0.0154    500.50   1.00  3.89e-03   ok
softmax_v15_warp_exact 1024x1001                   0.0163      0.0154    503.45   1.01  3.89e-03   ok
cudnn              1024x1001                   0.0268      0.0266    305.79   1.03  0.00e+00   ok
copy               1024x1001                   0.0102      0.0092    805.84   1.01  0.00e+00   ok

结论：12544x129 692 -> 903 GB/s，`copy` 的 87%，cudnn 的 108%；12544x257 和 cudnn 持平（430 GB/s）。
1024x1001 不在 v15 的范围里（走 v14），列出来只是对照。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v15_warp_exact ./build/softmax_bench -k softmax_v15_warp_exact -s 12544x129 --profile
```

结论：指令 342 万 -> 193 万（-44%），寄存器 28 -> 20，sector 不变（257.2K），12544x129 到达 903 GB/s。
停顿全是 long_scoreboard（26 / 150），各单元吞吐都在 50% 以下：这个区间已经是指令少到只剩等 L2 延迟。

| 指标 | v15 | v14 |
|---|---|---|
| Duration | 27 us（冷态；计时循环里 14.3 us） | 27 us（18.7 us） |
| 寄存器 / Occupancy | 20 / 87.9% | 28 / 88.6% |
| DRAM Throughput | 91.0%（冷态） | 89.7% |
| L1 命中 / L2 命中 | 33.0% / 51.9% | 35.4% / 56.0% |
| L1TEX / L2 / SM 吞吐 | 37.1% / 48.3% / 35.1% | 51.3% / 65.2% / 54.7% |
| L1 读 sector | 257.2K | 257.2K |
| 发射 | 32.4%，193 万条 | 57.7%，342 万条 |
| Warp 停顿 | long_scoreboard 26.1，mio 0.06，short 2.2 | long_scoreboard 10.8 |

和 `copy` 的差距（903 对 1037）：每条 load 之间要等 max 归约的 shuffle 链，一个 warp 一行的并行度就是 32 个 lane
x 5 个槽，没有 block 路径那种 8 倍的 warp 在飞。

方向：129 ~ 768 列到此为止。768 列以上 kN > 24，一个 warp 的寄存器和 shuffle 链都吃不消，回到一行一个 block 的
寄存器路径，把 v12 的标量布局也换成 lane 交错（v16）。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#warp-shuffle
