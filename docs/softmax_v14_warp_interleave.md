# 理论分析

v14 把 v13 的标量路径改成 lane 交错：`row[lane + 32j]`，j < 4 x kF4，每条 LDG.32 的 32 个 lane 正好 128 B 连续。
VEC 路径不变。

```
./build/softmax_bench -s 12544x129,12544x257,1024x1001 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v13_warp_multi 12544x129                   0.0369      0.0358    351.17   1.02  1.45e-02   ok
softmax_v14_warp_interleave 12544x129                   0.0187      0.0184    691.53   1.04  1.45e-02   ok
cudnn              12544x129                   0.0155      0.0152    834.11   1.04  0.00e+00   ok
copy               12544x129                   0.0125      0.0123    1037.29   1.05  0.00e+00   ok
softmax_v13_warp_multi 12544x257                   0.0870      0.0860    296.31   1.01  1.04e-02   ok
softmax_v14_warp_interleave 12544x257                   0.0635      0.0524    406.23   1.02  1.05e-02   ok
cudnn              12544x257                   0.0604      0.0584    426.88   1.00  0.00e+00   ok
copy               12544x257                   0.0492      0.0471    524.71   1.02  0.00e+00   ok
softmax_v13_warp_multi 1024x1001                   0.0369      0.0358    222.44   1.00  3.89e-03   ok
softmax_v14_warp_interleave 1024x1001                   0.0164      0.0154    500.50   1.00  3.89e-03   ok
cudnn              1024x1001                   0.0268      0.0266    305.79   1.03  0.00e+00   ok
copy               1024x1001                   0.0102      0.0092    805.84   1.01  0.00e+00   ok

结论：12544x129 351 -> 692 GB/s（2 倍），1024x1001 222 -> 500 GB/s（cudnn 的 1.6 倍），12544x257 296 -> 406，
和 cudnn 持平。sector 问题解决。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v14_warp_interleave ./build/softmax_bench -k softmax_v14_warp_interleave -s 12544x129 --profile
```

结论：L1 读 sector 840K -> 257K，mio_throttle 8.1 -> 0.2，L2 吞吐 91% -> 65%，不再是 L2 瓶颈；
现在 DRAM 89.7%，时间 40 -> 27 us。

| 指标 | v14 | v13 |
|---|---|---|
| Duration | 27 us | 40 us |
| 寄存器 / Occupancy | 28 / 88.6% | 32 / 87.0% |
| DRAM Throughput | 89.7%（冷态） | 61.3% |
| L1 命中 / L2 命中 | 35.4% / 56.0% | 70.4% / 75.0% |
| L1TEX / L2 / SM 吞吐 | 51.3% / 65.2% / 54.7% | 72.0% / 91.2% / 32.8% |
| L1 读 sector | 257.2K（每行 20.5 个：一行 516 B 不按 32 B 对齐，每条 128 B 的请求跨 5 个 sector；对齐时的下限是 16.1） | 840.4K |
| 发射 | 57.7%，342 万条 | 34.5%，305 万条 |
| Warp 停顿 | long_scoreboard 10.8，lg 0.06，mio 0.2，short 2.0 | mio 8.1，short 7.9 |

指令反而多了 12%：槽数按 float4 组取整（kN = 4 x kF4），129 列时 kF4 = 2、每 lane 8 个槽只有 5 个有数据，
其余 3 个在算 -inf 的 max 和 exp；发射 57.7% 说明指令开销又回来了。

方向：槽数按 ceil(cols / 32) 精确取（v15），129 列每 lane 5 个槽。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
