# 理论分析

v13 针对 128 < cols <= 1024：一个 warp 一行，每 lane kF4 = 2 / 4 / 8 组 float4（cols <= 256 / 512 / 1024），
max / sum 用 shuffle。对齐且整除时走 float4（VEC），否则和 v12 一样按 4 个连续标量拼 float4。
cols <= 128 走 v7，> 1024 走 v12。

```
./build/softmax_bench -s 12544x129,12544x256,1024x1001 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v12_reg_scalar 12544x129                   0.0799      0.0788    162.08   1.07  1.45e-02   ok
softmax_v13_warp_multi 12544x129                   0.0369      0.0358    351.17   1.02  1.45e-02   ok
cudnn              12544x129                   0.0155      0.0152    834.11   1.04  0.00e+00   ok
copy               12544x129                   0.0125      0.0123    1037.29   1.05  0.00e+00   ok
softmax_v12_reg_scalar 12544x256                   0.0952      0.0942    269.76   1.02  1.05e-02   ok
softmax_v13_warp_multi 12544x256                   0.0495      0.0401    518.61   1.01  1.05e-02   ok
cudnn              12544x256                   0.0512      0.0481    501.76   1.01  0.00e+00   ok
copy               12544x256                   0.0430      0.0420    597.33   1.02  0.00e+00   ok
softmax_v12_reg_scalar 1024x1001                   0.0276      0.0266    296.59   1.00  4.00e-03   ok
softmax_v13_warp_multi 1024x1001                   0.0369      0.0358    222.44   1.00  3.89e-03   ok
cudnn              1024x1001                   0.0268      0.0266    305.79   1.03  0.00e+00   ok
copy               1024x1001                   0.0102      0.0092    805.84   1.01  0.00e+00   ok

结论：一半成功。12544x129 162 -> 351 GB/s（2.2 倍），12544x256 走 VEC 路径 270 -> 519 GB/s，超过 cudnn；
但 1024x1001 更慢（297 -> 222）：1001 不是 4 的倍数走标量路径，sector 还是 4 倍，而且一行一个 warp 后
1024 行只有 1024 个 warp，每 SM 43 个，并行度比一行一个 block 少 8 倍。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v13_warp_multi ./build/softmax_bench -k softmax_v13_warp_multi -s 12544x129 --profile
```

结论：129 列不是 4 的倍数，走标量路径，v12 的 4 倍 sector 问题原样带过来了：L1 读 sector 840K 是理想值 203K 的 4.1 倍，
L2 吞吐 91.2% 是瓶颈，DRAM 只有 61%。

| 指标 | 值 | 说明 |
|---|---|---|
| Duration | 40 us | 351 GB/s |
| DRAM Throughput | 61.3%（冷态） | 读 6.5 MB，写 7.0 MB |
| L1 命中 / L2 命中 | 70.4% / 75.0% | |
| L1TEX / L2 / SM 吞吐 | 72.0% / 91.2% / 32.8% | L2 吞吐是瓶颈 |
| L1 读 sector | 840.4K（理想 12544 x 129 x 4 B / 32 B = 203K） | 4.1 倍，同 v12 |
| Occupancy | 87.0%，32 寄存器，1568 block | 一行一个 warp，8 行一个 block |
| Warp 停顿 | long_scoreboard 4.8，mio_throttle 8.1，short_scoreboard 7.9，lg_throttle 1.8 | LSU / L2 队列 |
| 发射 | 34.5%，305 万条 | |

12544x256 走 VEC 路径没有这个问题，519 GB/s 说明 warp 一行的结构本身是对的，剩下的差距全在标量布局。

方向：标量路径改成 lane 交错 `row[lane + 32j]`，一条指令 128 B（v14）。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
