# 理论分析

v12 让寄存器版不再要求 cols 是 4 的倍数：对齐且整除时还是 float4，否则每线程按标量把 4 个连续的 float 拼成 float4
放进寄存器（`make_float4(row[b], row[b + 1], row[b + 2], row[b + 3])`，b = 4 x (tid + 256j)），三遍逻辑不变。
cols <= 128 走 v7，> 16384 走 v11。

```
./build/softmax_bench -s 1024x1001,8192x8193 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v11_tile_fused 1024x1001                   0.0205      0.0204    400.40   1.00  3.99e-03   ok
softmax_v12_reg_scalar 1024x1001                   0.0276      0.0266    296.59   1.00  4.00e-03   ok
cudnn              1024x1001                   0.0268      0.0266    305.79   1.03  0.00e+00   ok
cub                1024x1001                   0.0451      0.0440    182.00   1.00  0.00e+00   ok
copy               1024x1001                   0.0102      0.0092    805.84   1.01  0.00e+00   ok
softmax_v11_tile_fused 8192x8193                   3.1918      3.1898    168.22   1.00  8.51e-04   ok
softmax_v12_reg_scalar 8192x8193                   2.1572      2.1535    248.90   1.00  8.51e-04   ok
cudnn              8192x8193                   2.1473      2.1453    250.05   1.00  0.00e+00   ok
copy               8192x8193                   2.1576      2.1546    248.86   1.00  0.00e+00   ok

结论：一半成功。8192x8193 从分段路径回到寄存器路径，168 -> 249 GB/s，等于 cudnn 和 `copy`；
但 1024x1001（8 MB 在 L2 里）反而从 400 掉到 297 GB/s，分段路径的 v11 更快。
cols <= 128 交还 v7，12544x128 从 v9 ~ v11 的 167 GB/s 回到 1045 GB/s（0.0123 ms）。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v12_reg_scalar ./build/softmax_bench -k softmax_v12_reg_scalar -s 1024x1001 --profile
```

结论：标量路径的 4 条 LDG.32 每条都是 32 个 lane 读 4 字节、步长 16 字节，一条指令的地址跨 512 B，
覆盖 16 个 32 B 的 sector 却只用 128 B，L1 读 sector 是理想值的 4.1 倍，L2 吞吐被顶到 79.6%。

| 指标 | 值 | 说明 |
|---|---|---|
| Duration | 31 us | 297 GB/s |
| DRAM Throughput | 88.7%（冷态；计时循环里数据在 L2） | 读 4.1 MB，写 3.1 MB |
| L1 命中 / L2 命中 | 69.6% / 75.5% | 命中但 sector 数多 |
| L1TEX / L2 / SM 吞吐 | 63.7% / 79.6% / 23.1% | L2 吞吐是瓶颈 |
| L1 读 sector | 529.4K（理想 1024 x 1001 x 4 B / 32 B = 128K） | 4.1 倍 |
| Occupancy | 83.7%，26 寄存器，1024 block | 一行一个 block |
| Warp 停顿 | long_scoreboard 11.4，lg_throttle 7.4，mio_throttle 7.4，short 8.2，barrier 9.0 | LSU 和 L2 队列满 |
| 发射 | 22.2%，143 万条 | 每元素 1 条 LDG.32 + 1 条 STG.32 |

标量布局在 DRAM 区间（8192x8193）无所谓，带宽本来就满；在 L2 区间 sector 数就是流量，4 倍的 sector 让 L2 先饱和。

方向：标量 load 的布局要重排成 lane 交错（`row[lane + 32j]`），一条指令正好 128 B 一个 sector 组（v16）；
另外 129 ~ 1024 列、几百万行的形状一行一个 block 的 K = 1 还是只有 32 / 64 个线程有活干（v13）。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
