# 理论分析

v4 一个 warp 一行（cols <= 128，一个 256 线程 block 处理 8 行），每 lane 4 个元素 `row[lane + 32j]`（j < 4，
每条都是合并访问的 LDG.32），max / sum 用 shuffle 做 warp 归约，没有 smem、没有 `__syncthreads`。
cols > 128 退回 v3。

```
./build/softmax_bench -s 12544x128,25088x64,50176x64 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v0_naive   12544x128                   0.0799      0.0788    160.82   1.01  1.45e-02   ok
softmax_v3_online  12544x128                   0.0828      0.0819    155.10   1.00  1.45e-02   ok
softmax_v4_warp    12544x128                   0.0143      0.0133    896.00   1.00  1.45e-02   ok
cudnn              12544x128                   0.0133      0.0131    964.92   1.00  0.00e+00   ok
copy               12544x128                   0.0133      0.0129    964.92   1.00  0.00e+00   ok
softmax_v0_naive   25088x64                   0.1352      0.1345     95.03   1.04  1.80e-02   ok
softmax_v3_online  25088x64                   0.1540      0.1536     83.44   1.04  1.81e-02   ok
softmax_v4_warp    25088x64                   0.0205      0.0195    627.20   1.05  1.90e-02   ok
cudnn              25088x64                   0.0156      0.0152    824.25   1.05  0.00e+00   ok
copy               25088x64                   0.0124      0.0123    1031.90   1.07  0.00e+00   ok
softmax_v0_naive   50176x64                   0.2959      0.2939     86.81   1.00  1.90e-02   ok
softmax_v4_warp    50176x64                   0.0564      0.0519    455.63   1.11  1.94e-02   ok
cudnn              50176x64                   0.0554      0.0461    463.79   1.20  0.00e+00   ok
cub                50176x64                   0.6287      0.6085     40.86   1.01  0.00e+00   ok
copy               50176x64                   0.0461      0.0440    557.51   1.00  0.00e+00   ok

结论：12544x128（6.4 MB，L2 驻留）155 -> 896 GB/s，5.7 倍，等于 cudnn 的 93%；25088x64 83 -> 627 GB/s，7.6 倍。
50176x64 是 25.6 MB，超过 L2，所有版本都在 450 ~ 560 GB/s 的 DRAM 区间，v4 和 cudnn 一样。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v4_warp ./build/softmax_bench -k softmax_v4_warp -s 12544x128 --profile
```

结论：L2 区间不是带宽问题，是指令和 block 开销。同一形状走 block 路径（v3 -> v2 的 K = 1，只有 32 个线程有数据）
要 13.9K block、1391 万条指令、发射 66%、SM 吞吐 65%、barrier 停顿 5.3；warp 路径 1568 block、218 万条指令，
barrier 停顿 0。

| 指标 | v4 warp 路径（12544x128） | 同形状 block 路径 |
|---|---|---|
| Duration | 27 us（计时循环里 13 us，ncu 每次回放前清缓存，读到的是冷态） | 91 us |
| Grid / 寄存器 | 1568 x 256，21 | 12.5K x 256，26 |
| Occupancy | 89.3% | 79.1% |
| DRAM Throughput | 90.5%（读 6.4 MB，写 0.9 MB） | 27.6% |
| L1TEX / L2 / SM 吞吐 | 35.3% / 38.6% / 35.3% | 65.1% / - / 65.5% |
| 发射 | 36.7%，218 万条 warp 指令 | 66.4%，1391 万条 |
| Warp 停顿 | long_scoreboard 21.7，short_scoreboard 2.3，barrier 0 | barrier 5.3，short_scoreboard 3.4 |

L1 读 sector 200.7K（12544 行 x 512 B / 32 B），请求 50.2K = 12544 warp x 4 条 LDG.32：每 lane 4 个 4 字节，地址合并，
但 4 条标量 load 指令比一条 float4 多 3 次发射。

方向：64 列时 4 个槽只用到 2 个，一半 lane 空转（25088x64 只有 `copy` 的 61%）-> 子 warp 分组，4 / 8 / 16 个 lane 一行（v7）；
128 列对齐时改一条 float4 load（v7）；顺便试 `__expf` 省指令（v5）。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#warp-shuffle
