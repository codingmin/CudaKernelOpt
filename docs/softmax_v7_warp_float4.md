# 理论分析

v7 把 v4 的"一个 warp 一行"改成子 warp 分组：cols <= 16 / 32 / 64 / 128 分别用 4 / 8 / 16 / 32 个 lane 一行（kLanes），
一个 warp 同时处理 32 / kLanes 行，组内用 shuffle 归约。每 lane 一个 float4：cols 是 4 的倍数且对齐时一条 `LDG.E.128`
读完，否则标量。cols > 128 退回 v6。

```
./build/softmax_bench -s 12544x128,25088x64,50176x64 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v4_warp    12544x128                   0.0143      0.0133    896.00   1.00  1.45e-02   ok
softmax_v7_warp_float4 12544x128                   0.0129      0.0123    996.05   1.01  1.45e-02   ok
cudnn              12544x128                   0.0133      0.0131    964.92   1.00  0.00e+00   ok
copy               12544x128                   0.0133      0.0129    964.92   1.00  0.00e+00   ok
softmax_v4_warp    25088x64                   0.0205      0.0195    627.20   1.05  1.90e-02   ok
softmax_v7_warp_float4 25088x64                   0.0123      0.0113    1045.33   1.00  1.81e-02   ok
cudnn              25088x64                   0.0156      0.0152    824.25   1.05  0.00e+00   ok
copy               25088x64                   0.0124      0.0123    1031.90   1.07  0.00e+00   ok
softmax_v4_warp    50176x64                   0.0564      0.0519    455.63   1.11  1.94e-02   ok
softmax_v7_warp_float4 50176x64                   0.0563      0.0457    456.15   1.15  1.81e-02   ok
cudnn              50176x64                   0.0554      0.0461    463.79   1.20  0.00e+00   ok
copy               50176x64                   0.0461      0.0440    557.51   1.00  0.00e+00   ok

结论：12544x128 896 -> 996 GB/s，cudnn 的 103%；25088x64 627 -> 1045 GB/s，等于 `copy`（1032），cudnn 的 127%。
50176x64 在 DRAM 区间，不变。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v7_warp_float4 ./build/softmax_bench -k softmax_v7_warp_float4 -s 12544x128 --profile
```

结论：load 指令条数是 L2 区间的限制。v4 每 lane 4 条 LDG.32，v7 一条 LDG.128，L1 读请求 50.2K -> 12.5K
（12544 warp x 1），sector 不变（200.7K），指令 218 万 -> 173 万。

| 指标 | v7 | v4 |
|---|---|---|
| Duration | 27 us（冷态；计时循环里 12.9 us） | 27 us（13.3 ~ 14.3 us） |
| 寄存器 / Occupancy | 23 / 88.6% | 21 / 89.3% |
| DRAM Throughput | 90.7% | 90.5% |
| L1TEX / L2 / SM 吞吐 | 29.0% / 35.9% / 27.9% | 35.3% / 38.6% / 35.3% |
| L1 读 sector / 请求 | 200.7K / 12.5K | 200.7K / 50.2K |
| 发射 | 29.3%，173 万条 | 36.7%，218 万条 |
| Warp 停顿 | long_scoreboard 29.1 | long_scoreboard 21.7 |

每个 warp 的发射数降下来之后，等待 L2 延迟的占比反而更高（long_scoreboard 21.7 -> 29.1）：这个区间已经是指令少到
只剩一次 load 的等待，和 `copy` 的结构一样，996 GB/s 到顶。

方向：128 列以下的 L2 区间收尾。128256 列的 DRAM 区间还差 `copy` 的 67%，回到分段路径：先试去掉 combine launch（v8）。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
