# 理论分析

v3 是 online softmax：一遍扫过 x，边扫边维护 running max m 和 running sum s（`OnlineUpdate`：遇到更大的值就把 s 按
exp(m - v) 缩放），第二遍直接写 exp(x - m) / s。不需要任何存储，全局内存 2 读 1 写 = 12n 字节，比 v0 少一遍读。
cols <= 8192 时寄存器版已经是 1 读 1 写，退回 v2。

```
./build/softmax_bench -s 512x128256,1024x12288 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v0_naive   512x128256                  4.1728      4.1615    125.90   1.00  7.26e-05   ok
softmax_v3_online  512x128256                  3.1529      3.1478    166.62   1.00  7.26e-05   ok
cudnn              512x128256                  5.2758      5.2705     99.57   1.00  0.00e+00   ok
copy               512x128256                  2.1104      2.1074    248.92   1.00  0.00e+00   ok
softmax_v2_reg_float4 1024x12288                   0.4065      0.4024    247.62   1.00  4.31e-04   ok
softmax_v3_online  1024x12288                   0.4116      0.4086    244.54   1.00  4.31e-04   ok
cudnn              1024x12288                   0.4012      0.3983    250.94   1.00  0.00e+00   ok
copy               1024x12288                   0.4062      0.4034    247.83   1.00  0.00e+00   ok

结论：512x128256 126 -> 167 GB/s，正好是流量比 16n / 12n = 1.33，比 cudnn 快 1.7 倍；1024x12288 不变，
那里第二遍读命中 L1/L2，本来就是 1 读 1 写。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v3_online ./build/softmax_bench -k softmax_v3_online -s 1024x12288 --profile
```

结论：1024x12288 DRAM 92.2%，读 51 MB = x 的 1 遍：一个 block 的行 48 KB 放得进 L1，第二遍读不上 DRAM，
这个区间等于 `copy`。512x128256 的行 513 KB 放不进 L1，第二遍读回 DRAM，12n 字节的流量决定了 167 GB/s，
是 `copy` 的 67%。

| 指标 | 值 | 说明 |
|---|---|---|
| Duration | 0.368 ms | 245 GB/s |
| DRAM Throughput | 92.2%（读 51 MB，写 38 MB） | 读 = x 的 1 遍 |
| L1TEX / L2 / SM 吞吐 | 20.0% / 29.3% / 27.5% | 都不是瓶颈 |
| Occupancy | 92.8%，29 寄存器，1024 block | 一行一个 block |
| Warp 停顿 | long_scoreboard 34.2，barrier 0.7 | 等全局加载 |
| 发射 | 27.9%，2370 万条 warp 指令 | 每元素 2 次 LDG + 1 次 STG + 2 次 exp |

方向：128256 列还剩一次 DRAM 重读。要么让第二遍读命中 L2：按 8 MB 分块，partial / write 两个 kernel 在同一块里做完
（v10 / v11）；要么把寄存器版的上限从 4096 列提到 16384 列（v9）。按顺序先处理 64 ~ 128 列的空闲线程问题（v4）。

# 参考资料

https://arxiv.org/abs/1805.02867（Online normalizer calculation for softmax）
