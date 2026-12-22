# 理论分析

cols > 8192 时一行放不进寄存器或 smem，v6 把一行按 2048 列切块（kSplitChunk），三个 kernel：
`softmax_v6_partial` 一块一个 block，online 算出每块的 (m_k, s_k)；`softmax_v6_combine` 每行把 63 组 (m_k, s_k)
合并成 (m, s)；`softmax_v6_write` 再扫一遍写 exp(x - m) / s。流量还是 2 读 1 写，和 v3 一样，
但 128256 列的行现在有 32.3K 个 block 并行，不再是一个 block 串行。

```
./build/softmax_bench -s 512x128256,1x128256 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v3_online  512x128256                  3.1529      3.1478    166.62   1.00  7.26e-05   ok
softmax_v6_split   512x128256                  3.1427      3.1416    167.16   1.00  9.08e-05   ok
cudnn              512x128256                  5.2758      5.2705     99.57   1.00  0.00e+00   ok
cub                512x128256                  6.2216      6.2185     84.44   1.00  0.00e+00   ok
copy               512x128256                  2.1104      2.1074    248.92   1.00  0.00e+00   ok
softmax_v0_naive   1x128256                    0.0980      0.0973     10.47   1.00  3.63e-05   ok
softmax_v3_online  1x128256                    0.0983      0.0983     10.44   1.00  5.45e-05   ok
softmax_v6_split   1x128256                    0.0123      0.0121     83.50   1.00  1.82e-05   ok
cudnn              1x128256                    0.0935      0.0931     10.97   1.00  0.00e+00   ok
cub                1x128256                    0.0225      0.0215     45.55   1.00  0.00e+00   ok
copy               1x128256                    0.0031      0.0030    334.00   1.00  0.00e+00   ok

结论：512x128256 不变，流量一样都是 12n 字节。1x128256 从 98 us 降到 12 us：v0 / v3 / cudnn 都是 1 个 block 串行
128256 个元素，v6 是 63 个 block 并行，cudnn 的 7.6 倍。

# 瓶颈分析

```
ncu --set full --cache-control none --kernel-name regex:softmax --launch-count 3 -f -o ncuFile/softmax_v6_split ./build/softmax_bench -k softmax_v6_split -s 512x128256 --profile
```

结论：write kernel 2.17 ms 是 partial 的 2 倍，因为它把 x 从 DRAM 重读了一遍（读 271 MB + 写 254 MB），
这一次重读就是剩下的全部差距：总流量 1.03 GB 对 `copy` 的 0.52 GB。

| kernel | Duration | Grid / 寄存器 / Occupancy | DRAM | 读 / 写 MB | L1TEX / L2 / SM | 指令 | 发射 | 停顿 |
|---|---|---|---|---|---|---|---|---|
| softmax_v6_partial | 1.080 ms | 32.3K x 256 / 34 / 97.5% | 97.1% | 268.7 / 7.8 | 17.7 / 34.0 / 48.8 | 1.24 亿 | 47.8% | long_scoreboard 16.8 |
| softmax_v6_combine | 25 us | 2 x 256 / 28 / - | - | - | - | 3.8 万 | - | - |
| softmax_v6_write | 2.166 ms | 32.3K x 256 / 24 / 92.0% | 91.9% | 271.0 / 254.4 | 15.3 / 25.4 / 13.7 | 7043 万 | 13.7% | long_scoreboard 78.5 |

计时循环里的 DRAM 流量（nsys 采样 partial / write 两个 kernel 的 dram 读写字节）：partial 读占 91.7%，
write 读 48.8% + 写 40.6%。两遍读都是真的 DRAM 读：行 513 KB，partial 读完这一块时最早的部分已经被
后面 32.3K 个 block 的数据挤出 L2，write 回来只能再下 DRAM。

partial 指令多（1.24 亿，每元素一次 `OnlineUpdate` 的分支）但 DRAM 97%，不是瓶颈。

方向：三个 launch 里 combine 只有 25 us，合掉它省不了什么（v8 验证）；真正的目标是消掉 write 的那一次 DRAM 读：
按 L2 大小分块，一块 8 MB 行的 partial 和 write 连着做，write 读的就是 L2（v10）。
另外 8192 ~ 16384 列的行其实放得进寄存器，不必走这条路，先把寄存器版的上限从 4096 列提到 16384 列（v9）。

# 参考资料

https://arxiv.org/abs/1805.02867（Online normalizer calculation for softmax，分块合并公式）
