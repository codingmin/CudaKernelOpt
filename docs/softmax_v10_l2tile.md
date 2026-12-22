# 理论分析

v10 按 L2 大小分块：每块 kTileBytes = 8 MB 的行（128256 列时 16 行），块内先跑 v6 的 partial（每块 2048 列的 (m_k, s_k)），
再 combine，再 write。write 重读 x 时这块 8 MB 刚被 partial 读过、还在 L2 里，第二次读不再下 DRAM。
partial 的块数从 32.3K 降到 1008（每块 63 个），combine 的 workspace 也跟着小。

```
./build/softmax_bench -s 512x128256,256x65536,1x128256 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v9_reg16   512x128256                  3.1437      3.1416    167.11   1.00  9.08e-05   ok
softmax_v10_l2tile 512x128256                  2.4316      2.4279    216.05   1.00  9.08e-05   ok
cudnn              512x128256                  5.2758      5.2705     99.57   1.00  0.00e+00   ok
cub                512x128256                  6.2216      6.2185     84.44   1.00  0.00e+00   ok
copy               512x128256                  2.1104      2.1074    248.92   1.00  0.00e+00   ok
softmax_v9_reg16   256x65536                  0.8090      0.8069    165.91   1.00  1.09e-04   ok
softmax_v10_l2tile 256x65536                  0.5723      0.5693    234.52   1.00  1.09e-04   ok
cudnn              256x65536                  1.3435      1.3386     99.90   1.00  0.00e+00   ok
cub                256x65536                  1.5954      1.5923     84.13   1.00  0.00e+00   ok
copy               256x65536                  0.5407      0.5396    248.24   1.00  0.00e+00   ok
softmax_v9_reg16   1x128256                    0.0123      0.0123     83.50   1.00  1.82e-05   ok
softmax_v10_l2tile 1x128256                  0.0123      0.0123     83.50   1.00  1.82e-05   ok
cudnn              1x128256                  0.0935      0.0931     10.97   1.00  0.00e+00   ok
cub                1x128256                  0.0225      0.0215     45.55   1.00  0.00e+00   ok
copy               1x128256                  0.0031      0.0030    334.00   1.00  0.00e+00   ok

结论：512x128256 167 -> 216 GB/s，`copy` 的 87%（之前 67%）；256x65536 166 -> 235 GB/s，`copy` 的 94%。
1x128256 不变，一块就是 3 个 launch，启动开销主导。12544x128 继承 v9 的回退（167 GB/s，v7 是 1045）。

# 瓶颈分析

```
ncu --set full --cache-control none --kernel-name regex:softmax --launch-count 3 -f -o ncuFile/softmax_v10_l2tile ./build/softmax_bench -k softmax_v10_l2tile -s 512x128256 --profile
```

结论：第二遍 DRAM 读没了，剩下的是 launch 开销。512 行分 32 块、每块 3 个 launch，96 次 launch 按每次 2 ~ 3 us 算
就是 0.2 ~ 0.3 ms，正好是 2.43 ms 和 `copy` 2.11 ms 的差。

| kernel（第一块） | Duration | Grid / 寄存器 / Occupancy | DRAM | 读 / 写 MB | L1TEX / L2 / SM | 指令 |
|---|---|---|---|---|---|---|
| softmax_v6_partial | 44 us | 1008 x 256 / 34 / 86.9% | 92.5% | 8.28 / 2.35 | 13.7 / 25.9 / 37.9 | 386 万 |
| softmax_v6_combine | 21 us | 1 x 256 / - / - | - | - | - | - |
| softmax_v6_write | 54 us | 1008 x 256 / - / - | - | 8.77 / 4.26 | 19.5 / 24.8 / 17.5 | 220 万 |

ncu 的 write 读 8.77 MB 是回放的假象（kernel replay 之间 ncu 会把显存恢复一遍，L2 里的块被冲掉）。
计时循环里 nsys 采样 write kernel 的 DRAM 流量：读 6.2%、写 85.5%，x 确实是从 L2 读的。
总 DRAM 流量 0.53 GB，`copy` 0.52 GB；v6 是 0.78 GB。

块大小：3 MB 一块 launch 次数太多（512x128256 3.03 ms），12 MB 一块 write 阶段写出的行把还要读的输入挤出 L2，
8 MB 最好（AIOK 的扫描结果，本仓库沿用）。

方向：每块 3 个 launch 减到 2 个，combine 由 write kernel 的 warp 0 顺手做掉（v11）。

# 参考资料

https://arxiv.org/abs/1805.02867（Online normalizer calculation for softmax，分块合并公式）
https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#l2-cache
