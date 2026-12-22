# 理论分析

v8 把 v6 的 combine 合进 write，去掉一次 launch：`softmax_v8_write` 里每个线程先把这一行全部 63 组 (m_k, s_k)
串行合并成 (m, s)，再写自己那 8 个元素。partial 和 v6 相同。

```
./build/softmax_bench -s 512x128256,8x128256 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v6_split   512x128256                  3.1427      3.1416    167.16   1.00  9.08e-05   ok
softmax_v8_split2  512x128256                  3.9474      3.8728    133.09   1.04  9.08e-05   ok
cudnn              512x128256                  5.2758      5.2705     99.57   1.00  0.00e+00   ok
copy               512x128256                  2.1104      2.1074    248.92   1.00  0.00e+00   ok
softmax_v6_split   8x128256                    0.0300      0.0296    273.47   1.00  5.45e-05   ok
softmax_v8_split2  8x128256                    0.0572      0.0563    143.38   1.00  5.45e-05   ok
cudnn              8x128256                    0.0940      0.0932     87.34   1.00  0.00e+00   ok
cub                8x128256                    0.0399      0.0389    205.54   1.00  0.00e+00   ok
copy               8x128256                    0.0092      0.0088    890.67   1.00  0.00e+00   ok

结论：反例。512x128256 慢 26%，8x128256 慢 90%：每个线程都重复做 63 组的合并，write kernel 从 DRAM 瓶颈变成
SM 瓶颈。

# 瓶颈分析

```
ncu --set full --cache-control none --kernel-name regex:softmax --launch-count 3 -f -o ncuFile/softmax_v8_split2 ./build/softmax_bench -k softmax_v8_split2 -s 512x128256 --profile
```

结论：write kernel 3.03 ms，SM 吞吐 89.8%、发射 89.4%，指令 6.39 亿是 v6 write（7043 万）的 9 倍，
DRAM 只有 66.9%。合并只应该每行做一次（v6 的 combine）或每 warp 做一次（v11），让每线程做一遍是重复劳动。

| kernel | Duration | Grid / 寄存器 / Occupancy | DRAM | 读 / 写 MB | L1TEX / L2 / SM | 指令 | 发射 | 停顿 |
|---|---|---|---|---|---|---|---|---|
| softmax_v6_partial | 1.093 ms | 32.3K x 256 / 34 / - | - | - | - | - | - | 同 v6 |
| softmax_v8_write | 3.027 ms | 32.3K x 256 / 29 / 97.1% | 66.9% | 275.6 / 258.9 | 41.4 / 14.5 / 89.8 | 6.39 亿 | 89.4% | long_scoreboard 4.6 |

L1 命中 66%、L2 命中 49%：63 组 partial 被一个 block 的 256 个线程反复读，都命中缓存，所以 DRAM 不忙，
但 256 x 63 次合并的 exp / fmax 全在 SM 上。v6 write 的停顿是 long_scoreboard 78.5（等 DRAM），v8 变成几乎没有停顿、
纯算术。

方向：合并不该按线程做。保留 v6 的三 launch 结构；真正的差距仍是 write 的那次 DRAM 重读，留给 L2 分块（v10）。
v8 不进最终分派。

# 参考资料

https://arxiv.org/abs/1805.02867（Online normalizer calculation for softmax，分块合并公式）
