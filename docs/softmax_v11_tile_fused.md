# 理论分析

v11 把 v10 每块的 combine 合进 write：`softmax_v11_write` 里 warp 0 的 32 个 lane 各合并 chunks / 32 组 (m_k, s_k)，
butterfly 归约后经 shared float2 广播给整个 block，然后所有线程写 exp(x - m) / s。每块 2 个 launch。
合并只按 warp 做一次，不像 v8 那样每线程重复。

```
./build/softmax_bench -s 512x128256,1x128256,8x128256 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v10_l2tile 512x128256                  2.4316      2.4279    216.05   1.00  9.08e-05   ok
softmax_v11_tile_fused 512x128256                  2.1504      2.1473    244.30   1.00  3.63e-05   ok
cudnn              512x128256                  5.2758      5.2705     99.57   1.00  0.00e+00   ok
cub                512x128256                  6.2216      6.2185     84.44   1.00  0.00e+00   ok
copy               512x128256                  2.1104      2.1074    248.92   1.00  0.00e+00   ok
softmax_v10_l2tile 1x128256                  0.0123      0.0123     83.50   1.00  1.82e-05   ok
softmax_v11_tile_fused 1x128256                  0.0079      0.0072    130.34   1.03  1.82e-05   ok
cudnn              1x128256                  0.0935      0.0931     10.97   1.00  0.00e+00   ok
cub                1x128256                  0.0225      0.0215     45.55   1.00  0.00e+00   ok
copy               1x128256                  0.0031      0.0030    334.00   1.00  0.00e+00   ok
softmax_v10_l2tile 8x128256                  0.0298      0.0296    275.82   1.00  5.45e-05   ok
softmax_v11_tile_fused 8x128256                  0.0231      0.0225    355.28   1.00  2.72e-05   ok
cudnn              8x128256                  0.0940      0.0932     87.34   1.00  0.00e+00   ok
cub                8x128256                  0.0399      0.0389    205.54   1.00  0.00e+00   ok
copy               8x128256                  0.0092      0.0088    890.67   1.00  0.00e+00   ok

结论：512x128256 216 -> 244 GB/s，`copy` 的 98%，cudnn 的 2.5 倍；1x128256 12.3 -> 7.9 us，cudnn 的 12 倍；
8x128256 276 -> 355 GB/s。128256 列这个区间收尾。12544x128 继承 v9 的回退（167 GB/s，v7 是 1045）。

# 瓶颈分析

```
ncu --set full --cache-control none --kernel-name regex:softmax --launch-count 3 -f -o ncuFile/softmax_v11_tile_fused ./build/softmax_bench -k softmax_v11_tile_fused -s 512x128256 --profile
```

结论：流量已经是 1 读 1 写，剩下的 2% 是 launch。nsys 采样 write kernel 的 DRAM：读 7.0%、写 82.6%。

| kernel（第一块） | Duration | Grid / 寄存器 / Occupancy | DRAM | 读 / 写 MB | L1TEX / L2 / SM | 指令 | 发射 | 停顿 |
|---|---|---|---|---|---|---|---|---|
| softmax_v6_partial | 44 us | 1008 x 256 / 34 / 87.0% | 92.8% | 9.1 / 1.6 | 13.6 / 24.7 / 37.6 | 386 万 | 39.5% | long_scoreboard 19.6 |
| softmax_v11_write | 56 us | 1008 x 256 / 30 / 94.6% | 89.6%（回放假象） | 9.2 / 4.06 | 18.7 / 23.5 / 18.6 | 245 万 | 18.8% | long_scoreboard 42.2，barrier 11.8 |

write kernel 的 barrier 11.8 是等 warp 0 合并完的 `__syncthreads`，比 v10 少一次 launch 划算。
1x128256 的 cudnn 0.093 ms 是 1 个 block 串行 128256 个元素，v11 是 63 个 block 并行加一次合并。

方向：128256 列的 DRAM 区间到此为止。剩下两段：8192 列以上不是 4 的倍数的行走不了 float4 寄存器版（1024x1001
这类 400 GB/s 只有 `copy` 的一半），以及 128 ~ 1024 列、几百万行的形状没有合适的路径（12544x129 只有 cudnn 的 1/5）。
先做寄存器版的标量路径（v12）。

# 参考资料

https://arxiv.org/abs/1805.02867（Online normalizer calculation for softmax，分块合并公式）
https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#l2-cache
