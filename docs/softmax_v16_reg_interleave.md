# 理论分析

v16 是 768 < cols <= 16384 的寄存器路径：一行一个 block，K = ceil(cols / 1024)。对齐且整除时还是 float4
（`LaunchReg`），否则 `softmax_v16_reg_interleave<K>`：线程 t 读 `row[t + 256j]`，j < 4K，每条 LDG.32 的
32 个 lane 读连续 128 B，一个 block 的 8 个 warp 正好 1 KB，把 v12 的 4 倍 sector 消掉。cols <= 768 走 v15，> 16384 走 v11。

```
./build/softmax_bench -s 1024x1001,1024x8193,8192x8193,16x1000,12544x768,12544x769 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v12_reg_scalar 1024x1001                   0.0276      0.0266    296.59   1.00  4.00e-03   ok
softmax_v15_warp_exact 1024x1001                   0.0163      0.0154    503.45   1.01  3.89e-03   ok
softmax_v16_reg_interleave 1024x1001                   0.0123      0.0113    667.33   1.00  3.99e-03   ok
cudnn              1024x1001                   0.0268      0.0266    305.79   1.03  0.00e+00   ok
copy               1024x1001                   0.0102      0.0092    805.84   1.01  0.00e+00   ok
softmax_v12_reg_scalar 1024x8193                   0.2836      0.2806    236.62   1.00  5.71e-04   ok
softmax_v15_warp_exact 1024x8193                   0.2833      0.2796    236.94   1.00  5.71e-04   ok
softmax_v16_reg_interleave 1024x8193                   0.2673      0.2652    251.13   1.00  5.71e-04   ok
cudnn              1024x8193                   0.2765      0.2737    242.76   1.00  0.00e+00   ok
copy               1024x8193                   0.2714      0.2684    247.34   1.00  0.00e+00   ok
softmax_v12_reg_scalar 8192x8193                   2.1572      2.1535    248.90   1.00  8.51e-04   ok
softmax_v16_reg_interleave 8192x8193                   2.1382      2.1361    251.12   1.00  5.71e-04   ok
cudnn              8192x8193                   2.1473      2.1453    250.05   1.00  0.00e+00   ok
copy               8192x8193                   2.1576      2.1546    248.86   1.00  0.00e+00   ok
softmax_v15_warp_exact 16x1000                    0.0041      0.0039     31.25   1.00  3.89e-03   ok
softmax_v16_reg_interleave 16x1000                     0.0031      0.0020     41.67   1.00  3.86e-03   ok
cudnn              16x1000                    0.0041      0.0038     31.25   1.00  0.00e+00   ok
copy               16x1000                    0.0031      0.0020     41.67   1.00  0.00e+00   ok
softmax_v15_warp_exact 12544x768                  0.3082      0.3060    250.05   1.00  5.73e-03   ok
softmax_v16_reg_interleave 12544x768                  0.3092      0.3072    249.22   1.00  5.73e-03   ok
cudnn              12544x768                  0.3092      0.3072    249.22   1.00  0.00e+00   ok
copy               12544x768                  0.3113      0.3092    247.58   1.00  0.00e+00   ok
softmax_v15_warp_exact 12544x769                  0.3082      0.3072    250.37   1.00  5.72e-03   ok
softmax_v16_reg_interleave 12544x769                  0.3072      0.3052    251.21   1.00  5.83e-03   ok
cudnn              12544x769                  0.3185      0.3174    242.32   1.00  0.00e+00   ok
copy               12544x769                  0.3113      0.3092    247.90   1.00  0.00e+00   ok

结论：1024x1001 297 -> 667 GB/s（v12 的 2.2 倍，cudnn 的 2.2 倍，`copy` 的 83%）；1024x8193 237 -> 251 GB/s，
等于 `copy`；8192x8193 持平在 251。

分界 768：DRAM 区间 v15 和 v16 差别在 0.5% 内（12544x768 / 769 都是 250 GB/s）；L2 区间行数少的形状 v16 快
（16x1000 3.1 对 4.1 us，1024x1024 10.2 对 11.3 us），129 ~ 768 列、上万行的形状两者持平（12544x129 都是 14.3 us）。
768 沿用 AIOK 的扫描结果（决策记录 D22），这个区间 v15 的槽数精确、没有空 warp，交给它。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v16_reg_interleave ./build/softmax_bench -k softmax_v16_reg_interleave -s 1024x1001 --profile
```

结论：v12 的 4 倍 sector 消掉了（L1 读 sector 529K -> 157K，理想的 1.2 倍），lg / mio throttle 7.4 -> 0.1 / 0.2，
barrier 9.0 -> 1.3，31 -> 18 us。

| 指标 | v16 | v12 |
|---|---|---|
| Duration | 18 us | 31 us |
| 寄存器 / Occupancy | 26 / 90.7% | 26 / 83.7% |
| DRAM Throughput | 86.7%（冷态） | 88.7% |
| L1 命中 / L2 命中 | 26.5% / 53.2% | 69.6% / 75.5% |
| L1TEX / L2 / SM 吞吐 | 39.3% / 50.9% / 39.3% | 63.7% / 79.6% / 23.1% |
| L1 读 sector | 156.8K（理想 128K） | 529.4K |
| 发射 | 38.2%，148 万条 | 22.2%，143 万条 |
| Warp 停顿 | long_scoreboard 19.2，lg 0.08，mio 0.23，short 2.3，barrier 1.3 | long_scoreboard 11.4，lg 7.4，mio 7.4，barrier 9.0 |

剩下和 `copy` 的差距（667 对 806）：两次 block 归约的 `__syncthreads` 和每元素 2 次 exp 的发射，
指令数已经是 v12 的水平，没有再压的空间。

方向：各列数区间都有了对应路径，按 cols 分派成 opt1。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
