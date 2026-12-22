# 理论分析

v9 把寄存器版的上限从 4096 列提到 16384 列：每线程最多 16 个 float4（kReg16MaxCols = 16 x 4 x 256），
`LaunchReg` 按 K = ceil(cols / 1024) 选模板实例，还是 1 读 1 写。要求 cols 是 4 的倍数且对齐，否则退回 v7。

```
./build/softmax_bench -s 1024x16384,1024x12288 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v6_split   1024x16384                  0.8028      0.7997    167.18   1.00  2.89e-04   ok
softmax_v8_split2  1024x16384                  0.8049      0.8018    166.76   1.00  2.89e-04   ok
softmax_v9_reg16   1024x16384                  0.5345      0.5325    251.10   1.00  2.88e-04   ok
cudnn              1024x16384                  0.5487      0.5437    244.59   1.00  0.00e+00   ok
cub                1024x16384                  1.5954      1.5923     84.13   1.00  0.00e+00   ok
copy               1024x16384                  0.5407      0.5380    248.24   1.00  0.00e+00   ok
softmax_v3_online  1024x12288                  0.4116      0.4086    244.54   1.00  4.31e-04   ok
softmax_v6_split   1024x12288                  0.6040      0.6021    166.65   1.00  4.31e-04   ok
softmax_v9_reg16   1024x12288                  0.4004      0.3963    251.42   1.00  4.31e-04   ok
cudnn              1024x12288                  0.4012      0.3983    250.94   1.00  0.00e+00   ok
copy               1024x12288                  0.4062      0.4034    247.83   1.00  0.00e+00   ok

结论：1024x16384 167 -> 251 GB/s，等于 `copy`，cudnn 的 102%；1024x12288 回到 `copy` 和 cudnn 的水平
（v6 在这里是 2 读，慢 50%）。8192 < cols <= 16384 这一段不再需要分段。

副作用：cols <= 16384 都走 `LaunchReg`，12544x128 这种 K = 1 的形状一个 block 只有 32 个线程有数据，
从 v7 的 1045 GB/s 回退到 167 GB/s（`./build/softmax_bench -s 12544x128 --rounds 3`：v7 0.0123 ms，v9 0.0769 ms）。
cols <= 128 应该留在 v7 的子 warp 路径，v12 起分派回去。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v9_reg16 ./build/softmax_bench -k softmax_v9_reg16 -s 1024x16384 --profile
```

结论：102 寄存器把 occupancy 压到 32.4%（2 block/SM，16 warp），但 DRAM 还是 94.3%：每线程 16 条 LDG.128 同时在飞，
16 个 warp 就够了，内存级并行度不缺。

| 指标 | 值 | 说明 |
|---|---|---|
| Duration | 0.479 ms | 251 GB/s |
| DRAM Throughput | 94.3%（读 67 MB，写 52 MB） | 读 = x 的 1 遍 |
| L1TEX / L2 / SM 吞吐 | 17.3% / 33.4% / 12.0% | 都不是瓶颈 |
| Occupancy | 32.4%，102 寄存器，1024 block | 一行一个 block，2 block/SM |
| Warp 停顿 | long_scoreboard 20.6，short_scoreboard 3.3，barrier 2.2 | 等全局加载 |
| 发射 | 12.2%，1348 万条 warp 指令 | 每 128 个元素 1 次 LDG.128 + 1 次 STG.128 |

方向：寄存器路径到此为止，16384 列再往上寄存器装不下。128256 列的 DRAM 区间还差 `copy` 的 67%，
回到分段路径做 L2 分块（v10）。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#instruction-optimization
