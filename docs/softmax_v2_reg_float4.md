# 理论分析

v2 一行一个 block，每线程 K = ceil(cols / 1024) 个 float4 放进寄存器（kRegMaxCols = 4096），三遍都在寄存器里做，
全局内存 1 读 1 写，一条 `LDG.E.128` 顶 v0 的 4 条。要求 cols 是 4 的倍数且 x、y 都 16 字节对齐，否则退回 v1。

```
./build/softmax_bench -s 4096x4096,1024x2048,1024x1024 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v1_smem    llm_hidden_4096x4096        0.5335      0.5324    251.58   1.00  1.66e-03   ok
softmax_v2_reg_float4 llm_hidden_4096x4096        0.5337      0.5325    251.50   1.00  1.66e-03   ok
cudnn              llm_hidden_4096x4096        0.5345      0.5335    251.10   1.00  0.00e+00   ok
copy               llm_hidden_4096x4096        0.5407      0.5396    248.24   1.00  0.00e+00   ok
softmax_v1_smem    1024x2048                   0.0236      0.0229    712.35   1.00  2.13e-03   ok
softmax_v2_reg_float4 1024x2048                   0.0154      0.0153    1092.27   1.00  2.12e-03   ok
cudnn              1024x2048                   0.0317      0.0307    528.52   1.00  0.00e+00   ok
cub                1024x2048                   0.0717      0.0696    234.06   1.03  0.00e+00   ok
copy               1024x2048                   0.0154      0.0150    1092.27   1.06  0.00e+00   ok
softmax_v1_smem    1024x1024                   0.0159      0.0154    526.39   1.01  3.96e-03   ok
softmax_v2_reg_float4 1024x1024                   0.0102      0.0100    819.20   1.00  4.04e-03   ok
cudnn              1024x1024                   0.0242      0.0236    346.75   1.01  0.00e+00   ok
cub                1024x1024                   0.0420      0.0418    199.80   1.00  0.00e+00   ok
copy               1024x1024                   0.0092      0.0090    910.22   1.00  0.00e+00   ok

结论：DRAM 区间不变（4096x4096 已经是 `copy`）。L2 区间指令数降下来之后 1024x2048 712 -> 1092 GB/s（= `copy`，
cudnn 的 2 倍），1024x1024 526 -> 819 GB/s（`copy` 的 90%，cudnn 的 2.4 倍）。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v2_reg_float4 ./build/softmax_bench -k softmax_v2_reg_float4 -s 4096x4096 --profile
```

结论：DRAM 区间 95.5% 带宽峰值，没有变化；寄存器版的意义在 L2 区间，指令数 2723 万 -> 1511 万（v1 的 -45%，
v0 的 -40%），occupancy 95.9%。

| 指标 | 值 | 说明 |
|---|---|---|
| Duration | 0.468 ms | 251 GB/s |
| DRAM Throughput | 95.5%（读 67 MB，写 51 MB） | 1 读 1 写 |
| L1TEX / L2 / SM 吞吐 | 17.6% / 37.1% / 13.7% | 都不是瓶颈 |
| Occupancy | 95.9%，40 寄存器，4.1K block | 6 block/SM，48 warp |
| Warp 停顿 | long_scoreboard 30.9，mio_throttle 14.3，short_scoreboard 11.9，barrier 12.7 | 两次 block 归约的同步 |
| 发射 | 13.9%，1511 万条 warp 指令 | 每 128 个元素 1 次 LDG.128 + 1 次 STG.128，每元素 2 次 exp |

限制：cols = 128 时 K = 1，一个 block 256 线程只有 32 个线程拿着 float4，其余 224 个空转，12544x128 还是
82.7 us（155 GB/s，`copy` 965）；block 归约的 `__syncthreads` 在 8 KB 的行上也是纯开销。

方向：64 ~ 128 列改一个 warp 一行，每 lane 4 个元素、shuffle 归约（v4）；128256 列一行 513 KB 寄存器放不下，
先做 online 把 3 读降到 2 读（v3）。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#instruction-optimization
