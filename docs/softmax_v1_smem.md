# 理论分析

v1 一行一个 block，第一遍把整行搬进动态 shared memory（cols <= 8192，32 KB），求 max、求 sum、写结果三遍都读 smem，
全局内存固定 1 读 1 写，不再依赖缓存是否留得住这一行。cols > 8192 退回 v0。

```
./build/softmax_bench -s 4096x4096,12544x128 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v0_naive   llm_hidden_4096x4096        0.5345      0.5325    251.10   1.00  1.66e-03   ok
softmax_v1_smem    llm_hidden_4096x4096        0.5335      0.5324    251.58   1.00  1.66e-03   ok
cudnn              llm_hidden_4096x4096        0.5345      0.5335    251.10   1.00  0.00e+00   ok
cub                llm_hidden_4096x4096        1.5954      1.5933     84.13   1.00  0.00e+00   ok
copy               llm_hidden_4096x4096        0.5407      0.5396    248.24   1.00  0.00e+00   ok
softmax_v0_naive   12544x128                   0.0799      0.0788    160.82   1.01  1.45e-02   ok
softmax_v1_smem    12544x128                   0.0840      0.0829    152.98   1.00  1.45e-02   ok
copy               12544x128                   0.0133      0.0129    964.92   1.00  0.00e+00   ok

结论：没有收益。4096x4096 的行 16 KB 本来就留在 L1/L2，v0 的后两遍读已经命中，v1 只是把同一件事做确定了，
DRAM 流量一样；12544x128（6.4 MB 全在 L2）反而慢 5%，smem 的来回和 `__syncthreads` 是净开销。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v1_smem ./build/softmax_bench -k softmax_v1_smem -s 4096x4096 --profile
```

结论：DRAM 区间 95.5% 带宽峰值，和 v0 一样，1 读 1 写已经是流量下限，smem 没有改变瓶颈。

| 指标 | 值 | 说明 |
|---|---|---|
| Duration | 0.469 ms | 251 GB/s |
| DRAM Throughput | 95.5%（读 67 MB，写 51 MB） | 读 = x 的 1 遍 |
| L1TEX / L2 / SM 吞吐 | 28.0% / 35.7% / 28.0% | L1TEX 里包含 smem 访问 |
| Occupancy | 80.8%，39 寄存器，4.1K block | 每 block 256 线程 + 16 KB smem |
| Warp 停顿 | long_scoreboard 7.6，mio_throttle 13.1，short_scoreboard 6.7，barrier 4.4 | 等的是 smem 和同步，不是 DRAM |
| 发射 | 25.2%，2723 万条 warp 指令 | 比 v0 多 8%（多了一遍写 smem） |

v0 同一形状：2530 万条指令，occupancy 85%，long_scoreboard 主导但 DRAM 已经 95%。

方向：DRAM 区间到此为止。L2 区间（12544x128，`copy` 965 GB/s，v0 161）的限制是每线程一条 LDG 等一次延迟、
指令多，smem 只增加开销；下一步把整行放进寄存器并用 float4 访问（v2），把指令数降下来、occupancy 提上去。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory
