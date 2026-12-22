# 理论分析

kernel                          N      med_ms      min_ms    TFLOPS spread    relerr   ok
g1_smem                      1024      0.3430      0.3402      6.26   1.00  1.40e-06   ok
g2_dbuf                      1024      0.2683      0.2673      8.00   1.00  1.40e-06   ok
cublasSgemm                  1024      0.2519      0.2509      8.53   1.00  0.00e+00   ok

g2_dbuf：tile 形状不变（128 x 128 x 8，256 线程，每线程 8 x 8），针对 g1 的两个瓶颈改两处。

1. `cp.async` 双缓冲。shared memory 放两个 stage，算第 k 步的同时用 `cp.async.cg` 16 B 把第 k+1 步的 A、B
   从全局内存直接搬进另一个 stage，不经过寄存器；每步一个 commit group，`wait_group 1` 只等当前 stage。
   全局加载延迟被 512 条 FFMA 遮住，消掉 g1 的 long_scoreboard。
2. B 的列映射改成 `64 * q + tx * 4`。每线程的 8 列拆成两段 4 列，8 个相邻线程的 16 B 块在 shared 里连续，
   `LDS.128` 不再 8-way bank conflict；写回时相邻线程也连续，每条 float4 落在完整 sector 上。

结果 0.268 ms，8.00 TFLOPS，比 g1 快 1.28 倍，到 cublas 的 94%。

# 瓶颈分析

报告：`ncuFile/g2_dbuf.ncu-repz`，`./build/gemm`，`--kernel-name` 只匹配 g2，跳过校验 + warmup 6 次，取第 1 次计时 launch。

```
ncu --set full --kernel-name regex:g2_dbuf --launch-skip 6 --launch-count 1 -o ncuFile/g2_dbuf ./build/gemm
```

结论：内核循环已经和 cublas 一个水平，剩下的差距全是尾波。
g2 每个 SM 活跃 623K 周期，cublas（`ampere_sgemm_128x64_nn`）619K；FFMA 发射率 0.53 / scheduler / cycle，
cublas 0.56。但 g2 只有 64 个 block，24 个 SM 跑 2.67 波，SM active 只有 elapsed 的 88%；cublas 用 split-K = 7
起 896 个 block，没有尾波，SM active 98%。

| 指标 | g2 | 说明 |
|---|---|---|
| Compute (SM) Throughput | 56.7%（FP32 峰值的 50%） | cublas 56.6% |
| L1TEX / L2 / DRAM | 45.3% / 20.0% / 19.8% | 都不是瓶颈 |
| FMA 管线 | 活跃周期的 56.6% | |
| 发射 | 0.64 inst/scheduler/cycle，可发射 warp 1.05 | cublas 0.64，一致 |
| 每条发射指令的 warp 延迟 | 3.12 周期（g1 5.14） | long_scoreboard 1.46 → 0.08 |
| 最大停顿 | not_selected 0.64、short_scoreboard 0.37、barrier 0.27、mio_throttle 0.23 | 都是"有活干"类停顿，没有等全局内存 |
| Shared load | 6.29M wavefront，0 conflict（g1 10.49M / 4.19M） | |
| 全局写 | 131K sector，每请求 16 个 = 全满 | g1 262K，半 sector |
| Occupancy | 16.7%，159 寄存器，1 block/SM | 见下 |

两个验证实验，都说明内核循环已经到顶：

- `__launch_bounds__(256, 2)` 把寄存器压到 128、2 block/SM、4 warp/scheduler：时间不变（0.267 ms）。
  发射率卡在 0.64 不是 warp 不够，是每个 warp 的 FFMA 依赖链延迟，加 warp 没用。
- FFMA 微基准（`/tmp/gemm_exp`）：操作数全相同时 0.9 - 0.95 FFMA/cycle/scheduler；三个不同的寄存器操作数时
  0.65，和 GEMM 里的 0.53 - 0.59 接近。寄存器操作数读带宽是寄存器分块 FFMA GEMM 的硬件上限，约 9.9 TFLOPS，
  内核循环最多再提 10%，而尾波一项就损失 12%。

下一步：

1. 尾波：stream-K 调度。24 个常驻 block 均分 64 tile x 128 k-step = 8192 个工作单元，每个 block 341 个，
   跨 block 的 tile 前半段写 workspace，由前一个 block 在末尾合并后写 C，SM active 目标接近 100%。
2. 内核循环已到 FFMA 的硬件上限，再往上只能换数据通路（tensor core）。

# 参考资料

https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf
https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async
