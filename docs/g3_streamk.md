# 理论分析

kernel                          N      med_ms      min_ms    TFLOPS spread    relerr   ok
g2_dbuf                      1024      0.2673      0.2655      8.04   1.00  1.40e-06   ok
g3_streamk                   1024      0.2284      0.2269      9.40   1.00  1.40e-06   ok
cublasSgemm                  1024      0.2519      0.2506      8.53   1.00  0.00e+00   ok

g3_streamk：tile 仍是 128 x 128、每线程 8 x 8，针对 g2 留下的两个问题改。

1. 尾波：stream-K 调度。只启动 SM 数（24）个常驻 block，把 64 tile x 64 k-step = 4096 个工作单元
   （tile, k-step）按顺序均分，每个 block 连续做 170 或 171 个，SM 不再有空闲的最后一波。
   一个 tile 被前后两个 block 分担时：后一个 block 先算它负责的后半段，写到 workspace，置 flag；
   前一个 block 算完前半段后等 flag、读 workspace 合并、写 C。等的只会是后继 block 开头就写好的数据，
   不会死锁。flag 用每次启动递增的 epoch 计数，workspace 不用每次清零。
   tile 数少于 SM 数的小问题退回 g2 的一 block 一 tile。
2. 全局内存延迟：BK 8 → 16，cp.async 三级流水（3 x 16 KB = 48 KB shared）。双缓冲的预取距离只有
   1 个 k-step（0.78 µs 计算量），24 个 block 同时读 DRAM 时盖不住延迟；三级流水预取 2 步（3 µs），
   barrier 也从每 512 条 FFMA 一次变成每 1024 条一次。K 不是 16 的倍数时，最后一个不满的 k-step
   走带零填充的同步路径，其它 k-step 照常用 cp.async。

结果 0.228 ms，9.40 TFLOPS，比 g2 快 1.17 倍，是 cublas 的 110%。4096³ 上 22.1 ms（g2 22.4，cublas 21.7）。

# 瓶颈分析

报告：`ncuFile/g3_streamk.ncu-repz`，`./build/gemm`，`--kernel-name` 只匹配 g3，跳过校验 + warmup 6 次。

```
ncu --set full --kernel-name regex:g3_streamk --launch-skip 6 --launch-count 1 -o ncuFile/g3_streamk ./build/gemm
```

结论：尾波消除（SM active 98%），每单位工作的周期也因为 BK = 16 少了 6%。到这里寄存器分块的 FFMA 路径
已经贴着硬件上限：每个 scheduler 每 cycle 发 0.60 条 FFMA，微基准上限 0.65；最大停顿 not_selected 是
"有 warp 可发，但发射槽被别的 warp 占了"，即调度器已经打满。

| 指标 | g3 | 说明 |
|---|---|---|
| Duration | 248.6 µs（ncu 2.39 GHz） | g2 292.2 µs |
| SM active / elapsed | 586K / 597K = 98% | g2 88%，尾波没了 |
| Compute (SM) Throughput | 65.4% | g2 56.7% |
| FMA 管线 | 活跃周期的 60.4% | g2 56.6%；0.60 FFMA/cycle/scheduler，上限 0.65 |
| 发射 | 0.66 inst/scheduler/cycle，可发射 warp 1.21 | g2 0.64 |
| 每条发射指令的 warp 延迟 | 3.01 周期 | g2 3.12 |
| 停顿 | not_selected 0.82；barrier 0.37 → 0.20，short_scoreboard 0.25 → 0.15，wait 0.13 → 0.07 | BK = 16 少一半 barrier |
| 指令数 | 37.4M | g2 38.4M，循环开销减半 |
| 资源 | 168 寄存器，49 KB shared，24 block，1 wave | |

4096³ 上的验证：先用双缓冲（BK = 8）跑 stream-K，24 个 block 分散在整个矩阵上，L2 命中率只有 42%，
long_scoreboard 2.09（1024 时 0.11），每个 k-step 1.43 µs，比 g2 慢一倍；g2 在 4096 没这么差只是因为
24 个常驻 block 恰好锁步读同一个 A panel。换成三级流水后 22.1 ms，和 cublas 持平。

下一步：FFMA 路径到顶了。tensor core 是另一条路：输入本来就是 FP16 可表示的值，用 cuBLAS FP16 输入 +
FP32 累加测，1024³ 是 16.0 TFLOPS（FP32 的 1.9 倍），4096³ 是 24.4。要再往上只能做 HMMA 版本。

# 参考资料

https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf
https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async
https://arxiv.org/abs/2301.03598
