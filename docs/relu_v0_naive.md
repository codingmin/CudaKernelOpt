# 理论分析

y = max(x, 0)，一线程一元素，一条 LDG 配一条 STG，没有数据复用。n 个元素读写 8n 字节，是纯带宽问题，
上限是同规模的拷贝（`memcpy` D2D 和手写 `copy` roofline）。

```
./build/relu --rounds 3                               # gen_64M
./build/relu_bench -s 802816,67108864 --rounds 5      # L2 区间
```

kernel                          shape        med_ms      min_ms       GB/s spread    relerr   ok
relu_v0_naive                   gen_64M      2.1361      2.1350     251.34   1.00  0.00e+00   ok
cudnn                           gen_64M      2.1412      2.1381     250.74   1.00  0.00e+00   ok
cub                             gen_64M      2.1370      2.1350     251.22   1.00  0.00e+00   ok
copy                            gen_64M      2.1565      2.1545     248.95   1.00  0.00e+00   ok
memcpy                          gen_64M      2.1371      2.1350     251.22   1.00  0.00e+00   ok
relu_v0_naive                   802816       0.0092      0.0090     696.89   1.00  0.00e+00   ok
cudnn                           802816       0.0082      0.0079     784.00   1.00  0.00e+00   ok
cub                             802816       0.0072      0.0072     896.00   1.02  0.00e+00   ok
copy                            802816       0.0080      0.0072     799.62   1.02  0.00e+00   ok
memcpy                          802816       0.0072      0.0068     896.00   1.00  0.00e+00   ok

RTX 4060：显存 17 Gbps x 128 bit = 272 GB/s，`memcpy` 实测 251 GB/s（92%）；L2 24 MB，驻留在 L2 里的拷贝约 800 ~ 900 GB/s。
两行分别对应两个区间：

- DRAM 区间（gen_64M，512 MB 读写）：v0 251 GB/s，和 `memcpy` 持平，已经到库的水平，没有空间。
- L2 区间（n = 802816，读写共 6.4 MB 全在 L2 里）：v0 697 GB/s，`copy` 800、`cub` / `memcpy` 896 GB/s，差 13% ~ 22%，
  这里带宽不是上限，是指令开销。

# 瓶颈分析

两份报告：`ncuFile/relu_v0_naive.ncu-repz`（DRAM 区间，67108864）和 `ncuFile/relu_v0_naive_l2.ncu-repz`（L2 区间，802816）。
L2 区间要加 `--cache-control none`：ncu 默认每次 replay 前清 L2，6.4 MB 的工作集被赶到 DRAM，量到的是 14 us 的 DRAM 读，不是计时循环里的 9 us。

```
ncu --set full --kernel-name regex:relu_v0_naive --launch-count 1 -f -o ncuFile/relu_v0_naive ./build/relu_bench -k relu_v0_naive -s 67108864 --profile
ncu --set full --cache-control none --kernel-name regex:relu_v0_naive --launch-count 1 -f -o ncuFile/relu_v0_naive_l2 ./build/relu_bench -k relu_v0_naive -s 802816 --profile
```

结论：DRAM 带宽瓶颈，95.3% 峰值。warp 大部分时间在等加载（long_scoreboard 94%），但 41 个活跃 warp 的未完成加载已经把
DRAM 队列填满，所以这个区间加多少并行度都没用。

| 指标 | 值 | 说明 |
|---|---|---|
| Duration | 2.09 ms，SM 2.48 GHz | 251 GB/s |
| DRAM Throughput | 95.3%（读 268 MB，写 256 MB） | 写少 12 MB 是还没写回的 L2 脏行 |
| L1TEX / L2 / SM 吞吐 | 28.3% / 35.4% / 13.5% | 都不是瓶颈 |
| Occupancy | 85.2%，40.9 warp/SM（理论 100%，16 寄存器，6 block/SM） | 262144 个 block x 256 线程，每个 SM 1820 波 |
| Warp 停顿 | long_scoreboard 141 / 150 周期 = 94% | 等全局加载返回 |
| 发射 | 0.07 warp/scheduler/cycle | 3355 万条 warp 指令，每 32 个元素 16 条 |

SASS（主路径）：`LDG` 之后是 `FSETP.GEU` + 两条带谓词的 `STG`（分别存 x 和 0）+ `EXIT`，每个元素 5 条指令，
分支谓词让两条 STG 串行发射。

结论（L2 区间）：DRAM 读 0 字节，L2 命中 99.5%，数据全在 L2 里。L2 吞吐 73.5%、L1TEX 56.7%、SM 38.7%，没有单元到 90%，
所以这里不是带宽瓶颈，是一线程一元素的指令和延迟开销：3136 个 block x 256 线程，每线程一条 LDG 等一次 L2 延迟、写 4 字节，
Occupancy 只有 63.9%。

方向：DRAM 区间已经到顶。L2 区间 v0 比 `copy` 慢 13%，每元素 5 条指令、每条 STG 只写 4 字节，
下一步先去掉谓词分支（v1_fmaxf），再把每线程处理的元素数做成 4 个、用 128 位访问（v2_float4）。

# 参考资料

https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf
https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#instruction-optimization
