# 理论分析

```
./build/relu_bench -s 802816,67108864 --rounds 5
```

kernel                          shape        med_ms      min_ms       GB/s spread    relerr   ok
relu_v0_naive                   802816       0.0092      0.0090     696.89   1.00  0.00e+00   ok
relu_v1_fmaxf                   802816       0.0082      0.0080     784.00   1.00  0.00e+00   ok
cudnn                           802816       0.0082      0.0079     784.00   1.00  0.00e+00   ok
cub                             802816       0.0072      0.0072     896.00   1.02  0.00e+00   ok
memcpy                          802816       0.0072      0.0068     896.00   1.00  0.00e+00   ok
relu_v0_naive                   67108864     2.1361      2.1350     251.34   1.00  0.00e+00   ok
relu_v1_fmaxf                   67108864     2.1361      2.1340     251.34   1.00  0.00e+00   ok
memcpy                          67108864     2.1371      2.1350     251.22   1.00  0.00e+00   ok

v1_fmaxf：把 v0 的 `x > 0 ? x : 0` 换成 `fmaxf(x, 0.f)`。SASS 主路径从 `LDG` + `FSETP` + 两条带谓词的 `STG`（分别写 x 和 0）
+ `EXIT` 变成 `LDG` + `FMNMX` + `STG` + `EXIT`：去掉比较和谓词分支，一条 STG 固定写两者中较大的一个。

结果：DRAM 区间不变，251 GB/s；L2 区间 697 -> 784 GB/s（+12.5%），和 cudnn 持平，离 `cub` / `memcpy` 的 896 还差 14%。

# 瓶颈分析

两份报告：`ncuFile/relu_v1_fmaxf.ncu-repz`（DRAM 区间，67108864）和 `ncuFile/relu_v1_fmaxf_l2.ncu-repz`（L2 区间，802816）。
L2 区间要加 `--cache-control none`：ncu 默认每次 replay 前清 L2，6.4 MB 的工作集被赶到 DRAM，量到的是 DRAM 读，不是计时循环里的状态。

```
ncu --set full --kernel-name regex:relu_v1_fmaxf --launch-count 1 -f -o ncuFile/relu_v1_fmaxf ./build/relu_bench -k relu_v1_fmaxf -s 67108864 --profile
ncu --set full --cache-control none --kernel-name regex:relu_v1_fmaxf --launch-count 1 -f -o ncuFile/relu_v1_fmaxf_l2 ./build/relu_bench -k relu_v1_fmaxf -s 802816 --profile
```

结论（DRAM 区间）：DRAM 95.3%，与 v0 相同。指令数 33.55M -> 29.36M（-12.5%），L1TEX 吞吐 28.3% -> 15.4%，
但 DRAM 已经是瓶颈，少掉的指令换不成时间，2.08 ms 在噪声里。

结论（L2 区间）：DRAM 读 0 字节，L2 命中 99.8%。L2 吞吐 66.3%、L1TEX 51.5%、SM 33.7%，没有任何单元到 90%，这个区间不是带宽瓶颈。
指令 -12.5%，时间也 -12.5%（9.2 -> 8.2 us）：时间跟着指令数走，每线程还是只搬 4 字节、一条 LDG 等一次 L2 延迟，
3136 个 block 的启动和收尾开销摊不掉。

| 指标 | v0_naive | v1_fmaxf | 说明 |
|---|---|---|---|
| Duration（L2 区间） | 9.2 us | 8.2 us | 697 -> 784 GB/s |
| 指令数（L2 区间） | 401K | 351K | -12.5% |
| L2 / L1TEX / SM 吞吐 | 73.5% / 56.7% / 38.7% | 66.3% / 51.5% / 33.7% | 都没满 |
| Occupancy | 63.9% | 61.1% | 3136 block x 256 线程，一线程一元素 |
| Duration（DRAM 区间） | 2.09 ms | 2.08 ms | DRAM 95.3%，不变 |

下一步：每线程处理的元素数提到 4 个，一条 128 位 LDG / STG 搬 16 字节，把指令数再砍掉一个量级（v2_float4）。

# 参考资料

https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__cuda__math__single.html
