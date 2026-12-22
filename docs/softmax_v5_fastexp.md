# 理论分析

v5 = v4 的 kernel 换 `__expf`（硬件 MUFU 指令，2 ulp 误差），精度要求放宽 10 倍。
launch 复用 `LaunchV4<ExpFast>`，没有新的 kernel 结构。

```
./build/softmax_bench -s 12544x128,50176x64 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v4_warp    12544x128                   0.0133      0.0123    964.92   1.00  1.45e-02   ok
softmax_v5_fastexp 12544x128                   0.0123      0.0122    1045.33   1.01  1.45e-03   ok
cudnn              12544x128                   0.0123      0.0119    1042.62   1.01  0.00e+00   ok
copy               12544x128                   0.0127      0.0123    1011.10   1.02  0.00e+00   ok
softmax_v4_warp    50176x64                   0.0564      0.0519    455.63   1.11  1.94e-02   ok
softmax_v5_fastexp 50176x64                   0.0563      0.0532    456.15   1.15  1.88e-03   ok
cudnn              50176x64                   0.0554      0.0461    463.79   1.20  0.00e+00   ok
copy               50176x64                   0.0461      0.0440    557.51   1.00  0.00e+00   ok

结论：没有收益。12544x128 13.3 -> 12.3 us 在噪声内（v4 自己的 min 就是 12.3），50176x64 完全不变。
relerr 小 10 倍只是因为分母（容差）放大了 10 倍，原始误差和 v4 相同：`__expf` 在这些输入上并没有比 `expf` 更不准，
但也没有换来时间。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v5_fastexp ./build/softmax_bench -k softmax_v5_fastexp -s 12544x128 --profile
```

结论：指令 218 万 -> 191 万（-12%），时间不变，这个区间不是发射瓶颈，少几条 MUFU 没有用。

| 指标 | v5 | v4 |
|---|---|---|
| Duration | 27 us | 27 us |
| 寄存器 / Occupancy | 21 / 88.4% | 21 / 89.3% |
| DRAM Throughput | 90.7%（冷态） | 90.5% |
| L1TEX / L2 / SM 吞吐 | 32.0% / 38.4% / 32.0% | 35.3% / 38.6% / 35.3% |
| 发射 | 32.1%，191 万条 | 36.7%，218 万条 |
| Warp 停顿 | long_scoreboard 25.8 | long_scoreboard 21.7 |
| L1 读 sector | 200.7K | 200.7K |

停顿还在 long_scoreboard：每 lane 4 条独立的 LDG.32 等内存延迟，exp 快一点不改变等待时间。

方向：减少 load 指令条数而不是 exp：128 列对齐时一条 float4 读完，64 列以下按子 warp 分组让每个 lane 都有活干（v7）。
v5 不进最终分派，保留作记录。

# 参考资料

https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html
