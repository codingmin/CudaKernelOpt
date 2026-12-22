# 理论分析

`relu_opt1` 直接走 v2_float4：x、y 都 16 字节对齐时一线程一个 float4（`LDG.E.128` + 4 x `FMNMX` + `STG.E.128`），
尾部不足 4 个的元素由最后一个线程标量处理；指针没对齐时退回 `ReluScalar`。
v3 ~ v5 在两个区间都没有超过 v2，所以不再按规模分支。

```
./build/relu --rounds 3
```

kernel                          shape             med_ms      min_ms       GB/s spread    relerr   ok
relu_v0_naive                   llm_1x4096        0.0029      0.0021      11.38   1.00  0.00e+00   ok
relu_opt1                       llm_1x4096        0.0031      0.0021      10.67   1.00  0.00e+00   ok
memcpy                          llm_1x4096        0.0031      0.0021      10.67   1.00  0.00e+00   ok
relu_v0_naive                   cnn_1x64x56x56    0.0041      0.0039     392.00   1.00  0.00e+00   ok
relu_opt1                       cnn_1x64x56x56    0.0037      0.0031     440.14   1.00  0.00e+00   ok
cudnn                           cnn_1x64x56x56    0.0043      0.0041     377.26   1.00  0.00e+00   ok
cub                             cnn_1x64x56x56    0.0041      0.0031     392.00   1.00  0.00e+00   ok
memcpy                          cnn_1x64x56x56    0.0041      0.0031     392.00   1.00  0.00e+00   ok
relu_v0_naive                   cnn_1x256x56x56   0.0092      0.0089     696.89   1.00  0.00e+00   ok
relu_opt1                       cnn_1x256x56x56   0.0072      0.0061     896.00   1.00  0.00e+00   ok
cudnn                           cnn_1x256x56x56   0.0082      0.0072     784.00   1.00  0.00e+00   ok
cub                             cnn_1x256x56x56   0.0072      0.0071     896.00   1.00  0.00e+00   ok
memcpy                          cnn_1x256x56x56   0.0072      0.0061     896.00   1.00  0.00e+00   ok
relu_v0_naive                   cnn_16x256x56x56  0.4086      0.4074     251.51   1.00  0.00e+00   ok
relu_opt1                       cnn_16x256x56x56  0.4086      0.4069     251.51   1.00  0.00e+00   ok
cudnn                           cnn_16x256x56x56  0.4116      0.4076     249.67   1.00  0.00e+00   ok
cub                             cnn_16x256x56x56  0.4086      0.4076     251.51   1.00  0.00e+00   ok
memcpy                          cnn_16x256x56x56  0.4086      0.4065     251.51   1.00  0.00e+00   ok
relu_v0_naive                   gen_64M           2.1361      2.1350     251.34   1.00  0.00e+00   ok
relu_opt1                       gen_64M           2.1371      2.1350     251.22   1.00  0.00e+00   ok
cudnn                           gen_64M           2.1412      2.1391     250.74   1.00  0.00e+00   ok
cub                             gen_64M           2.1371      2.1350     251.22   1.00  0.00e+00   ok
memcpy                          gen_64M           2.1371      2.1350     251.22   1.00  0.00e+00   ok

三个区间：

- 启动开销区间（llm_1x4096、llm_8x4096，< 32 KB）：所有 kernel 都是 2 ~ 3 us，等于 `memcpy` 的启动延迟，带宽数字没有意义。
- L2 区间（cnn_1x64x56x56 1.6 MB、cnn_1x256x56x56 6.4 MB）：v0 392 / 697 GB/s，opt1 440 / 896 GB/s，与 `cub`、`memcpy` 持平，
  比 cudnn 的 377 / 784 快 15%。
- DRAM 区间（cnn_16x256x56x56 102 MB、gen_16M 128 MB、gen_64M 512 MB）：全部 251 GB/s，`memcpy` 的 92% 理论峰值，
  v0 就已经到了，opt1 与 `cub`、`memcpy` 相同，比 cudnn 快 0.5% ~ 1%。

# 瓶颈分析

`relu_opt1` 就是 `relu_v2_float4` 的 kernel，ncu 数据同 `ncuFile/relu_v2_float4.ncu-repz`：DRAM 区间 95.3% 带宽峰值，
L2 区间 896 GB/s 等于 `memcpy`。

剩余差距：

- DRAM 区间没有差距，带宽物理上限。
- L2 区间 opt1 = `memcpy` = `cub`，比手写 `copy` roofline（800 GB/s，固定 grid + ILP4 循环，结构和 v4 一样）快 12%，
  说明 roofline 自己也不是最优写法，`memcpy` 才是真正的上限。
- 小于 32 KB 的形状是启动延迟主导，~2 us，改 kernel 没有用；真实推理里这种尺寸的 ReLU 应该融合进前一个算子。

# 参考资料

https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
