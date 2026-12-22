# 理论分析

`softmax_opt1` 只做分派，按列数选前面测出来最快的路径：

| cols | 路径 | 结构 |
|---|---|---|
| <= 128 | v7 | 子 warp 分组，4 / 8 / 16 / 32 个 lane 一行，float4 |
| 128 ~ 768 | v15 | 一个 warp 一行，槽数 = ceil(cols / 32)，lane 交错标量 |
| 768 ~ 16384 | v16 | 一行一个 block，整行进寄存器，float4 或 lane 交错标量 |
| > 16384 | v11 | 按 8 MB 分块，partial + 合并写出两个 kernel |

```
./build/softmax --rounds 3
```

kernel                          shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v0_naive   llm_hidden_4096x4096        0.5356      0.5325    250.62   1.00  1.66e-03   ok
softmax_opt1       llm_hidden_4096x4096        0.5345      0.5315    251.10   1.00  1.66e-03   ok
cudnn              llm_hidden_4096x4096        0.5345      0.5335    251.10   1.00  0.00e+00   ok
cub                llm_hidden_4096x4096        1.5967      1.5933     84.06   1.00  0.00e+00   ok
copy               llm_hidden_4096x4096        0.5407      0.5376    248.24   1.00  0.00e+00   ok
softmax_v0_naive   llm_vocab_1x128256          0.0973      0.0969     10.55   1.00  3.63e-05   ok
softmax_opt1       llm_vocab_1x128256          0.0079      0.0072    129.81   1.03  1.82e-05   ok
cudnn              llm_vocab_1x128256          0.0932      0.0922     11.01   1.00  0.00e+00   ok
cub                llm_vocab_1x128256          0.0225      0.0215     45.55   1.00  0.00e+00   ok
copy               llm_vocab_1x128256          0.0033      0.0030    314.35   1.01  0.00e+00   ok
softmax_v0_naive   llm_vocab_8x128256          0.0975      0.0971     84.19   1.00  5.45e-05   ok
softmax_opt1       llm_vocab_8x128256          0.0228      0.0225    359.76   1.02  2.72e-05   ok
cudnn              llm_vocab_8x128256          0.0932      0.0922     88.03   1.00  0.00e+00   ok
cub                llm_vocab_8x128256          0.0399      0.0389    205.54   1.00  0.00e+00   ok
copy               llm_vocab_8x128256          0.0092      0.0082    890.67   1.00  0.00e+00   ok
softmax_v0_naive   llm_vocab_512x128256        4.1769      4.1656    125.77   1.00  7.26e-05   ok
softmax_opt1       llm_vocab_512x128256        2.1508      2.1484    244.25   1.00  3.63e-05   ok
cudnn              llm_vocab_512x128256        5.2767      5.2678     99.56   1.00  0.00e+00   ok
cub                llm_vocab_512x128256        6.2214      6.2188     84.44   1.00  0.00e+00   ok
copy               llm_vocab_512x128256        2.1115      2.1084    248.80   1.00  0.00e+00   ok
softmax_v0_naive   cnn_cls_16x1000              0.0041      0.0031     31.25   1.00  3.88e-03   ok
softmax_opt1       cnn_cls_16x1000              0.0031      0.0020     41.67   1.00  3.86e-03   ok
cudnn              cnn_cls_16x1000              0.0041      0.0039     31.25   1.00  0.00e+00   ok
cub                cnn_cls_16x1000              0.0092      0.0082     13.89   1.00  0.00e+00   ok
copy               cnn_cls_16x1000              0.0031      0.0020     41.67   1.00  0.00e+00   ok
softmax_v0_naive   cnn_nchw_16x64x56x56       20.2322     20.2295     81.26   1.00  2.10e-02   ok
softmax_opt1       cnn_nchw_16x64x56x56        6.5454      6.5423    251.19   1.00  2.09e-02   ok
cudnn              cnn_nchw_16x64x56x56        6.5454      6.5423    251.19   1.00  0.00e+00   ok
copy               cnn_nchw_16x64x56x56        6.6056      6.5991    248.91   1.00  0.00e+00   ok
softmax_v0_naive   cnn_nchw_16x128x28x28      11.0848     10.9343    148.33   1.00  1.96e-02   ok
softmax_opt1       cnn_nchw_16x128x28x28        6.5444      6.5413    251.23   1.00  1.52e-02   ok
cudnn              cnn_nchw_16x128x28x28        6.5475      6.5444    251.12   1.00  0.00e+00   ok
cub                cnn_nchw_16x128x28x28        0.1503      0.1494     85.46   1.00  0.00e+00   ok
copy               cnn_nchw_16x128x28x28        6.6017      6.5956    249.05   1.00  0.00e+00   ok
softmax_v0_naive   attn_1x8x2048x2048          1.0689      1.0660    251.14   1.00  3.17e-03   ok
softmax_opt1       attn_1x8x2048x2048          1.0680      1.0664    251.34   1.00  3.15e-03   ok
cudnn              attn_1x8x2048x2048          1.0691     1.0660    251.10   1.00  0.00e+00   ok
cub                attn_1x8x2048x2048          3.1918      3.1877     84.10   1.00  0.00e+00   ok
copy               attn_1x8x2048x2048          1.0793     1.0772    248.71   1.00  0.00e+00   ok
softmax_v0_naive   gen_1024x1024               0.0143      0.0142     585.14   1.05  3.96e-03   ok
softmax_opt1       gen_1024x1024               0.0102      0.0100    819.20   1.01  4.04e-03   ok
cudnn              gen_1024x1024               0.0241      0.0236     347.67   1.02  0.00e+00   ok
cub                gen_1024x1024               0.0420      0.0419     199.80   1.02  0.00e+00   ok
copy               gen_1024x1024               0.0092      0.0091    910.22   1.01  0.00e+00   ok

cub 在 cnn_nchw_16x64x56x56 上 OOM（同 v0 的说明），这一行没有数。

三个区间：

- DRAM 区间（4096x4096、两个 cnn_nchw、attn、8192 列以上）：opt1 全部 251 GB/s，等于 `cudnn` 和 `copy`，
  `cub` 的 3 倍。v0 只在行能放进缓存的 4096x4096 / attn 上有这个数。
- L2 区间（8x128256 8 MB、1024x1024 8 MB）：359 / 819 GB/s，`copy` 的 40% / 90%，cudnn 的 4.1 / 2.4 倍。
- 启动开销区间：1x128256 7.9 us（v11 的 2 个 launch + 63 个 block），cudnn 93 us（1 个 block），`copy` 3 us；
  16x1000 所有 kernel 3 ~ 4 us。

# 瓶颈分析

`softmax_opt1` 在 512x128256 上就是 v11，ncu 报告 `ncuFile/softmax_opt1.ncu-repz`（3 个 launch）和
`ncuFile/softmax_v11_tile_fused.ncu-repz` 的 kernel 相同：partial 35 us、写出 67 us，写出阶段 DRAM 读是回放假象，
nsys 里读 7.0%、写 82.6%。

```
ncu --set full --kernel-name regex:softmax --launch-count 3 -f -o ncuFile/softmax_opt1 ./build/softmax_bench -k softmax_opt1 -s 512x128256 --profile
```

剩余差距：

- DRAM 区间没有差距，251 GB/s 是显存带宽。
- L2 区间的 128256 列是 2 个 launch 的开销（8x128256：359 对 `copy` 890），真实推理里这种尺寸应该和前一个算子融合。
- L2 区间 1024 列以下是 `copy` 的 87% ~ 100%，差的是 max / sum 两次归约的延迟。

# 参考资料

https://docs.nvidia.com/deeplearning/cudnndeveloper-guide/index.html#softmax
