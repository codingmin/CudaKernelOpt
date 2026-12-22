# 理论分析

y = exp(x - max) / sum(exp(x - max))，按行独立。v0 一行一个 block（256 线程），直接读写全局内存，三遍循环：求 max、
求 sum、写结果，后两遍各算一次 exp。n 个元素 3 读 1 写 = 16n 字节，而同规模的拷贝只有 8n 字节，所以上限是拷贝的 1/2；
行能留在缓存里时后两遍读命中，只剩 1 读 1 写，和拷贝一样。

```
./build/softmax --rounds 3
./build/softmax_bench -s 512x128256,4096x4096 --rounds 3
```

kernel             shape                       med_ms      min_ms      GB/s spread    relerr   ok
softmax_v0_naive   llm_hidden_4096x4096        0.5356      0.5325    250.62   1.00  1.66e-03   ok
cudnn              llm_hidden_4096x4096        0.5345      0.5335    251.10   1.00  0.00e+00   ok
cub                llm_hidden_4096x4096        1.5967      1.5933     84.06   1.00  0.00e+00   ok
copy               llm_hidden_4096x4096        0.5407      0.5376    248.24   1.00  0.00e+00   ok
softmax_v0_naive   llm_vocab_1x128256          0.0973      0.0969     10.55   1.00  3.63e-05   ok
cudnn              llm_vocab_1x128256          0.0932      0.0922     11.01   1.00  0.00e+00   ok
cub                llm_vocab_1x128256          0.0225      0.0215     45.55   1.00  0.00e+00   ok
copy               llm_vocab_1x128256          0.0033      0.0030    314.35   1.01  0.00e+00   ok
softmax_v0_naive   llm_vocab_8x128256          0.0975      0.0971     84.19   1.00  5.45e-05   ok
cudnn              llm_vocab_8x128256          0.0932      0.0922     88.03   1.00  0.00e+00   ok
cub                llm_vocab_8x128256          0.0399      0.0389    205.54   1.00  0.00e+00   ok
copy               llm_vocab_8x128256          0.0092      0.0082    890.67   1.00  0.00e+00   ok
softmax_v0_naive   llm_vocab_512x128256        4.1769      4.1656    125.77   1.00  7.26e-05   ok
cudnn              llm_vocab_512x128256        5.2767      5.2678     99.56   1.00  0.00e+00   ok
cub                llm_vocab_512x128256        6.2214      6.2188     84.44   1.00  0.00e+00   ok
copy               llm_vocab_512x128256        2.1115      2.1084    248.80   1.00  0.00e+00   ok
softmax_v0_naive   cnn_cls_16x1000              0.0041      0.0031     31.25   1.00  3.88e-03   ok
cudnn              cnn_cls_16x1000              0.0041      0.0039     31.25   1.00  0.00e+00   ok
cub                cnn_cls_16x1000              0.0092      0.0082     13.89   1.00  0.00e+00   ok
copy               cnn_cls_16x1000              0.0031      0.0020     41.67   1.00  0.00e+00   ok
softmax_v0_naive   cnn_nchw_16x64x56x56       20.2322     20.2295     81.26   1.00  2.10e-02   ok
cudnn              cnn_nchw_16x64x56x56        6.5454      6.5423    251.19   1.00  0.00e+00   ok
copy               cnn_nchw_16x64x56x56        6.6056      6.5991    248.91   1.00  0.00e+00   ok
softmax_v0_naive   cnn_nchw_16x128x28x28      11.0848     10.9343    148.33   1.00  1.96e-02   ok
cudnn              cnn_nchw_16x128x28x28        6.5475      6.5444    251.12   1.00  0.00e+00   ok
cub                cnn_nchw_16x128x28x28        0.1503      0.1494     85.46   1.00  0.00e+00   ok
copy               cnn_nchw_16x128x28x28        6.6017     6.5956    249.05   1.00  0.00e+00   ok
softmax_v0_naive   attn_1x8x2048x2048          1.0689      1.0660    251.14   1.00  3.17e-03   ok
cudnn              attn_1x8x2048x2048          1.0691     1.0660    251.10   1.00  0.00e+00   ok
cub                attn_1x8x2048x2048          3.1918     3.1877     84.10   1.00  0.00e+00   ok
copy               attn_1x8x2048x2048          1.0793     1.0772    248.71   1.00  0.00e+00   ok
softmax_v0_naive   gen_1024x1024               0.0143      0.0142     585.14   1.05  3.96e-03   ok
cudnn              gen_1024x1024               0.0241      0.0236    347.67   1.02  0.00e+00   ok
cub                gen_1024x1024               0.0420      0.0419    199.80   1.02  0.00e+00   ok
copy               gen_1024x1024               0.0092      0.0091    910.22   1.01  0.00e+00   ok
softmax_v0_naive   512x128256                  4.1728      4.1615    125.90   1.00  7.26e-05   ok
cudnn              512x128256                  5.2758      5.2705     99.57   1.00  0.00e+00   ok
cub                512x128256                  6.2216      6.2185     84.44   1.00  0.00e+00   ok
copy               512x128256                  2.1104      2.1074    248.92   1.00  0.00e+00   ok

cub 在 cnn_nchw_16x64x56x56 上 OOM（x/y/ref 2.5 GB + cub 的 exp 缓冲 0.8 GB + cudnn 句柄占的 workspace，桌面占了 4 GB 显存），这一行没有数。

三个区间（RTX 4060：显存 251 GB/s，L2 24 MB，驻留在 L2 的拷贝 900 ~ 1000 GB/s）：

- DRAM 区间：行在缓存里放得下的形状（4096x4096 16 KB 一行、attn 8 KB 一行）v0 三遍读只有第一遍下 DRAM，
  0.53 / 1.07 ms 都是 251 GB/s，等于 `cudnn` 和 `copy`，比 `cub` 快 3 倍。
  行放不下的 512x128256（513 KB 一行）每一遍都下 DRAM：4.17 ms 125.9 GB/s，`copy` 的 51%，cudnn 的 1.26 倍。
  64 / 128 列的 cnn_nchw 一行只有 256 / 512 B，一个 block 256 线程只有前 64 / 128 个有活干，20.2 / 11.1 ms，
  cudnn 的 1 / 3 ~ 1 / 2。
- L2 区间（8x128256 8 MB、1024x1024 8 MB）：84 / 585 GB/s，`copy` 890 / 910，cudnn 88 / 348。
- 启动开销区间：1x128256 只有 1 个 block，v0 97 us、cudnn 93 us（也是 1 个 block），`copy` 3 us；16x1000 全部 3 ~ 4 us。

# 瓶颈分析

```
ncu --set full --kernel-name regex:softmax --launch-count 1 -f -o ncuFile/softmax_v0_naive ./build/softmax_bench -k softmax_v0_naive -s 512x128256 --profile
```

结论：512x128256 是 DRAM 带宽瓶颈，95.3% 峰值，读 783 MB（x 的 3 倍）写 252 MB，16n 字节的流量决定了 125 GB/s。
occupancy 93.9% 没有用，warp 都在等加载。

| 指标 | 值 | 说明 |
|---|---|---|
| Duration | 4.12 ms | 125 GB/s |
| DRAM Throughput | 95.3%（读 783 MB，写 252 MB） | 3 读 1 写，行 513 KB 放不进缓存 |
| L1TEX / L2 / SM 吞吐 | 10.5% / 24.8% / 8.3% | 都不是瓶颈 |
| Occupancy | 93.9%，38 寄存器，512 block x 256 线程 | 一行一个 block |
| Warp 停顿 | long_scoreboard 125 / 150 周期 = 83% | 等全局加载返回 |
| 发射 | 8.3%，8199 万条 warp 指令 | 每 32 个元素 3 次 LDG + 1 次 STG + 2 次 exp |

4096x4096（同一报告命令换成 `-s 4096x4096`，行 16 KB 留在 L1/L2）：DRAM 95.2%，读 67 MB = x 的 1 遍，写 61 MB，
L2 命中 69%，2530 万条指令，occupancy 85%。这个区间 1 读 1 写已经是流量下限，v0 就等于 `copy`，没有空间。

64 / 128 列的形状（cnn_nchw）相反：数据总量 1.6 GB 远大于 L2，但一个 block 256 线程只有 64 / 128 个有活干，
3.2M / 1.25M 个 block 的三遍归约和 `__syncthreads` 开销算进来，按带宽折算 DRAM 只用了 32% / 59%，不是带宽瓶颈。

方向：128256 列要把 16n 字节降到 8n，先做 online（v3，2 读 1 写），再做分段让第二遍读命中 L2（v6 ~ v11）；
64 ~ 128 列改成一个 warp 一行（v4），去掉 block 归约和空闲线程。

# 参考资料

https://docs.nvidia.com/deeplearning/cudnndeveloper-guide/index.html#softmax
https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
