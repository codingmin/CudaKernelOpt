# 理论分析

cublas 0.2516 ms，作为理论上可以达到的性能，作为目标，去优化。当前还有很大的空间。

kernel                          N      med_ms      min_ms    TFLOPS spread    relerr   ok
g0_naive                     1024      2.9829      2.1092      0.72   1.00  1.40e-06   ok
cublasSgemm                  1024      0.2516      0.2502      8.53   1.00  0.00e+00   ok

# 瓶颈分析

gemmNaive.ncu-repz  



# 参考资料

https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf

