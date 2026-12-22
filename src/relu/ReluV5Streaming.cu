#include "relu/ReluKernels.h"

#include <cuda_runtime.h>

#include <algorithm>

#include "relu/ReluDetail.cuh"

namespace {

constexpr int kBlock = 256;

__global__ void relu_v5_streaming(const float4* __restrict__ x, float4* __restrict__ y, int n4,
                                  int n) {
  const int stride = gridDim.x * blockDim.x;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n4; i += 4 * stride) {
    const float4 a = __ldcs(x + i);
    const float4 b = __ldcs(x + i + stride);
    const float4 c = __ldcs(x + i + 2 * stride);
    const float4 d = __ldcs(x + i + 3 * stride);
    __stcs(y + i, Relu4(a));
    __stcs(y + i + stride, Relu4(b));
    __stcs(y + i + 2 * stride, Relu4(c));
    __stcs(y + i + 3 * stride, Relu4(d));
  }
  for (; i < n4; i += stride) {
    __stcs(y + i, Relu4(__ldcs(x + i)));
  }
  if (blockIdx.x == 0 && threadIdx.x < 3) {
    const int j = n4 * 4 + threadIdx.x;
    if (j < n) {
      reinterpret_cast<float*>(y)[j] = fmaxf(reinterpret_cast<const float*>(x)[j], 0.f);
    }
  }
}

}

void LaunchReluV5Streaming(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  if (!ReluAligned16(x) || !ReluAligned16(y)) {
    LaunchReluScalar(x, y, n);
    return;
  }
  const int n4 = n / 4;
  const int blocks = std::min(ReluGridBlocks256(), (n4 / 4 + kBlock - 1) / kBlock + 1);
  relu_v5_streaming<<<blocks, kBlock>>>(reinterpret_cast<const float4*>(x),
                                        reinterpret_cast<float4*>(y), n4, n);
}
