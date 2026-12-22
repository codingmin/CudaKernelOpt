#include "relu/ReluKernels.h"

#include <cuda_runtime.h>

#include <algorithm>

#include "relu/ReluDetail.cuh"

namespace {

constexpr int kBlock = 256;

__global__ void relu_v4_ilp4(const float4* __restrict__ x, float4* __restrict__ y, int n4, int n) {
  const int stride = gridDim.x * blockDim.x;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n4; i += 4 * stride) {
    const float4 a = x[i];
    const float4 b = x[i + stride];
    const float4 c = x[i + 2 * stride];
    const float4 d = x[i + 3 * stride];
    y[i] = Relu4(a);
    y[i + stride] = Relu4(b);
    y[i + 2 * stride] = Relu4(c);
    y[i + 3 * stride] = Relu4(d);
  }
  for (; i < n4; i += stride) {
    y[i] = Relu4(x[i]);
  }
  if (blockIdx.x == 0 && threadIdx.x < 3) {
    const int j = n4 * 4 + threadIdx.x;
    if (j < n) {
      reinterpret_cast<float*>(y)[j] = fmaxf(reinterpret_cast<const float*>(x)[j], 0.f);
    }
  }
}

}

void LaunchReluV4Ilp4(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  if (!ReluAligned16(x) || !ReluAligned16(y)) {
    LaunchReluScalar(x, y, n);
    return;
  }
  const int n4 = n / 4;
  const int blocks = std::min(ReluGridBlocks256(), (n4 / 4 + kBlock - 1) / kBlock + 1);
  relu_v4_ilp4<<<blocks, kBlock>>>(reinterpret_cast<const float4*>(x),
                                   reinterpret_cast<float4*>(y), n4, n);
}
