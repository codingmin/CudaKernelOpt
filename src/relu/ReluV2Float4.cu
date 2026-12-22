#include "relu/ReluKernels.h"

#include <cuda_runtime.h>

#include "relu/ReluDetail.cuh"

namespace {

constexpr int kBlock = 256;

__global__ void relu_v2_float4(const float4* __restrict__ x, float4* __restrict__ y, int n4,
                               int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    y[i] = Relu4(x[i]);
  } else if (i == n4) {
    const float* xs = reinterpret_cast<const float*>(x);
    float* ys = reinterpret_cast<float*>(y);
    for (int j = n4 * 4; j < n; ++j) {
      ys[j] = fmaxf(xs[j], 0.f);
    }
  }
}

}

void LaunchReluV2Float4(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  if (!ReluAligned16(x) || !ReluAligned16(y)) {
    LaunchReluScalar(x, y, n);
    return;
  }
  const int n4 = n / 4;
  relu_v2_float4<<<(n4 + 1 + kBlock - 1) / kBlock, kBlock>>>(
      reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(y), n4, n);
}
