#include "relu/ReluKernels.h"

#include <cuda_runtime.h>

namespace {

constexpr int kBlock = 256;

__global__ void relu_v1_fmaxf(const float* __restrict__ x, float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  y[i] = fmaxf(x[i], 0.f);
}

}

void LaunchReluV1Fmaxf(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  relu_v1_fmaxf<<<(n + kBlock - 1) / kBlock, kBlock>>>(x, y, n);
}
