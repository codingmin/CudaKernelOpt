#include "relu/ReluKernels.h"

#include <cuda_runtime.h>

namespace {

constexpr int kBlock = 256;

__global__ void relu_v0_naive(const float* __restrict__ x, float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  if (x[i] < 0.f) {
    y[i] = 0.f;
  } else {
    y[i] = x[i];
  }
}

}

void LaunchReluV0Naive(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  relu_v0_naive<<<(n + kBlock - 1) / kBlock, kBlock>>>(x, y, n);
}
