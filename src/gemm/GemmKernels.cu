#include "gemm/GemmKernels.h"

#include <cuda_runtime.h>

namespace {

constexpr int kTileCols = 32;
constexpr int kTileRows = 8;

}

__global__ void g0_naive(const float* __restrict__ a, const float* __restrict__ b,
                         float* __restrict__ c, int m, int n, int k) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) {
    return;
  }
  float acc = 0.f;
  for (int i = 0; i < k; ++i) {
    acc += a[row * k + i] * b[i * n + col];
  }
  c[row * n + col] = acc;
}

void LaunchG0Naive(const float* a, const float* b, float* c, int m, int n, int k) {
  g0_naive<<<dim3((n + kTileCols - 1) / kTileCols, (m + kTileRows - 1) / kTileRows),
             dim3(kTileCols, kTileRows)>>>(a, b, c, m, n, k);
}
