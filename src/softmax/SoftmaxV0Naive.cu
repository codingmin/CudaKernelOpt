#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

__global__ void softmax_v0_naive(const float* __restrict__ x, float* __restrict__ y, int cols) {
  __shared__ float red[softmax_detail::kWarps];
  const size_t base = size_t(blockIdx.x) * cols;
  const float* row = x + base;
  float* out = y + base;

  float m = softmax_detail::kNegInf;
  for (int i = threadIdx.x; i < cols; i += softmax_detail::kBlock) {
    m = fmaxf(m, row[i]);
  }
  m = softmax_detail::BlockMax(m, red);

  float s = 0.f;
  for (int i = threadIdx.x; i < cols; i += softmax_detail::kBlock) {
    s += expf(row[i] - m);
  }
  s = softmax_detail::BlockSum(s, red);

  for (int i = threadIdx.x; i < cols; i += softmax_detail::kBlock) {
    out[i] = expf(row[i] - m) / s;
  }
}

}  // namespace

namespace softmax_detail {

void LaunchV0(const float* x, float* y, int rows, int cols) {
  softmax_v0_naive<<<rows, kBlock>>>(x, y, cols);
}

}  // namespace softmax_detail

void LaunchSoftmaxV0Naive(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV0(x, y, rows, cols);
}
