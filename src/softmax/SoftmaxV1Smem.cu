#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <typename E>
__global__ void softmax_v1_smem(const float* __restrict__ x, float* __restrict__ y, int cols) {
  extern __shared__ float sm[];
  __shared__ float red[softmax_detail::kWarps];
  const size_t base = size_t(blockIdx.x) * cols;
  const float* row = x + base;
  float* out = y + base;

  for (int i = threadIdx.x; i < cols; i += softmax_detail::kBlock) {
    sm[i] = row[i];
  }
  __syncthreads();

  float m = softmax_detail::kNegInf;
  for (int i = threadIdx.x; i < cols; i += softmax_detail::kBlock) {
    m = fmaxf(m, sm[i]);
  }
  m = softmax_detail::BlockMax(m, red);

  float s = 0.f;
  for (int i = threadIdx.x; i < cols; i += softmax_detail::kBlock) {
    s += E::Apply(sm[i] - m);
  }
  s = softmax_detail::BlockSum(s, red);

  for (int i = threadIdx.x; i < cols; i += softmax_detail::kBlock) {
    out[i] = E::Apply(sm[i] - m) / s;
  }
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV1(const float* x, float* y, int rows, int cols) {
  if (cols > kSmemMaxCols) {
    LaunchV0(x, y, rows, cols);
    return;
  }
  softmax_v1_smem<E><<<rows, kBlock, cols * sizeof(float)>>>(x, y, cols);
}

template void LaunchV1<ExpStd>(const float*, float*, int, int);
template void LaunchV1<ExpFast>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV1Smem(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV1<softmax_detail::ExpStd>(x, y, rows, cols);
}
