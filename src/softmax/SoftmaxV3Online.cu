#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <typename E>
__global__ void softmax_v3_online(const float* __restrict__ x, float* __restrict__ y, int cols) {
  __shared__ float redm[softmax_detail::kWarps];
  __shared__ float reds[softmax_detail::kWarps];
  const size_t base = size_t(blockIdx.x) * cols;
  const float* row = x + base;
  float* out = y + base;

  float m = softmax_detail::kNegInf, s = 0.f;
  for (int i = threadIdx.x; i < cols; i += softmax_detail::kBlock) {
    softmax_detail::OnlineUpdate(m, s, row[i]);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float m2 = __shfl_xor_sync(0xffffffffu, m, offset);
    const float s2 = __shfl_xor_sync(0xffffffffu, s, offset);
    softmax_detail::OnlineMerge(m, s, m2, s2);
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) {
    redm[threadIdx.x >> 5] = m;
    reds[threadIdx.x >> 5] = s;
  }
  __syncthreads();
  const int own = threadIdx.x >> 5;
#pragma unroll
  for (int w = 0; w < softmax_detail::kWarps; ++w) {
    if (w == own) {
      continue;
    }
    softmax_detail::OnlineMerge(m, s, redm[w], reds[w]);
  }

  for (int i = threadIdx.x; i < cols; i += softmax_detail::kBlock) {
    out[i] = E::Apply(row[i] - m) / s;
  }
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV3(const float* x, float* y, int rows, int cols) {
  if (cols <= kSmemMaxCols) {
    LaunchV2<E>(x, y, rows, cols);
    return;
  }
  softmax_v3_online<E><<<rows, kBlock>>>(x, y, cols);
}

template void LaunchV3<ExpStd>(const float*, float*, int, int);
template void LaunchV3<ExpFast>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV3Online(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV3<softmax_detail::ExpStd>(x, y, rows, cols);
}
