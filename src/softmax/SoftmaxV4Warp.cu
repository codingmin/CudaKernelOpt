#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <typename E>
__global__ void softmax_v4_warp(const float* __restrict__ x, float* __restrict__ y, int cols, int rows) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const size_t r = size_t(blockIdx.x) * softmax_detail::kWarps + wid;
  if (r >= size_t(rows)) {
    return;
  }
  const float* row = x + r * cols;
  float* out = y + r * cols;

  constexpr int kL = 4;
  float v[kL];
  float m = softmax_detail::kNegInf;
#pragma unroll
  for (int j = 0; j < kL; ++j) {
    const int i = lane + 32 * j;
    v[j] = i < cols ? row[i] : softmax_detail::kNegInf;
    m = fmaxf(m, v[j]);
  }
  m = softmax_detail::WarpMax(m);

  float s = 0.f;
#pragma unroll
  for (int j = 0; j < kL; ++j) {
    v[j] = E::Apply(v[j] - m);
    s += v[j];
  }
  s = softmax_detail::WarpSum(s);

#pragma unroll
  for (int j = 0; j < kL; ++j) {
    const int i = lane + 32 * j;
    if (i < cols) {
      out[i] = v[j] / s;
    }
  }
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV4(const float* x, float* y, int rows, int cols) {
  if (cols > kWarpMaxCols) {
    LaunchV3<E>(x, y, rows, cols);
    return;
  }
  softmax_v4_warp<E><<<(rows + kWarps - 1) / kWarps, kBlock>>>(x, y, cols, rows);
}

template void LaunchV4<ExpStd>(const float*, float*, int, int);
template void LaunchV4<ExpFast>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV4Warp(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV4<softmax_detail::ExpStd>(x, y, rows, cols);
}
