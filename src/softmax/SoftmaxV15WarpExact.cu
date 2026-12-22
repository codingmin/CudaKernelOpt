#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <typename E, int kN>
__global__ void softmax_v15_warp_exact(const float* __restrict__ x, float* __restrict__ y, int cols,
                                       int rows) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const size_t r = size_t(blockIdx.x) * softmax_detail::kWarps + wid;
  if (r >= size_t(rows)) {
    return;
  }
  const size_t base = r * size_t(cols);
  const float* row = x + base;
  float* out = y + base;

  float v[kN];
#pragma unroll
  for (int j = 0; j < kN; ++j) {
    const int b = lane + 32 * j;
    v[j] = b < cols ? row[b] : softmax_detail::kNegInf;
  }

  float m = softmax_detail::kNegInf;
#pragma unroll
  for (int j = 0; j < kN; ++j) {
    m = fmaxf(m, v[j]);
  }
  m = softmax_detail::WarpMax(m);

  float s = 0.f;
#pragma unroll
  for (int j = 0; j < kN; ++j) {
    v[j] = E::Apply(v[j] - m);
    s += v[j];
  }
  s = softmax_detail::WarpSum(s);

  const float inv = 1.f / s;
#pragma unroll
  for (int j = 0; j < kN; ++j) {
    const int b = lane + 32 * j;
    if (b < cols) {
      out[b] = v[j] * inv;
    }
  }
}

template <typename E>
void LaunchV15Impl(const float* x, float* y, int rows, int cols) {
  const unsigned blocks = unsigned((size_t(rows) + softmax_detail::kWarps - 1) / softmax_detail::kWarps);
  const int n = (cols + 31) / 32;
#define SOFTMAX_V15_CASE(N) \
  case N: softmax_v15_warp_exact<E, N><<<blocks, softmax_detail::kBlock>>>(x, y, cols, rows); break;
  switch (n) {
    SOFTMAX_V15_CASE(5) SOFTMAX_V15_CASE(6) SOFTMAX_V15_CASE(7) SOFTMAX_V15_CASE(8)
    SOFTMAX_V15_CASE(9) SOFTMAX_V15_CASE(10) SOFTMAX_V15_CASE(11) SOFTMAX_V15_CASE(12)
    SOFTMAX_V15_CASE(13) SOFTMAX_V15_CASE(14) SOFTMAX_V15_CASE(15) SOFTMAX_V15_CASE(16)
    SOFTMAX_V15_CASE(17) SOFTMAX_V15_CASE(18) SOFTMAX_V15_CASE(19) SOFTMAX_V15_CASE(20)
    SOFTMAX_V15_CASE(21) SOFTMAX_V15_CASE(22) SOFTMAX_V15_CASE(23) SOFTMAX_V15_CASE(24)
    default:
      break;
  }
#undef SOFTMAX_V15_CASE
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV15(const float* x, float* y, int rows, int cols) {
  if (cols <= kWarpMaxCols || cols > kWarpMidMaxCols) {
    LaunchV14<E>(x, y, rows, cols);
    return;
  }
  LaunchV15Impl<E>(x, y, rows, cols);
}

template void LaunchV15<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV15WarpExact(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV15<softmax_detail::ExpStd>(x, y, rows, cols);
}
