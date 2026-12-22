#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <int K, typename E>
__global__ void softmax_v16_reg_interleave(const float* __restrict__ x, float* __restrict__ y, int cols) {
  __shared__ float red[softmax_detail::kWarps];
  const size_t base = size_t(blockIdx.x) * cols;
  const float* row = x + base;
  float* out = y + base;

  float reg[4 * K];
#pragma unroll
  for (int j = 0; j < 4 * K; ++j) {
    const int b = threadIdx.x + softmax_detail::kBlock * j;
    reg[j] = b < cols ? row[b] : softmax_detail::kNegInf;
  }

  float m = softmax_detail::kNegInf;
#pragma unroll
  for (int j = 0; j < 4 * K; ++j) {
    m = fmaxf(m, reg[j]);
  }
  m = softmax_detail::BlockMax(m, red);

  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 4 * K; ++j) {
    reg[j] = E::Apply(reg[j] - m);
    s += reg[j];
  }
  s = softmax_detail::BlockSum(s, red);

#pragma unroll
  for (int j = 0; j < 4 * K; ++j) {
    const int b = threadIdx.x + softmax_detail::kBlock * j;
    if (b < cols) {
      out[b] = reg[j] / s;
    }
  }
}

template <typename E>
void LaunchV16Scalar(const float* x, float* y, int rows, int cols) {
  const int k = (cols + 1023) / 1024;
#define SOFTMAX_V16_CASE(K) \
  case K: softmax_v16_reg_interleave<K, E><<<rows, softmax_detail::kBlock>>>(x, y, cols); break;
  switch (k) {
    SOFTMAX_V16_CASE(1)
    SOFTMAX_V16_CASE(2)
    SOFTMAX_V16_CASE(3)
    SOFTMAX_V16_CASE(4)
    SOFTMAX_V16_CASE(5)
    SOFTMAX_V16_CASE(6)
    SOFTMAX_V16_CASE(7)
    SOFTMAX_V16_CASE(8)
    SOFTMAX_V16_CASE(9)
    SOFTMAX_V16_CASE(10)
    SOFTMAX_V16_CASE(11)
    SOFTMAX_V16_CASE(12)
    SOFTMAX_V16_CASE(13)
    SOFTMAX_V16_CASE(14)
    SOFTMAX_V16_CASE(15)
    default:
      SOFTMAX_V16_CASE(16)
  }
#undef SOFTMAX_V16_CASE
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV16(const float* x, float* y, int rows, int cols) {
  if (cols <= kWarpMidMaxCols) {
    LaunchV15<E>(x, y, rows, cols);
    return;
  }
  if (cols > kReg16MaxCols) {
    LaunchV11<E>(x, y, rows, cols);
    return;
  }
  const bool vec = ((cols & 3) == 0) && Aligned16(x) && Aligned16(y);
  if (vec) {
    LaunchReg<E>(x, y, rows, cols, true);
  } else {
    LaunchV16Scalar<E>(x, y, rows, cols);
  }
}

template void LaunchV16<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV16RegInterleave(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV16<softmax_detail::ExpStd>(x, y, rows, cols);
}
