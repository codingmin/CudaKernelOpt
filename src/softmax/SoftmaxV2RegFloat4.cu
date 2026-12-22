#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <int K, typename E, bool VEC>
__global__ void softmax_reg_kernel(const float* __restrict__ x, float* __restrict__ y, int cols) {
  __shared__ float red[softmax_detail::kWarps];
  const size_t base = size_t(blockIdx.x) * cols;
  const float* row = x + base;
  const float4* row4 = reinterpret_cast<const float4*>(row);
  float4* out4 = reinterpret_cast<float4*>(y + base);

  float4 reg[K];
  int cnt[K];
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const int b = 4 * (threadIdx.x + softmax_detail::kBlock * j);
    const int c = cols - b;
    cnt[j] = c >= 4 ? 4 : (c > 0 ? c : 0);
    reg[j] = make_float4(softmax_detail::kNegInf, softmax_detail::kNegInf, softmax_detail::kNegInf,
                         softmax_detail::kNegInf);
    if (c >= 4) {
      if constexpr (VEC) {
        reg[j] = row4[threadIdx.x + softmax_detail::kBlock * j];
      } else {
        reg[j] = make_float4(row[b], row[b + 1], row[b + 2], row[b + 3]);
      }
    } else if (c > 0) {
      reg[j].x = row[b];
      if (c > 1) reg[j].y = row[b + 1];
      if (c > 2) reg[j].z = row[b + 2];
    }
  }

  float m = softmax_detail::kNegInf;
#pragma unroll
  for (int j = 0; j < K; ++j) {
    m = fmaxf(m, fmaxf(fmaxf(reg[j].x, reg[j].y), fmaxf(reg[j].z, reg[j].w)));
  }
  m = softmax_detail::BlockMax(m, red);

  float s = 0.f;
#pragma unroll
  for (int j = 0; j < K; ++j) {
    reg[j].x = E::Apply(reg[j].x - m);
    reg[j].y = E::Apply(reg[j].y - m);
    reg[j].z = E::Apply(reg[j].z - m);
    reg[j].w = E::Apply(reg[j].w - m);
    s += (reg[j].x + reg[j].y) + (reg[j].z + reg[j].w);
  }
  s = softmax_detail::BlockSum(s, red);

#pragma unroll
  for (int j = 0; j < K; ++j) {
    const int b = 4 * (threadIdx.x + softmax_detail::kBlock * j);
    if (cnt[j] == 4) {
      const float4 o = make_float4(reg[j].x / s, reg[j].y / s, reg[j].z / s, reg[j].w / s);
      if constexpr (VEC) {
        out4[threadIdx.x + softmax_detail::kBlock * j] = o;
      } else {
        float* out = y + base;
        out[b] = o.x;
        out[b + 1] = o.y;
        out[b + 2] = o.z;
        out[b + 3] = o.w;
      }
    } else if (cnt[j] > 0) {
      float* out = y + base;
      out[b] = reg[j].x / s;
      if (cnt[j] > 1) out[b + 1] = reg[j].y / s;
      if (cnt[j] > 2) out[b + 2] = reg[j].z / s;
    }
  }
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchReg(const float* x, float* y, int rows, int cols, bool vec) {
  const int k = (cols + 1023) / 1024;
#define SOFTMAX_REG_CASE(K)                                                                           \
  case K:                                                                                             \
    if (vec)                                                                                          \
      softmax_reg_kernel<K, E, true><<<rows, kBlock>>>(x, y, cols);                                   \
    else                                                                                              \
      softmax_reg_kernel<K, E, false><<<rows, kBlock>>>(x, y, cols);                                  \
    break;
  switch (k) {
    SOFTMAX_REG_CASE(1)
    SOFTMAX_REG_CASE(2)
    SOFTMAX_REG_CASE(3)
    SOFTMAX_REG_CASE(4)
    SOFTMAX_REG_CASE(5)
    SOFTMAX_REG_CASE(6)
    SOFTMAX_REG_CASE(7)
    SOFTMAX_REG_CASE(8)
    SOFTMAX_REG_CASE(9)
    SOFTMAX_REG_CASE(10)
    SOFTMAX_REG_CASE(11)
    SOFTMAX_REG_CASE(12)
    SOFTMAX_REG_CASE(13)
    SOFTMAX_REG_CASE(14)
    SOFTMAX_REG_CASE(15)
    default:
      SOFTMAX_REG_CASE(16)
  }
#undef SOFTMAX_REG_CASE
}

template void LaunchReg<ExpStd>(const float*, float*, int, int, bool);
template void LaunchReg<ExpFast>(const float*, float*, int, int, bool);

template <typename E>
void LaunchV2(const float* x, float* y, int rows, int cols) {
  if (cols > kRegMaxCols || (cols & 3) != 0 || !Aligned16(x) || !Aligned16(y)) {
    LaunchV1<E>(x, y, rows, cols);
    return;
  }
  LaunchReg<E>(x, y, rows, cols, true);
}

template void LaunchV2<ExpStd>(const float*, float*, int, int);
template void LaunchV2<ExpFast>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV2RegFloat4(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV2<softmax_detail::ExpStd>(x, y, rows, cols);
}
