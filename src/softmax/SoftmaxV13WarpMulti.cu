#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <typename E, bool VEC, int kF4>
__global__ void softmax_v13_warp_multi(const float* __restrict__ x, float* __restrict__ y, int cols,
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

  float4 v[kF4];
  int cnt[kF4];
#pragma unroll
  for (int j = 0; j < kF4; ++j) {
    const int b = 4 * (lane + 32 * j);
    const int c = cols - b;
    cnt[j] = c >= 4 ? 4 : (c > 0 ? c : 0);
    v[j] = make_float4(softmax_detail::kNegInf, softmax_detail::kNegInf, softmax_detail::kNegInf,
                       softmax_detail::kNegInf);
    if (c >= 4) {
      if constexpr (VEC) {
        v[j] = reinterpret_cast<const float4*>(row)[lane + 32 * j];
      } else {
        v[j] = make_float4(row[b], row[b + 1], row[b + 2], row[b + 3]);
      }
    } else if (c > 0) {
      v[j].x = row[b];
      if (c > 1) v[j].y = row[b + 1];
      if (c > 2) v[j].z = row[b + 2];
    }
  }

  float m = softmax_detail::kNegInf;
#pragma unroll
  for (int j = 0; j < kF4; ++j) {
    m = fmaxf(m, fmaxf(fmaxf(v[j].x, v[j].y), fmaxf(v[j].z, v[j].w)));
  }
  m = softmax_detail::WarpMax(m);

  float s = 0.f;
#pragma unroll
  for (int j = 0; j < kF4; ++j) {
    v[j].x = E::Apply(v[j].x - m);
    v[j].y = E::Apply(v[j].y - m);
    v[j].z = E::Apply(v[j].z - m);
    v[j].w = E::Apply(v[j].w - m);
    s += (v[j].x + v[j].y) + (v[j].z + v[j].w);
  }
  s = softmax_detail::WarpSum(s);

#pragma unroll
  for (int j = 0; j < kF4; ++j) {
    const int b = 4 * (lane + 32 * j);
    if (cnt[j] == 4) {
      if constexpr (VEC) {
        reinterpret_cast<float4*>(out)[lane + 32 * j] =
            make_float4(v[j].x / s, v[j].y / s, v[j].z / s, v[j].w / s);
      } else {
        out[b] = v[j].x / s;
        out[b + 1] = v[j].y / s;
        out[b + 2] = v[j].z / s;
        out[b + 3] = v[j].w / s;
      }
    } else if (cnt[j] > 0) {
      out[b] = v[j].x / s;
      if (cnt[j] > 1) out[b + 1] = v[j].y / s;
      if (cnt[j] > 2) out[b + 2] = v[j].z / s;
    }
  }
}

template <typename E, bool VEC>
void LaunchV13Impl(const float* x, float* y, int rows, int cols) {
  const unsigned blocks = unsigned((size_t(rows) + softmax_detail::kWarps - 1) / softmax_detail::kWarps);
  if (cols <= 256) {
    softmax_v13_warp_multi<E, VEC, 2><<<blocks, softmax_detail::kBlock>>>(x, y, cols, rows);
  } else if (cols <= 512) {
    softmax_v13_warp_multi<E, VEC, 4><<<blocks, softmax_detail::kBlock>>>(x, y, cols, rows);
  } else {
    softmax_v13_warp_multi<E, VEC, 8><<<blocks, softmax_detail::kBlock>>>(x, y, cols, rows);
  }
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV13(const float* x, float* y, int rows, int cols) {
  if (cols <= kWarpMaxCols || cols > 1024) {
    LaunchV12<E>(x, y, rows, cols);
    return;
  }
  const bool vec = ((cols & 3) == 0) && Aligned16(x) && Aligned16(y);
  if (vec) {
    LaunchV13Impl<E, true>(x, y, rows, cols);
  } else {
    LaunchV13Impl<E, false>(x, y, rows, cols);
  }
}

template void LaunchV13<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV13WarpMulti(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV13<softmax_detail::ExpStd>(x, y, rows, cols);
}
