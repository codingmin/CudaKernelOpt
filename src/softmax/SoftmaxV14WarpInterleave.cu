#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <typename E, bool VEC, int kF4>
__global__ void softmax_v14_warp_interleave(const float* __restrict__ x, float* __restrict__ y, int cols,
                                            int rows) {
  constexpr int kN = 4 * kF4;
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
    v[j] = softmax_detail::kNegInf;
  }

  if constexpr (VEC) {
#pragma unroll
    for (int g = 0; g < kF4; ++g) {
      const int b = 4 * (lane + 32 * g);
      const int c = cols - b;
      if (c >= 4) {
        const float4 t = reinterpret_cast<const float4*>(row)[lane + 32 * g];
        v[4 * g] = t.x;
        v[4 * g + 1] = t.y;
        v[4 * g + 2] = t.z;
        v[4 * g + 3] = t.w;
      } else {
        for (int k = 0; k < 4 && k < c; ++k) {
          v[4 * g + k] = row[b + k];
        }
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < kN; ++j) {
      const int b = lane + 32 * j;
      if (b < cols) {
        v[j] = row[b];
      }
    }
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

  if constexpr (VEC) {
#pragma unroll
    for (int g = 0; g < kF4; ++g) {
      const int b = 4 * (lane + 32 * g);
      const int c = cols - b;
      if (c >= 4) {
        reinterpret_cast<float4*>(out)[lane + 32 * g] =
            make_float4(v[4 * g] / s, v[4 * g + 1] / s, v[4 * g + 2] / s, v[4 * g + 3] / s);
      } else {
        for (int k = 0; k < 4 && k < c; ++k) {
          out[b + k] = v[4 * g + k] / s;
        }
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < kN; ++j) {
      const int b = lane + 32 * j;
      if (b < cols) {
        out[b] = v[j] / s;
      }
    }
  }
}

template <typename E, bool VEC>
void LaunchV14Impl(const float* x, float* y, int rows, int cols) {
  const unsigned blocks = unsigned((size_t(rows) + softmax_detail::kWarps - 1) / softmax_detail::kWarps);
  if (cols <= 256) {
    softmax_v14_warp_interleave<E, VEC, 2><<<blocks, softmax_detail::kBlock>>>(x, y, cols, rows);
  } else if (cols <= 512) {
    softmax_v14_warp_interleave<E, VEC, 4><<<blocks, softmax_detail::kBlock>>>(x, y, cols, rows);
  } else {
    softmax_v14_warp_interleave<E, VEC, 8><<<blocks, softmax_detail::kBlock>>>(x, y, cols, rows);
  }
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV14(const float* x, float* y, int rows, int cols) {
  if (cols <= kWarpMaxCols || cols > 1024) {
    LaunchV13<E>(x, y, rows, cols);
    return;
  }
  const bool vec = ((cols & 3) == 0) && Aligned16(x) && Aligned16(y);
  if (vec) {
    LaunchV14Impl<E, true>(x, y, rows, cols);
  } else {
    LaunchV14Impl<E, false>(x, y, rows, cols);
  }
}

template void LaunchV14<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV14WarpInterleave(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV14<softmax_detail::ExpStd>(x, y, rows, cols);
}
