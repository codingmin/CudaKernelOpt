#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <typename E, int kLanes>
__global__ void softmax_v7_warp_float4(const float* __restrict__ x, float* __restrict__ y, int cols,
                                       int rows) {
  constexpr int kRowsPerWarp = 32 / kLanes;
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int grp = lane / kLanes;
  const int gl = lane % kLanes;
  const size_t r = size_t(blockIdx.x) * softmax_detail::kWarps * kRowsPerWarp + wid * kRowsPerWarp + grp;
  const size_t base = r * cols;
  const bool has = r < size_t(rows) && gl * 4 < cols;

  float4 v = make_float4(softmax_detail::kNegInf, softmax_detail::kNegInf, softmax_detail::kNegInf,
                         softmax_detail::kNegInf);
  if (has) {
    v = reinterpret_cast<const float4*>(x + base)[gl];
  }
  float m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
  float4 e;
  float s = 0.f;
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
  }
  e.x = E::Apply(v.x - m);
  e.y = E::Apply(v.y - m);
  e.z = E::Apply(v.z - m);
  e.w = E::Apply(v.w - m);
  s = (e.x + e.y) + (e.z + e.w);
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, offset);
  }
  if (has) {
    reinterpret_cast<float4*>(y + base)[gl] = make_float4(e.x / s, e.y / s, e.z / s, e.w / s);
  }
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV7(const float* x, float* y, int rows, int cols) {
  if (cols > kWarpMaxCols || (cols & 3) != 0 || !Aligned16(x) || !Aligned16(y)) {
    LaunchV6<E>(x, y, rows, cols);
    return;
  }
  const int lanes = cols <= 16 ? 4 : (cols <= 32 ? 8 : (cols <= 64 ? 16 : 32));
  const int rows_per_block = kWarps * (32 / lanes);
  const unsigned blocks = unsigned((rows + rows_per_block - 1) / rows_per_block);
  switch (lanes) {
    case 4:
      softmax_v7_warp_float4<E, 4><<<blocks, kBlock>>>(x, y, cols, rows);
      break;
    case 8:
      softmax_v7_warp_float4<E, 8><<<blocks, kBlock>>>(x, y, cols, rows);
      break;
    case 16:
      softmax_v7_warp_float4<E, 16><<<blocks, kBlock>>>(x, y, cols, rows);
      break;
    default:
      softmax_v7_warp_float4<E, 32><<<blocks, kBlock>>>(x, y, cols, rows);
      break;
  }
}

template void LaunchV7<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV7WarpFloat4(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV7<softmax_detail::ExpStd>(x, y, rows, cols);
}
