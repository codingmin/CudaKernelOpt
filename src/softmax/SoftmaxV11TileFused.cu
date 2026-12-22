#include "softmax/SoftmaxKernels.h"

#include <algorithm>

#include "softmax/SoftmaxDetail.cuh"

namespace {

constexpr size_t kTileBytes = size_t(8) << 20;

template <typename E>
__global__ void softmax_v11_write(const float* __restrict__ x, float* __restrict__ y, int cols, int chunks,
                                  const float* __restrict__ pm, const float* __restrict__ ps) {
  __shared__ float2 ms;
  const size_t b = blockIdx.x;
  const size_t row = b / chunks;
  const int beg = int(b % chunks) * softmax_detail::kSplitChunk;
  const int end = min(cols, beg + softmax_detail::kSplitChunk);

  if (threadIdx.x < 32) {
    const float* pr = pm + row * chunks;
    const float* sr = ps + row * chunks;
    float m = softmax_detail::kNegInf, s = 0.f;
    for (int k = threadIdx.x; k < chunks; k += 32) {
      softmax_detail::OnlineMerge(m, s, pr[k], sr[k]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const float m2 = __shfl_xor_sync(0xffffffffu, m, offset);
      const float s2 = __shfl_xor_sync(0xffffffffu, s, offset);
      softmax_detail::OnlineMerge(m, s, m2, s2);
    }
    if (threadIdx.x == 0) {
      ms = make_float2(m, s);
    }
  }
  __syncthreads();
  const float m = ms.x, s = ms.y;

  const float* p = x + row * cols;
  float* out = y + row * cols;
  for (int i = beg + threadIdx.x; i < end; i += softmax_detail::kBlock) {
    out[i] = E::Apply(p[i] - m) / s;
  }
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV11(const float* x, float* y, int rows, int cols) {
  if (cols <= kReg16MaxCols) {
    LaunchV9<E>(x, y, rows, cols);
    return;
  }
  const int chunks = (cols + kSplitChunk - 1) / kSplitChunk;
  const int tile_rows = int(std::max<size_t>(1, kTileBytes / (size_t(cols) * sizeof(float))));
  const size_t nb_tile = size_t(tile_rows) * chunks;
  float* ws = SplitWorkspace(2 * nb_tile);
  float* pm = ws;
  float* ps = pm + nb_tile;
  for (int r0 = 0; r0 < rows; r0 += tile_rows) {
    const int nr = std::min(tile_rows, rows - r0);
    const size_t nb = size_t(nr) * chunks;
    const float* xs = x + size_t(r0) * cols;
    float* ys = y + size_t(r0) * cols;
    LaunchSplitPartial<E>(xs, cols, chunks, nb, pm, ps);
    softmax_v11_write<E><<<nb, kBlock>>>(xs, ys, cols, chunks, pm, ps);
  }
}

template void LaunchV11<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV11TileFused(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV11<softmax_detail::ExpStd>(x, y, rows, cols);
}
