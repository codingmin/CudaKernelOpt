#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace {

template <typename E>
__global__ void softmax_v8_write(const float* __restrict__ x, float* __restrict__ y, int cols, int chunks,
                                 const float* __restrict__ pm, const float* __restrict__ ps) {
  const size_t b = blockIdx.x;
  const size_t row = b / chunks;
  const int beg = int(b % chunks) * softmax_detail::kSplitChunk;
  const int end = min(cols, beg + softmax_detail::kSplitChunk);
  const float* pr = pm + row * chunks;
  const float* sr = ps + row * chunks;
  float m = softmax_detail::kNegInf, s = 0.f;
  for (int k = 0; k < chunks; ++k) {
    softmax_detail::OnlineMerge(m, s, pr[k], sr[k]);
  }

  const float* p = x + row * cols;
  float* out = y + row * cols;
  for (int i = beg + threadIdx.x; i < end; i += softmax_detail::kBlock) {
    out[i] = E::Apply(p[i] - m) / s;
  }
}

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV8(const float* x, float* y, int rows, int cols) {
  if (cols <= kSmemMaxCols) {
    LaunchV7<E>(x, y, rows, cols);
    return;
  }
  const int chunks = (cols + kSplitChunk - 1) / kSplitChunk;
  const size_t nb = size_t(rows) * chunks;
  float* ws = SplitWorkspace(2 * nb);
  LaunchSplitPartial<E>(x, cols, chunks, nb, ws, ws + nb);
  softmax_v8_write<E><<<nb, kBlock>>>(x, y, cols, chunks, ws, ws + nb);
}

template void LaunchV8<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV8Split2(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV8<softmax_detail::ExpStd>(x, y, rows, cols);
}
