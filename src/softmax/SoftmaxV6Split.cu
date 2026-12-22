#include "softmax/SoftmaxKernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <mutex>

#include "common/CudaCheck.h"
#include "common/DeviceBuffer.h"
#include "softmax/SoftmaxDetail.cuh"

namespace {

template <typename E>
__global__ void softmax_v6_partial(const float* __restrict__ x, int cols, int chunks, float* pm, float* ps) {
  __shared__ float redm[softmax_detail::kWarps];
  __shared__ float reds[softmax_detail::kWarps];
  const size_t b = blockIdx.x;
  const size_t row = b / chunks;
  const int c = int(b % chunks);
  const int beg = c * softmax_detail::kSplitChunk;
  const int end = min(cols, beg + softmax_detail::kSplitChunk);
  const float* p = x + row * cols;

  float m = softmax_detail::kNegInf, s = 0.f;
  for (int i = beg + threadIdx.x; i < end; i += softmax_detail::kBlock) {
    softmax_detail::OnlineUpdate(m, s, p[i]);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float m2 = __shfl_xor_sync(0xffffffffu, m, offset);
    const float s2 = __shfl_xor_sync(0xffffffffu, s, offset);
    softmax_detail::OnlineMerge(m, s, m2, s2);
  }
  if ((threadIdx.x & 31) == 0) {
    redm[threadIdx.x >> 5] = m;
    reds[threadIdx.x >> 5] = s;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < softmax_detail::kWarps; ++w) {
      softmax_detail::OnlineMerge(m, s, redm[w], reds[w]);
    }
    pm[b] = m;
    ps[b] = s;
  }
}

__global__ void softmax_v6_combine(const float* __restrict__ pm, const float* __restrict__ ps, int chunks,
                                   int rows, float* rm, float* rs) {
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
    float m = softmax_detail::kNegInf, s = 0.f;
    const float* pr = pm + size_t(r) * chunks;
    const float* sr = ps + size_t(r) * chunks;
    for (int c = 0; c < chunks; ++c) {
      softmax_detail::OnlineMerge(m, s, pr[c], sr[c]);
    }
    rm[r] = m;
    rs[r] = s;
  }
}

template <typename E>
__global__ void softmax_v6_write(const float* __restrict__ x, float* __restrict__ y, int cols, int chunks,
                                 const float* __restrict__ rm, const float* __restrict__ rs) {
  const size_t b = blockIdx.x;
  const size_t row = b / chunks;
  const int beg = int(b % chunks) * softmax_detail::kSplitChunk;
  const int end = min(cols, beg + softmax_detail::kSplitChunk);
  const float m = rm[row], s = rs[row];
  const float* p = x + row * cols;
  float* out = y + row * cols;
  for (int i = beg + threadIdx.x; i < end; i += softmax_detail::kBlock) {
    out[i] = E::Apply(p[i] - m) / s;
  }
}

int CombineBlocks(int rows) {
  return std::min((rows + softmax_detail::kBlock - 1) / softmax_detail::kBlock, 144);
}

std::mutex g_workspace_mutex;

}  // namespace

namespace softmax_detail {

float* SplitWorkspace(size_t count) {
  std::lock_guard<std::mutex> lock(g_workspace_mutex);
  static DeviceBuffer workspace;
  if (workspace.Count() < count) {
    workspace.Alloc(count);
  }
  return workspace.Get();
}

template <typename E>
void LaunchSplitPartial(const float* x, int cols, int chunks, size_t nb, float* pm, float* ps) {
  softmax_v6_partial<E><<<nb, kBlock>>>(x, cols, chunks, pm, ps);
}

template void LaunchSplitPartial<ExpStd>(const float*, int, int, size_t, float*, float*);

void LaunchSplitCombine(const float* pm, const float* ps, int chunks, int rows, float* rm, float* rs) {
  softmax_v6_combine<<<CombineBlocks(rows), kBlock>>>(pm, ps, chunks, rows, rm, rs);
}

template <typename E>
void LaunchSplitWrite(const float* x, float* y, int cols, int chunks, size_t nb, const float* rm,
                      const float* rs) {
  softmax_v6_write<E><<<nb, kBlock>>>(x, y, cols, chunks, rm, rs);
}

template void LaunchSplitWrite<ExpStd>(const float*, float*, int, int, size_t, const float*, const float*);

template <typename E>
void LaunchV6(const float* x, float* y, int rows, int cols) {
  if (cols <= kSmemMaxCols) {
    LaunchV4<E>(x, y, rows, cols);
    return;
  }
  const int chunks = (cols + kSplitChunk - 1) / kSplitChunk;
  const size_t nb = size_t(rows) * chunks;
  float* ws = SplitWorkspace(2 * nb + 2 * size_t(rows));
  float* pm = ws;
  float* ps = pm + nb;
  float* rm = ps + nb;
  float* rs = rm + rows;
  LaunchSplitPartial<E>(x, cols, chunks, nb, pm, ps);
  LaunchSplitCombine(pm, ps, chunks, rows, rm, rs);
  LaunchSplitWrite<E>(x, y, cols, chunks, nb, rm, rs);
}

template void LaunchV6<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV6Split(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV6<softmax_detail::ExpStd>(x, y, rows, cols);
}
