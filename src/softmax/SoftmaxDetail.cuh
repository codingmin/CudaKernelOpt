#ifndef CUDAKERNELOPTEXERCISE_SOFTMAX_DETAIL_CUH_
#define CUDAKERNELOPTEXERCISE_SOFTMAX_DETAIL_CUH_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace softmax_detail {

constexpr int kBlock = 256;
constexpr int kWarps = kBlock / 32;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr int kRegMaxCols = 4 * 4 * kBlock;
constexpr int kReg16MaxCols = 16 * 4 * kBlock;
constexpr int kSmemMaxCols = 8192;
constexpr int kWarpMaxCols = 128;
constexpr int kWarpMidMaxCols = 768;
constexpr int kSplitChunk = 2048;

struct ExpStd {
  static __device__ float Apply(float v) { return expf(v); }
};

struct ExpFast {
  static __device__ float Apply(float v) { return __expf(v); }
};

inline bool Aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

__device__ inline float WarpMax(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ inline float WarpSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ inline float BlockMax(float v, float* red) {
  __syncthreads();
  v = WarpMax(v);
  if ((threadIdx.x & 31) == 0) {
    red[threadIdx.x >> 5] = v;
  }
  __syncthreads();
  float r = kNegInf;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    r = fmaxf(r, red[w]);
  }
  return r;
}

__device__ inline float BlockSum(float v, float* red) {
  __syncthreads();
  v = WarpSum(v);
  if ((threadIdx.x & 31) == 0) {
    red[threadIdx.x >> 5] = v;
  }
  __syncthreads();
  float r = 0.f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    r += red[w];
  }
  return r;
}

__device__ inline void OnlineUpdate(float& m, float& s, float v) {
  if (v > m) {
    s = s * expf(m - v) + 1.f;
    m = v;
  } else {
    s += expf(v - m);
  }
}

__device__ inline void OnlineMerge(float& m, float& s, float m2, float s2) {
  if (m2 == kNegInf) {
    return;
  }
  if (m == kNegInf) {
    m = m2;
    s = s2;
    return;
  }
  const float mg = fmaxf(m, m2);
  s = s * expf(m - mg) + s2 * expf(m2 - mg);
  m = mg;
}

float* SplitWorkspace(size_t count);
template <typename E>
void LaunchSplitPartial(const float* x, int cols, int chunks, size_t nb, float* pm, float* ps);
void LaunchSplitCombine(const float* pm, const float* ps, int chunks, int rows, float* rm, float* rs);
template <typename E>
void LaunchSplitWrite(const float* x, float* y, int cols, int chunks, size_t nb, const float* rm,
                      const float* rs);
template <typename E>
void LaunchReg(const float* x, float* y, int rows, int cols, bool vec);

void LaunchV0(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV1(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV2(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV3(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV4(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV6(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV7(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV8(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV9(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV10(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV11(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV12(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV13(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV14(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV15(const float* x, float* y, int rows, int cols);
template <typename E>
void LaunchV16(const float* x, float* y, int rows, int cols);
}  // namespace softmax_detail

#endif
