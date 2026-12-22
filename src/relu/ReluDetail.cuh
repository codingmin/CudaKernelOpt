#ifndef CUDAKERNELOPTEXERCISE_RELU_DETAIL_CUH_
#define CUDAKERNELOPTEXERCISE_RELU_DETAIL_CUH_

#include <cuda_runtime.h>

#include <cstdint>

inline bool ReluAligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

__device__ inline float4 Relu4(float4 v) {
  return make_float4(fmaxf(v.x, 0.f), fmaxf(v.y, 0.f), fmaxf(v.z, 0.f), fmaxf(v.w, 0.f));
}

#endif
