#ifndef CUDAKERNELOPTEXERCISE_GEMM_CPASYNC_H_
#define CUDAKERNELOPTEXERCISE_GEMM_CPASYNC_H_

#include <cuda_runtime.h>

#include <cstdint>

inline __device__ void CpAsync16(void* smem, const void* gmem) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem) : "memory");
}

inline __device__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
inline __device__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

#endif
