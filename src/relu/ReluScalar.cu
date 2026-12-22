#include "relu/ReluKernels.h"

#include <cuda_runtime.h>

#include "common/CudaCheck.h"

namespace {

constexpr int kBlock = 256;

__global__ void relu_scalar(const float* __restrict__ x, float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  y[i] = fmaxf(x[i], 0.f);
}

int g_grid_blocks = 0;

}

void LaunchReluScalar(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  relu_scalar<<<(n + kBlock - 1) / kBlock, kBlock>>>(x, y, n);
}

int ReluGridBlocks256() {
  if (g_grid_blocks == 0) {
    int sms = 0;
    int threads_per_sm = 0;
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(
        cudaDeviceGetAttribute(&threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, 0));
    g_grid_blocks = sms * (threads_per_sm / kBlock);
  }
  return g_grid_blocks;
}
