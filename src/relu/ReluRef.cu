#include "relu/ReluKernels.h"

#include <cuda_runtime.h>

#include <algorithm>

#include "common/CudaCheck.h"
#include "relu/ReluDetail.cuh"

#ifdef CUDAKERNELOPTEXERCISE_HAS_CUDNN
#include <cudnn.h>

#include "common/CudnnHandle.h"
#endif

#ifdef CUDAKERNELOPTEXERCISE_HAS_CUB
#include <cub/cub.cuh>
#include <cuda/std/tuple>
#include <thrust/execution_policy.h>
#include <thrust/system/cuda/execution_policy.h>
#include <thrust/transform.h>
#endif

#ifdef CUDAKERNELOPTEXERCISE_HAS_CUDNN
namespace {

class CudnnRelu {
 public:
  static CudnnRelu& Instance() {
    static CudnnRelu instance;
    return instance;
  }
  CudnnRelu(const CudnnRelu&) = delete;
  CudnnRelu& operator=(const CudnnRelu&) = delete;
  CudnnRelu(CudnnRelu&&) = delete;
  CudnnRelu& operator=(CudnnRelu&&) = delete;

  void Run(const float* x, float* y, int n) {
    SetTensorNchw(m_tensor.Get(), 1, n, 1, 1);
    const float alpha = 1.f;
    const float beta = 0.f;
    CheckCudnn(cudnnActivationForward(m_handle.Get(), m_activation.Get(), &alpha, m_tensor.Get(), x,
                                      &beta, m_tensor.Get(), y),
               "cudnnActivationForward");
  }

 private:
  CudnnRelu() {
    CheckCudnn(cudnnSetActivationDescriptor(m_activation.Get(), CUDNN_ACTIVATION_RELU,
                                            CUDNN_PROPAGATE_NAN, 0.0),
               "cudnnSetActivationDescriptor");
  }

  CudnnHandle m_handle;
  CudnnTensorDesc m_tensor;
  CudnnActivationDesc m_activation;
};

}

void LaunchCudnnRelu(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  CudnnRelu::Instance().Run(x, y, n);
}
#endif

#ifdef CUDAKERNELOPTEXERCISE_HAS_CUB
namespace {

struct ReluOp {
  __device__ float operator()(float v) const { return fmaxf(v, 0.f); }
};

}

void LaunchThrustRelu(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  thrust::transform(thrust::cuda::par.on(nullptr), x, x + n, y, ReluOp{});
}

void LaunchCubRelu(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cub::DeviceTransform::Transform(::cuda::std::make_tuple(x), y, n, ReluOp{}, nullptr));
}
#endif

namespace {

__global__ void relu_copy4(const float4* __restrict__ x, float4* __restrict__ y, int n4, int n) {
  const int stride = gridDim.x * blockDim.x;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n4; i += 4 * stride) {
    const float4 a = x[i];
    const float4 b = x[i + stride];
    const float4 c = x[i + 2 * stride];
    const float4 d = x[i + 3 * stride];
    y[i] = a;
    y[i + stride] = b;
    y[i + 2 * stride] = c;
    y[i + 3 * stride] = d;
  }
  for (; i < n4; i += stride) {
    y[i] = x[i];
  }
  if (blockIdx.x == 0 && threadIdx.x < 3) {
    const int j = n4 * 4 + threadIdx.x;
    if (j < n) {
      reinterpret_cast<float*>(y)[j] = reinterpret_cast<const float*>(x)[j];
    }
  }
}

__global__ void relu_copy_scalar(const float* __restrict__ x, float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  y[i] = x[i];
}

}

void LaunchCopy4(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  if (!ReluAligned16(x) || !ReluAligned16(y)) {
    relu_copy_scalar<<<(n + 255) / 256, 256>>>(x, y, n);
    return;
  }
  const int n4 = n / 4;
  const int blocks = std::min(ReluGridBlocks256(), (n4 / 4 + 255) / 256 + 1);
  relu_copy4<<<blocks, 256>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(y), n4,
                             n);
}

void LaunchMemcpy(const float* x, float* y, int n) {
  if (n <= 0) {
    return;
  }
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cudaMemcpyAsync(y, x, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
}
