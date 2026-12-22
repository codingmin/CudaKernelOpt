#include "softmax/SoftmaxKernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <mutex>

#include "common/CudaCheck.h"
#include "common/DeviceBuffer.h"
#include "softmax/SoftmaxDetail.cuh"

#ifdef CUDAKERNELOPTEXERCISE_HAS_CUDNN
#include <cudnn.h>

#include "common/CudnnHandle.h"
#endif

#ifdef CUDAKERNELOPTEXERCISE_HAS_CUB
#include <cub/cub.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <cuda/functional>
#include <cuda/std/functional>
#endif

#ifdef CUDAKERNELOPTEXERCISE_HAS_CUDNN
namespace {

class CudnnSoftmax {
 public:
  static CudnnSoftmax& Instance() {
    static CudnnSoftmax instance;
    return instance;
  }
  CudnnSoftmax(const CudnnSoftmax&) = delete;
  CudnnSoftmax& operator=(const CudnnSoftmax&) = delete;
  CudnnSoftmax(CudnnSoftmax&&) = delete;
  CudnnSoftmax& operator=(CudnnSoftmax&&) = delete;

  void Run(const float* x, float* y, int rows, int cols) {
    SetTensorNhwc(m_tensor.Get(), 1, cols, 1, rows);
    const float alpha = 1.f;
    const float beta = 0.f;
    CheckCudnn(cudnnSoftmaxForward(m_handle.Get(), CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL,
                                   &alpha, m_tensor.Get(), x, &beta, m_tensor.Get(), y),
               "cudnnSoftmaxForward");
  }

 private:
  CudnnSoftmax() = default;

  CudnnHandle m_handle;
  CudnnTensorDesc m_tensor;
};

}  // namespace

void LaunchCudnnSoftmax(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  CudnnSoftmax::Instance().Run(x, y, rows, cols);
}
#endif

#ifdef CUDAKERNELOPTEXERCISE_HAS_CUB
namespace {

__global__ void softmax_cub_offsets(int* offsets, int rows, long long cols) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r <= rows) {
    offsets[r] = int(r * cols);
  }
}

__global__ void softmax_cub_exp(const float* __restrict__ x, const float* __restrict__ rowmax, float* e,
                                long long n, int cols) {
  const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (i < n) {
    e[i] = expf(x[i] - rowmax[i / cols]);
  }
}

__global__ void softmax_cub_div(const float* __restrict__ e, const float* __restrict__ rowsum, float* y,
                                long long n, int cols) {
  const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (i < n) {
    y[i] = e[i] / rowsum[i / cols];
  }
}

class CubSoftmax {
 public:
  static CubSoftmax& Instance() {
    static CubSoftmax instance;
    return instance;
  }
  CubSoftmax(const CubSoftmax&) = delete;
  CubSoftmax& operator=(const CubSoftmax&) = delete;
  CubSoftmax(CubSoftmax&&) = delete;
  CubSoftmax& operator=(CubSoftmax&&) = delete;

  void Run(const float* x, float* y, int rows, int cols) {
    std::lock_guard<std::mutex> lock(m_mutex);
    const long long n = static_cast<long long>(rows) * cols;
    if (static_cast<long long>(m_expbuf.Count()) < n) {
      m_expbuf.Alloc(static_cast<size_t>(n));
    }
    if (m_rows < rows) {
      m_rowmax.Alloc(static_cast<size_t>(rows));
      m_rowsum.Alloc(static_cast<size_t>(rows));
      m_offsets.Alloc(static_cast<size_t>(rows) + 1);
      m_rows = rows;
      m_built_rows = -1;
    }
    if (m_built_rows != rows || m_built_cols != cols) {
      softmax_cub_offsets<<<unsigned((rows + 1 + 255) / 256), 256>>>(Offsets(), rows, cols);
      m_built_rows = rows;
      m_built_cols = cols;
    }
    int* offsets = Offsets();
    size_t bytes_max = 0;
    size_t bytes_sum = 0;
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cub::DeviceSegmentedReduce::Reduce(
        nullptr, bytes_max, x, m_rowmax.Get(), rows, offsets, offsets + 1, ::cuda::maximum<>(),
        softmax_detail::kNegInf, 0));
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cub::DeviceSegmentedReduce::Reduce(
        nullptr, bytes_sum, m_expbuf.Get(), m_rowsum.Get(), rows, offsets, offsets + 1,
        ::cuda::std::plus<>(), 0.f, 0));
    const size_t bytes = std::max(bytes_max, bytes_sum);
    if (m_temp.Bytes() < bytes) {
      m_temp.Alloc((bytes + sizeof(float) - 1) / sizeof(float));
    }
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cub::DeviceSegmentedReduce::Reduce(
        m_temp.Get(), bytes_max, x, m_rowmax.Get(), rows, offsets, offsets + 1, ::cuda::maximum<>(),
        softmax_detail::kNegInf, 0));
    softmax_cub_exp<<<unsigned((n + 255) / 256), 256>>>(x, m_rowmax.Get(), m_expbuf.Get(), n, cols);
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cub::DeviceSegmentedReduce::Reduce(
        m_temp.Get(), bytes_sum, m_expbuf.Get(), m_rowsum.Get(), rows, offsets, offsets + 1,
        ::cuda::std::plus<>(), 0.f, 0));
    softmax_cub_div<<<unsigned((n + 255) / 256), 256>>>(m_expbuf.Get(), m_rowsum.Get(), y, n, cols);
  }

 private:
  CubSoftmax() = default;

  int* Offsets() { return reinterpret_cast<int*>(m_offsets.Get()); }

  std::mutex m_mutex;
  DeviceBuffer m_expbuf;
  DeviceBuffer m_rowmax;
  DeviceBuffer m_rowsum;
  DeviceBuffer m_offsets;
  DeviceBuffer m_temp;
  int m_rows = 0;
  int m_built_rows = -1;
  long long m_built_cols = -1;
};

}  // namespace

void LaunchCubSoftmax(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  CubSoftmax::Instance().Run(x, y, rows, cols);
}
#endif

namespace {

__global__ void softmax_copy4(const float4* __restrict__ x, float4* __restrict__ y, long long n4,
                              long long n) {
  const long long stride = gridDim.x * static_cast<long long>(blockDim.x);
  long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  for (; i + 3 * stride < n4; i += 4 * stride) {
    const float4 a = x[i], b = x[i + stride], c = x[i + 2 * stride], d = x[i + 3 * stride];
    y[i] = a;
    y[i + stride] = b;
    y[i + 2 * stride] = c;
    y[i + 3 * stride] = d;
  }
  for (; i < n4; i += stride) {
    y[i] = x[i];
  }
  if (blockIdx.x == 0 && threadIdx.x < 3) {
    const long long j = n4 * 4 + threadIdx.x;
    if (j < n) {
      reinterpret_cast<float*>(y)[j] = reinterpret_cast<const float*>(x)[j];
    }
  }
}

__global__ void softmax_copy_scalar(const float* __restrict__ x, float* __restrict__ y, long long n) {
  const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (i < n) {
    y[i] = x[i];
  }
}

}  // namespace

void LaunchCopy4(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  const long long n = static_cast<long long>(rows) * cols;
  if (!softmax_detail::Aligned16(x) || !softmax_detail::Aligned16(y)) {
    softmax_copy_scalar<<<unsigned((n + 255) / 256), 256>>>(x, y, n);
    return;
  }
  const long long n4 = n / 4;
  const unsigned blocks = unsigned(std::min<long long>((n4 / 4 + 255) / 256 + 1, 144));
  softmax_copy4<<<blocks, 256>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(y), n4, n);
}
