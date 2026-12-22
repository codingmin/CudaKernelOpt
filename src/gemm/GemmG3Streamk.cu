#include "gemm/GemmKernels.h"

#include <cuda_runtime.h>

#include "common/CudaCheck.h"
#include "gemm/GemmCpAsync.cuh"

namespace {

constexpr int kG3Bm = 128;
constexpr int kG3Bn = 128;
constexpr int kG3Bk = 16;
constexpr int kG3Tm = 8;
constexpr int kG3Tn = 8;
constexpr int kG3Stages = 3;
constexpr int kG3Threads = 256;

struct alignas(16) G3Stage {
  float a[kG3Bm][kG3Bk];
  float b[kG3Bk][kG3Bn];
};

struct alignas(16) G3Smem {
  G3Stage stage[kG3Stages];
};

__device__ void G3Issue(G3Stage& stage, const float* a, const float* b, int row0, int col0, int k0,
                        int n, int k) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int ar = tid >> 2;
  const int ak = (tid & 3) * 4;
  const int bk = tid >> 5;
  const int bc = (tid & 31) * 4;
  CpAsync16(&stage.a[ar][ak], &a[(row0 + ar) * k + k0 + ak]);
  CpAsync16(&stage.a[ar + 64][ak], &a[(row0 + ar + 64) * k + k0 + ak]);
  CpAsync16(&stage.b[bk][bc], &b[(k0 + bk) * n + col0 + bc]);
  CpAsync16(&stage.b[bk + 8][bc], &b[(k0 + bk + 8) * n + col0 + bc]);
}

__device__ void G3StageSync(G3Stage& stage, const float* a, const float* b, int row0, int col0,
                            int k0, int m, int n, int k) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  for (int idx = tid; idx < kG3Bm * kG3Bk; idx += kG3Threads) {
    const int r = idx / kG3Bk;
    const int kk = idx % kG3Bk;
    stage.a[r][kk] = row0 + r < m && k0 + kk < k ? a[(row0 + r) * k + k0 + kk] : 0.f;
  }
  for (int idx = tid; idx < kG3Bk * kG3Bn; idx += kG3Threads) {
    const int kk = idx / kG3Bn;
    const int cc = idx % kG3Bn;
    stage.b[kk][cc] = k0 + kk < k && col0 + cc < n ? b[(k0 + kk) * n + col0 + cc] : 0.f;
  }
}

__device__ void G3Compute(const G3Stage& stage, float* acc) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int chunk = blockDim.x * 4;
#pragma unroll
  for (int kk = 0; kk < kG3Bk; ++kk) {
    float af[kG3Tm];
#pragma unroll
    for (int i = 0; i < kG3Tm; ++i) {
      af[i] = stage.a[ty * kG3Tm + i][kk];
    }
#pragma unroll
    for (int q = 0; q < kG3Tn / 4; ++q) {
      const float4 bf = *reinterpret_cast<const float4*>(&stage.b[kk][q * chunk + tx * 4]);
#pragma unroll
      for (int i = 0; i < kG3Tm; ++i) {
        acc[i * kG3Tn + q * 4] += af[i] * bf.x;
        acc[i * kG3Tn + q * 4 + 1] += af[i] * bf.y;
        acc[i * kG3Tn + q * 4 + 2] += af[i] * bf.z;
        acc[i * kG3Tn + q * 4 + 3] += af[i] * bf.w;
      }
    }
  }
}

__device__ void G3RunTile(G3Smem& smem, const float* a, const float* b, int row0, int col0, int j0,
                          int j1, int m, int n, int k, float* acc) {
  const bool fast = row0 + kG3Bm <= m && col0 + kG3Bn <= n && n % 4 == 0;
  const int full = k / kG3Bk;
  const int jf = !fast ? j0 : (j1 < full ? j1 : full);
#if __CUDA_ARCH__ >= 800
  const int steps = jf - j0;
  if (steps > 0) {
    int issued = 0;
    for (; issued < kG3Stages - 1 && issued < steps; ++issued) {
      G3Issue(smem.stage[issued], a, b, row0, col0, (j0 + issued) * kG3Bk, n, k);
      CpAsyncCommit();
    }
    int next = issued;
    int cur = 0;
    for (int j = 0; j < steps; ++j) {
      if (issued < steps) {
        G3Issue(smem.stage[next], a, b, row0, col0, (j0 + issued) * kG3Bk, n, k);
        CpAsyncCommit();
        ++issued;
        if (++next == kG3Stages) {
          next = 0;
        }
        CpAsyncWait<kG3Stages - 1>();
      } else {
        CpAsyncWait<0>();
      }
      __syncthreads();
      G3Compute(smem.stage[cur], acc);
      __syncthreads();
      if (++cur == kG3Stages) {
        cur = 0;
      }
    }
  }
#endif
  for (int j = jf; j < j1; ++j) {
    G3StageSync(smem.stage[0], a, b, row0, col0, j * kG3Bk, m, n, k);
    __syncthreads();
    G3Compute(smem.stage[0], acc);
    __syncthreads();
  }
}

__device__ void G3Store(const float* acc, float* c, int row0, int col0, int m, int n) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int chunk = blockDim.x * 4;
#pragma unroll
  for (int i = 0; i < kG3Tm; ++i) {
    const int row = row0 + ty * kG3Tm + i;
    if (row >= m) {
      break;
    }
#pragma unroll
    for (int q = 0; q < kG3Tn / 4; ++q) {
      const int col = col0 + q * chunk + tx * 4;
      if (n % 4 == 0 && col + 4 <= n) {
        *reinterpret_cast<float4*>(&c[row * n + col]) =
            make_float4(acc[i * kG3Tn + q * 4], acc[i * kG3Tn + q * 4 + 1],
                        acc[i * kG3Tn + q * 4 + 2], acc[i * kG3Tn + q * 4 + 3]);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (col + j < n) {
            c[row * n + col + j] = acc[i * kG3Tn + q * 4 + j];
          }
        }
      }
    }
  }
}

__device__ void G3StorePartial(const float* acc, float* part) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int chunk = blockDim.x * 4;
#pragma unroll
  for (int i = 0; i < kG3Tm; ++i) {
#pragma unroll
    for (int q = 0; q < kG3Tn / 4; ++q) {
      const int idx = (ty * kG3Tm + i) * kG3Bn + q * chunk + tx * 4;
      *reinterpret_cast<float4*>(part + idx) =
          make_float4(acc[i * kG3Tn + q * 4], acc[i * kG3Tn + q * 4 + 1],
                      acc[i * kG3Tn + q * 4 + 2], acc[i * kG3Tn + q * 4 + 3]);
    }
  }
}

__device__ void G3AccumulatePartial(float* acc, const float* part) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int chunk = blockDim.x * 4;
#pragma unroll
  for (int i = 0; i < kG3Tm; ++i) {
#pragma unroll
    for (int q = 0; q < kG3Tn / 4; ++q) {
      const int idx = (ty * kG3Tm + i) * kG3Bn + q * chunk + tx * 4;
      const float4 p = __ldcg(reinterpret_cast<const float4*>(part + idx));
      acc[i * kG3Tn + q * 4] += p.x;
      acc[i * kG3Tn + q * 4 + 1] += p.y;
      acc[i * kG3Tn + q * 4 + 2] += p.z;
      acc[i * kG3Tn + q * 4 + 3] += p.w;
    }
  }
}

__global__ void g3_streamk(const float* __restrict__ a, const float* __restrict__ b,
                           float* __restrict__ c, int m, int n, int k, float* __restrict__ partials,
                           int* flags, int epoch, int tiles_x, int tiles_y, int ksteps) {
  __shared__ G3Smem smem;
  const int tiles = tiles_x * tiles_y;
  const long long units = static_cast<long long>(tiles) * ksteps;
  const int start = static_cast<int>(static_cast<long long>(blockIdx.x) * units / gridDim.x);
  const int end = static_cast<int>(static_cast<long long>(blockIdx.x + 1) * units / gridDim.x);
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;

  for (int u = start; u < end;) {
    const int t = u / ksteps;
    const int j0 = u - t * ksteps;
    int j1 = j0 + (end - u);
    if (j1 > ksteps) {
      j1 = ksteps;
    }
    const int row0 = (t / tiles_x) * kG3Bm;
    const int col0 = (t % tiles_x) * kG3Bn;
    float acc[kG3Tm * kG3Tn] = {};
    G3RunTile(smem, a, b, row0, col0, j0, j1, m, n, k, acc);

    float* part = partials + static_cast<size_t>(t) * kG3Bm * kG3Bn;
    if (j0 > 0) {
      G3StorePartial(acc, part);
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicExch(&flags[t], epoch);
      }
    } else {
      if (j1 < ksteps) {
        if (tid == 0) {
          while (atomicAdd(&flags[t], 0) != epoch) {
          }
        }
        __syncthreads();
        G3AccumulatePartial(acc, part);
      }
      G3Store(acc, c, row0, col0, m, n);
    }
    u = t * ksteps + j1;
  }
}

int GpuSmCount() {
  static const int count = [] {
    int device = 0;
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetDevice(&device));
    int value = 0;
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(
        cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
    return value;
  }();
  return count;
}

struct G3Workspace {
  float* partials = nullptr;
  int* flags = nullptr;
  int capacity = 0;
  int epoch = 0;
};

}

void LaunchG3Streamk(const float* a, const float* b, float* c, int m, int n, int k) {
  const int blocks = GpuSmCount();
  const int tiles_x = (n + kG3Bn - 1) / kG3Bn;
  const int tiles_y = (m + kG3Bm - 1) / kG3Bm;
  const int ksteps = (k + kG3Bk - 1) / kG3Bk;
  const int tiles = tiles_x * tiles_y;
  if (tiles < blocks) {
    LaunchG2Dbuf(a, b, c, m, n, k);
    return;
  }

  static G3Workspace ws;
  if (tiles > ws.capacity) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaFree(ws.partials));
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaFree(ws.flags));
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(
        cudaMalloc(&ws.partials, static_cast<size_t>(tiles) * kG3Bm * kG3Bn * sizeof(float)));
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMalloc(&ws.flags, tiles * sizeof(int)));
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(ws.flags, 0, tiles * sizeof(int)));
    ws.capacity = tiles;
  }
  ++ws.epoch;
  g3_streamk<<<blocks, dim3(16, 16)>>>(a, b, c, m, n, k, ws.partials, ws.flags, ws.epoch, tiles_x,
                                       tiles_y, ksteps);
}