#include "gemm/GemmKernels.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kTileCols = 32;
constexpr int kTileRows = 8;

constexpr int kG1Bm = 128;
constexpr int kG1Bn = 128;
constexpr int kG1Bk = 8;
constexpr int kG1Tm = 8;
constexpr int kG1Tn = 8;

struct alignas(16) G1Smem {
  float a[kG1Bm][kG1Bk];
  float b[kG1Bk][kG1Bn];
};

constexpr int kG2Bm = 128;
constexpr int kG2Bn = 128;
constexpr int kG2Bk = 8;
constexpr int kG2Tm = 8;
constexpr int kG2Tn = 8;

struct alignas(16) G2Stage {
  float a[kG2Bm][kG2Bk];
  float b[kG2Bk][kG2Bn];
};

struct alignas(16) G2Smem {
  G2Stage stage[2];
};

struct G2Index {
  int ar;
  int ak;
  int bk;
  int bc;
};

__device__ G2Index G2ThreadIndex() {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  return {tid >> 1, (tid & 1) * 4, tid >> 5, (tid & 31) * 4};
}

__device__ void CpAsync16(void* smem, const void* gmem) {
  const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem) : "memory");
}

__device__ void CpAsyncCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ void CpAsyncWait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ void G2Issue(G2Stage& stage, const float* a, const float* b, int row0, int col0, int k0,
                        int n, int k) {
  const G2Index idx = G2ThreadIndex();
  CpAsync16(&stage.a[idx.ar][idx.ak], &a[(row0 + idx.ar) * k + k0 + idx.ak]);
  CpAsync16(&stage.b[idx.bk][idx.bc], &b[(k0 + idx.bk) * n + col0 + idx.bc]);
}

__device__ void G2StageSync(G2Stage& stage, const float* a, const float* b, int row0, int col0,
                            int k0, int m, int n, int k) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int threads = blockDim.x * blockDim.y;
  for (int idx = tid; idx < kG2Bm * kG2Bk; idx += threads) {
    const int r = idx / kG2Bk;
    const int kk = idx % kG2Bk;
    stage.a[r][kk] = row0 + r < m && k0 + kk < k ? a[(row0 + r) * k + k0 + kk] : 0.f;
  }
  for (int idx = tid; idx < kG2Bk * kG2Bn; idx += threads) {
    const int kk = idx / kG2Bn;
    const int cc = idx % kG2Bn;
    stage.b[kk][cc] = k0 + kk < k && col0 + cc < n ? b[(k0 + kk) * n + col0 + cc] : 0.f;
  }
}

__device__ void G2Compute(const G2Stage& stage, float* acc) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int chunk = blockDim.x * 4;
#pragma unroll
  for (int kk = 0; kk < kG2Bk; ++kk) {
    float af[kG2Tm];
#pragma unroll
    for (int i = 0; i < kG2Tm; ++i) {
      af[i] = stage.a[ty * kG2Tm + i][kk];
    }
#pragma unroll
    for (int q = 0; q < kG2Tn / 4; ++q) {
      const float4 bf = *reinterpret_cast<const float4*>(&stage.b[kk][q * chunk + tx * 4]);
#pragma unroll
      for (int i = 0; i < kG2Tm; ++i) {
        acc[i * kG2Tn + q * 4] += af[i] * bf.x;
        acc[i * kG2Tn + q * 4 + 1] += af[i] * bf.y;
        acc[i * kG2Tn + q * 4 + 2] += af[i] * bf.z;
        acc[i * kG2Tn + q * 4 + 3] += af[i] * bf.w;
      }
    }
  }
}

__device__ void G2Store(const float* acc, float* c, int row0, int col0, int m, int n) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int chunk = blockDim.x * 4;
#pragma unroll
  for (int i = 0; i < kG2Tm; ++i) {
    const int row = row0 + ty * kG2Tm + i;
    if (row >= m) {
      break;
    }
#pragma unroll
    for (int q = 0; q < kG2Tn / 4; ++q) {
      const int col = col0 + q * chunk + tx * 4;
      if (n % 4 == 0 && col + 4 <= n) {
        *reinterpret_cast<float4*>(&c[row * n + col]) =
            make_float4(acc[i * kG2Tn + q * 4], acc[i * kG2Tn + q * 4 + 1],
                        acc[i * kG2Tn + q * 4 + 2], acc[i * kG2Tn + q * 4 + 3]);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (col + j < n) {
            c[row * n + col + j] = acc[i * kG2Tn + q * 4 + j];
          }
        }
      }
    }
  }
}

}

__global__ void g0_naive(const float* __restrict__ a, const float* __restrict__ b,
                         float* __restrict__ c, int m, int n, int k) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) {
    return;
  }
  float acc = 0.f;
  for (int i = 0; i < k; ++i) {
    acc += a[row * k + i] * b[i * n + col];
  }
  c[row * n + col] = acc;
}

__global__ void g1_smem(const float* __restrict__ a, const float* __restrict__ b,
                        float* __restrict__ c, int m, int n, int k) {
  __shared__ G1Smem smem;
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * blockDim.x + tx;
  const int row0 = blockIdx.y * kG1Bm;
  const int col0 = blockIdx.x * kG1Bn;
  const bool fast = row0 + kG1Bm <= m && col0 + kG1Bn <= n && k % kG1Bk == 0 && n % 4 == 0;
  const int threads = blockDim.x * blockDim.y;

  float acc[kG1Tm][kG1Tn] = {};

  for (int k0 = 0; k0 < k; k0 += kG1Bk) {
    if (fast) {
      const int ar = tid >> 1;
      const int ak = (tid & 1) * 4;
      *reinterpret_cast<float4*>(&smem.a[ar][ak]) =
          *reinterpret_cast<const float4*>(&a[(row0 + ar) * k + k0 + ak]);
      const int bk = tid >> 5;
      const int bc = (tid & 31) * 4;
      *reinterpret_cast<float4*>(&smem.b[bk][bc]) =
          *reinterpret_cast<const float4*>(&b[(k0 + bk) * n + col0 + bc]);
    } else {
      for (int idx = tid; idx < kG1Bm * kG1Bk; idx += threads) {
        const int r = idx / kG1Bk;
        const int kk = idx % kG1Bk;
        smem.a[r][kk] = row0 + r < m && k0 + kk < k ? a[(row0 + r) * k + k0 + kk] : 0.f;
      }
      for (int idx = tid; idx < kG1Bk * kG1Bn; idx += threads) {
        const int kk = idx / kG1Bn;
        const int cc = idx % kG1Bn;
        smem.b[kk][cc] = k0 + kk < k && col0 + cc < n ? b[(k0 + kk) * n + col0 + cc] : 0.f;
      }
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < kG1Bk; ++kk) {
      float af[kG1Tm];
#pragma unroll
      for (int i = 0; i < kG1Tm; ++i) {
        af[i] = smem.a[ty * kG1Tm + i][kk];
      }
      const float4 b0 = *reinterpret_cast<const float4*>(&smem.b[kk][tx * kG1Tn]);
      const float4 b1 = *reinterpret_cast<const float4*>(&smem.b[kk][tx * kG1Tn + 4]);
      const float bf[kG1Tn] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < kG1Tm; ++i) {
#pragma unroll
        for (int j = 0; j < kG1Tn; ++j) {
          acc[i][j] += af[i] * bf[j];
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kG1Tm; ++i) {
    const int row = row0 + ty * kG1Tm + i;
    if (row >= m) {
      break;
    }
#pragma unroll
    for (int q = 0; q < kG1Tn / 4; ++q) {
      const int col = col0 + tx * kG1Tn + q * 4;
      if (n % 4 == 0 && col + 4 <= n) {
        *reinterpret_cast<float4*>(&c[row * n + col]) =
            make_float4(acc[i][q * 4], acc[i][q * 4 + 1], acc[i][q * 4 + 2], acc[i][q * 4 + 3]);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (col + j < n) {
            c[row * n + col + j] = acc[i][q * 4 + j];
          }
        }
      }
    }
  }
}

__global__ void g2_dbuf(const float* __restrict__ a, const float* __restrict__ b,
                        float* __restrict__ c, int m, int n, int k) {
  __shared__ G2Smem smem;
  const int row0 = blockIdx.y * kG2Bm;
  const int col0 = blockIdx.x * kG2Bn;
  const bool fast = row0 + kG2Bm <= m && col0 + kG2Bn <= n && k % kG2Bk == 0 && n % 4 == 0;
  float acc[kG2Tm * kG2Tn] = {};

#if __CUDA_ARCH__ >= 800
  if (fast) {
    G2Issue(smem.stage[0], a, b, row0, col0, 0, n, k);
    CpAsyncCommit();
    int buf = 0;
    for (int k0 = 0;; k0 += kG2Bk, buf ^= 1) {
      const bool has_next = k0 + kG2Bk < k;
      if (has_next) {
        G2Issue(smem.stage[buf ^ 1], a, b, row0, col0, k0 + kG2Bk, n, k);
        CpAsyncCommit();
        CpAsyncWait<1>();
      } else {
        CpAsyncWait<0>();
      }
      __syncthreads();
      G2Compute(smem.stage[buf], acc);
      __syncthreads();
      if (!has_next) {
        break;
      }
    }
  } else
#endif
  {
    for (int k0 = 0; k0 < k; k0 += kG2Bk) {
      G2StageSync(smem.stage[0], a, b, row0, col0, k0, m, n, k);
      __syncthreads();
      G2Compute(smem.stage[0], acc);
      __syncthreads();
    }
  }
  G2Store(acc, c, row0, col0, m, n);
}

void LaunchG0Naive(const float* a, const float* b, float* c, int m, int n, int k) {
  g0_naive<<<dim3((n + kTileCols - 1) / kTileCols, (m + kTileRows - 1) / kTileRows),
             dim3(kTileCols, kTileRows)>>>(a, b, c, m, n, k);
}

void LaunchG1Smem(const float* a, const float* b, float* c, int m, int n, int k) {
  g1_smem<<<dim3((n + kG1Bn - 1) / kG1Bn, (m + kG1Bm - 1) / kG1Bm), dim3(16, 16)>>>(a, b, c, m, n,
                                                                                    k);
}

void LaunchG2Dbuf(const float* a, const float* b, float* c, int m, int n, int k) {
  g2_dbuf<<<dim3((n + kG2Bn - 1) / kG2Bn, (m + kG2Bm - 1) / kG2Bm), dim3(16, 16)>>>(a, b, c, m, n,
                                                                                    k);
}
