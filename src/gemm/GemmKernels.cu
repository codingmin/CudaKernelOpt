#include "gemm/GemmKernels.h"

#include <cuda_runtime.h>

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

void LaunchG0Naive(const float* a, const float* b, float* c, int m, int n, int k) {
  g0_naive<<<dim3((n + kTileCols - 1) / kTileCols, (m + kTileRows - 1) / kTileRows),
             dim3(kTileCols, kTileRows)>>>(a, b, c, m, n, k);
}

void LaunchG1Smem(const float* a, const float* b, float* c, int m, int n, int k) {
  g1_smem<<<dim3((n + kG1Bn - 1) / kG1Bn, (m + kG1Bm - 1) / kG1Bm), dim3(16, 16)>>>(a, b, c, m, n,
                                                                                    k);
}
