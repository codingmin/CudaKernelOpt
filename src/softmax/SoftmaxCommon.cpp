#include "softmax/SoftmaxCommon.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "softmax/SoftmaxKernels.h"

namespace {

constexpr unsigned kSeedX = 42;
constexpr double kAtol = 1e-7;
constexpr double kRtol = 1e-5;

}  // namespace

std::vector<SoftmaxShape> SoftmaxShapes() {
  return {
      {"llm_hidden_4096x4096", 4096, 4096},
      {"llm_vocab_1x128256", 1, 128256},
      {"llm_vocab_8x128256", 8, 128256},
      {"llm_vocab_512x128256", 512, 128256},
      {"cnn_cls_16x1000", 16, 1000},
      {"cnn_nchw_16x64x56x56", 16 * 64 * 56 * 56, 64},
      {"cnn_nchw_16x128x28x28", 16 * 128 * 28 * 28, 128},
      {"attn_1x8x2048x2048", 8 * 2048, 2048},
      {"gen_1024x1024", 1024, 1024},
  };
}

std::vector<double> SoftmaxCpuRef(int rows, int cols, const std::vector<float>& x) {
  std::vector<double> y(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    const float* row = x.data() + static_cast<size_t>(r) * cols;
    double* out = y.data() + static_cast<size_t>(r) * cols;
    double m = row[0];
    for (int c = 1; c < cols; ++c) {
      m = std::fmax(m, row[c]);
    }
    double s = 0.0;
    for (int c = 0; c < cols; ++c) {
      out[c] = std::exp(static_cast<double>(row[c]) - m);
      s += out[c];
    }
    for (int c = 0; c < cols; ++c) {
      out[c] /= s;
    }
  }
  return y;
}

void SoftmaxCase::Init(int rows, int cols) {
  if (m_rows != 0 || m_cols != 0) {
    throw std::logic_error("SoftmaxCase::Init: already initialized, call Destroy first");
  }
  if (rows <= 0 || cols <= 0) {
    throw std::invalid_argument("SoftmaxCase::Init: rows and cols must be positive");
  }
  const size_t n = static_cast<size_t>(rows) * cols;
  m_x.Alloc(n);
  m_y.Alloc(n);
  m_ref.Alloc(n);
  std::vector<float> host(n);
  FillRandom(host, kSeedX);
  m_x.Upload(host);
  std::vector<double> ref = SoftmaxCpuRef(rows, cols, host);
  std::vector<float> ref_f(n);
  for (size_t i = 0; i < n; ++i) {
    ref_f[i] = static_cast<float>(ref[i]);
  }
  m_ref.Upload(ref_f);
  m_rows = rows;
  m_cols = cols;
}

void SoftmaxCase::Destroy() noexcept {
  m_x.Alloc(0);
  m_y.Alloc(0);
  m_ref.Alloc(0);
  m_rows = 0;
  m_cols = 0;
  m_rel_err = 0;
}

void SoftmaxCase::ClearOutput() const {
  m_y.FillNan();
}

std::vector<OpMetric> SoftmaxCase::Metric() const {
  const double bytes = static_cast<double>(m_rows) * m_cols * 8.0;
  return {{"GB/s", bytes / 1e6}};
}

bool SoftmaxCase::Verify(const char* name, double tol) {
  std::vector<float> out = m_y.Download();
  std::vector<float> ref = m_ref.Download();
  double max_err = 0;
  size_t first_bad = out.size();
  size_t mismatches = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    const double diff = std::fabs(static_cast<double>(out[i]) - ref[i]);
    const double err = std::isnan(diff) ? HUGE_VAL : diff / (kAtol * tol + kRtol * tol * std::fabs(ref[i]));
    if (!(err <= 1.0)) {
      if (first_bad == out.size()) {
        first_bad = i;
      }
      ++mismatches;
    }
    max_err = std::fmax(max_err, err);
  }
  m_rel_err = max_err;
  if (mismatches > 0) {
    fprintf(stderr, "%s: %zu mismatches, first at %zu (got %g want %g)\n", name, mismatches, first_bad,
            out[first_bad], ref[first_bad]);
    return false;
  }
  return true;
}

std::vector<OpKernelDef> SoftmaxCase::Kernels() const {
  return {
      {"softmax_v0_naive", [this] { LaunchSoftmaxV0Naive(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v1_smem", [this] { LaunchSoftmaxV1Smem(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v2_reg_float4", [this] { LaunchSoftmaxV2RegFloat4(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v3_online", [this] { LaunchSoftmaxV3Online(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v4_warp", [this] { LaunchSoftmaxV4Warp(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v5_fastexp", [this] { LaunchSoftmaxV5Fastexp(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 10},
      {"softmax_v6_split", [this] { LaunchSoftmaxV6Split(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v7_warp_float4", [this] { LaunchSoftmaxV7WarpFloat4(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v8_split2", [this] { LaunchSoftmaxV8Split2(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v9_reg16", [this] { LaunchSoftmaxV9Reg16(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v10_l2tile", [this] { LaunchSoftmaxV10L2tile(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v11_tile_fused", [this] { LaunchSoftmaxV11TileFused(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v12_reg_scalar", [this] { LaunchSoftmaxV12RegScalar(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v13_warp_multi", [this] { LaunchSoftmaxV13WarpMulti(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v14_warp_interleave", [this] { LaunchSoftmaxV14WarpInterleave(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v15_warp_exact", [this] { LaunchSoftmaxV15WarpExact(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_v16_reg_interleave", [this] { LaunchSoftmaxV16RegInterleave(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
      {"softmax_opt1", [this] { LaunchSoftmaxOpt1(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1},
#ifdef CUDAKERNELOPTEXERCISE_HAS_CUDNN
      {"cudnn", [this] { LaunchCudnnSoftmax(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1, true},
#endif
#ifdef CUDAKERNELOPTEXERCISE_HAS_CUB
      {"cub", [this] { LaunchCubSoftmax(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1, true},
#endif
      {"copy", [this] { LaunchCopy4(m_x.Get(), m_y.Get(), m_rows, m_cols); }, 1, true, false},
  };
}
