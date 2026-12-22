#include "relu/ReluCommon.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "relu/ReluKernels.h"

namespace {

constexpr unsigned kSeedX = 5;
constexpr double kRefMaxFloor = 1e-9;

}

std::vector<ReluShape> ReluShapes() {
  return {
      {"llm_1x4096", 4096},
      {"llm_8x4096", 8L * 4096},
      {"cnn_1x64x56x56", 64L * 56 * 56},
      {"cnn_1x256x56x56", 256L * 56 * 56},
      {"cnn_16x256x56x56", 16L * 256 * 56 * 56},
      {"llm_4096x4096", 4096L * 4096},
      {"gen_16M", 1L << 24},
      {"gen_64M", 1L << 26},
  };
}

void ReluCase::Init(int n) {
  if (m_n != 0) {
    throw std::logic_error("ReluCase::Init: already initialized, call Destroy first");
  }
  if (n <= 0) {
    throw std::invalid_argument("ReluCase::Init: n must be positive");
  }
  m_x.Alloc(n);
  m_y.Alloc(n);
  m_ref.Alloc(n);
  std::vector<float> host(static_cast<size_t>(n));
  FillRandom(host, kSeedX);
  m_x.Upload(host);
  for (float& value : host) {
    value = value > 0.f ? value : 0.f;
  }
  m_ref.Upload(host);
  m_n = n;
}

void ReluCase::Destroy() noexcept {
  m_x.Alloc(0);
  m_y.Alloc(0);
  m_ref.Alloc(0);
  m_n = 0;
  m_rel_err = 0;
}

void ReluCase::ClearOutput() const {
  m_y.FillNan();
}

std::vector<OpMetric> ReluCase::Metric() const {
  return {{"GB/s", static_cast<double>(m_n) * 8.0 / 1e6}};
}

bool ReluCase::Verify(const char* name, double tol) {
  std::vector<float> out = m_y.Download();
  std::vector<float> ref = m_ref.Download();
  double max_err = 0;
  double ref_max = kRefMaxFloor;
  size_t first_bad = out.size();
  size_t mismatches = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    double diff = std::fabs(static_cast<double>(out[i]) - ref[i]);
    if (std::isnan(diff)) {
      diff = HUGE_VAL;
    }
    if (diff != 0) {
      if (first_bad == out.size()) {
        first_bad = i;
      }
      ++mismatches;
    }
    max_err = std::fmax(max_err, diff);
    ref_max = std::fmax(ref_max, std::fabs(ref[i]));
  }
  m_rel_err = max_err / ref_max;
  if (!(m_rel_err <= tol)) {
    fprintf(stderr, "%s: %zu mismatches, first at %zu (got %g want %g)\n", name, mismatches,
            first_bad, out[first_bad], ref[first_bad]);
    return false;
  }
  return true;
}

std::vector<OpKernelDef> ReluCase::Kernels() const {
  return {
      {"relu_v0_naive", [this] { LaunchReluV0Naive(m_x.Get(), m_y.Get(), m_n); }, 0},
      {"relu_v1_fmaxf", [this] { LaunchReluV1Fmaxf(m_x.Get(), m_y.Get(), m_n); }, 0},
      {"relu_v2_float4", [this] { LaunchReluV2Float4(m_x.Get(), m_y.Get(), m_n); }, 0},
      {"relu_v3_gridstride", [this] { LaunchReluV3Gridstride(m_x.Get(), m_y.Get(), m_n); }, 0},
      {"relu_v4_ilp4", [this] { LaunchReluV4Ilp4(m_x.Get(), m_y.Get(), m_n); }, 0},
      {"relu_v5_streaming", [this] { LaunchReluV5Streaming(m_x.Get(), m_y.Get(), m_n); }, 0},
      {"relu_opt1", [this] { LaunchReluOpt1(m_x.Get(), m_y.Get(), m_n); }, 0},
#ifdef CUDAKERNELOPTEXERCISE_HAS_CUDNN
      {"cudnn", [this] { LaunchCudnnRelu(m_x.Get(), m_y.Get(), m_n); }, 0, true},
#endif
#ifdef CUDAKERNELOPTEXERCISE_HAS_CUB
      {"thrust", [this] { LaunchThrustRelu(m_x.Get(), m_y.Get(), m_n); }, 0, true},
      {"cub", [this] { LaunchCubRelu(m_x.Get(), m_y.Get(), m_n); }, 0, true},
#endif
      {"copy", [this] { LaunchCopy4(m_x.Get(), m_y.Get(), m_n); }, 0, true, false},
      {"memcpy", [this] { LaunchMemcpy(m_x.Get(), m_y.Get(), m_n); }, 0, true, false},
  };
}
