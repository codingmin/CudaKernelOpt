#include "softmax/SoftmaxKernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "GpuTest.h"
#include "common/Bench.h"
#include "common/CudaCheck.h"
#include "common/DeviceBuffer.h"
#include "softmax/SoftmaxCommon.h"

namespace {

using LaunchFn = void (*)(const float*, float*, int, int);

struct Kernel {
  const char* name;
  LaunchFn launch;
  double tol;
};

struct Shape {
  int rows;
  int cols;
  const char* name;
};

enum class Pattern { kRandom, kShifted, kConstant, kWideRange };
enum class Mode { kBasic, kInplace, kUnaligned };

struct Case {
  Kernel kernel;
  Shape shape;
  Pattern pattern;
  Mode mode;
};

constexpr Kernel kKernels[] = {
    {"softmax_v0_naive", LaunchSoftmaxV0Naive, 1},
    {"softmax_v1_smem", LaunchSoftmaxV1Smem, 1},
    {"softmax_v2_reg_float4", LaunchSoftmaxV2RegFloat4, 1},
    {"softmax_v3_online", LaunchSoftmaxV3Online, 1},
    {"softmax_v4_warp", LaunchSoftmaxV4Warp, 1},
    {"softmax_v5_fastexp", LaunchSoftmaxV5Fastexp, 10},
    {"softmax_v6_split", LaunchSoftmaxV6Split, 1},
    {"softmax_v7_warp_float4", LaunchSoftmaxV7WarpFloat4, 1},
    {"softmax_v8_split2", LaunchSoftmaxV8Split2, 1},
    {"softmax_v9_reg16", LaunchSoftmaxV9Reg16, 1},
    {"softmax_v10_l2tile", LaunchSoftmaxV10L2tile, 1},
    {"softmax_v11_tile_fused", LaunchSoftmaxV11TileFused, 1},
    {"softmax_v12_reg_scalar", LaunchSoftmaxV12RegScalar, 1},
    {"softmax_v13_warp_multi", LaunchSoftmaxV13WarpMulti, 1},
    {"softmax_v14_warp_interleave", LaunchSoftmaxV14WarpInterleave, 1},
    {"softmax_v15_warp_exact", LaunchSoftmaxV15WarpExact, 1},
    {"softmax_v16_reg_interleave", LaunchSoftmaxV16RegInterleave, 1},
    {"softmax_opt1", LaunchSoftmaxOpt1, 1},
};

constexpr int kCols[] = {
    1,    3,    4,    5,    7,    8,    17,    31,    32,    33,    63,    64,
    65,   127,  128,  129,  256,  257,  511,   512,   513,   768,   769,   1000,
    1024, 1025, 4097, 8191, 8192, 8193, 12288, 16384, 16385,
};
constexpr int kRows[] = {1, 3, 17};
constexpr Shape kExtraShapes[] = {{100000, 8, "R100000C8"}, {9, 7, "R9C7"}, {3, 128256, "R3C128256"}};
constexpr Pattern kPatterns[] = {Pattern::kRandom, Pattern::kShifted, Pattern::kConstant,
                                 Pattern::kWideRange};
constexpr Mode kModes[] = {Mode::kBasic, Mode::kInplace, Mode::kUnaligned};
constexpr double kAtol = 1e-7;
constexpr double kRtol = 1e-5;
constexpr float kSentinel = 7.f;

std::vector<float> MakePattern(int rows, int cols, Pattern pattern) {
  std::vector<float> x(static_cast<size_t>(rows) * cols);
  switch (pattern) {
    case Pattern::kRandom:
      FillRandom(x, 7);
      break;
    case Pattern::kShifted:
      FillRandom(x, 7);
      for (float& v : x) {
        v += 1000.f;
      }
      break;
    case Pattern::kConstant:
      std::fill(x.begin(), x.end(), 0.5f);
      break;
    case Pattern::kWideRange:
      FillRandom(x, 11);
      for (float& v : x) {
        v = v * 30.f - 30.f;
      }
      break;
  }
  return x;
}

std::vector<float> Download(const float* device, size_t count) {
  std::vector<float> host(count);
  if (count > 0) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(
        cudaMemcpy(host.data(), device, count * sizeof(float), cudaMemcpyDeviceToHost));
  }
  return host;
}

void ExpectClose(const std::vector<double>& ref, const std::vector<float>& got, double tol) {
  ASSERT_EQ(ref.size(), got.size());
  for (size_t i = 0; i < ref.size(); ++i) {
    ASSERT_FALSE(std::isnan(got[i])) << "NaN at " << i;
    const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
    ASSERT_LE(diff, tol * (kAtol + kRtol * std::fabs(ref[i])))
        << "mismatch at " << i << " got " << got[i] << " want " << ref[i];
  }
}

std::string ShapeName(int rows, int cols) {
  return "R" + std::to_string(rows) + "C" + std::to_string(cols);
}

std::vector<Shape> Shapes() {
  std::vector<Shape> shapes;
  for (int cols : kCols) {
    for (int rows : kRows) {
      shapes.push_back({rows, cols, ""});
    }
  }
  for (const Shape& shape : kExtraShapes) {
    shapes.push_back(shape);
  }
  return shapes;
}

std::vector<Case> Cases() {
  std::vector<Case> cases;
  for (const Kernel& kernel : kKernels) {
    for (const Shape& shape : Shapes()) {
      for (Pattern pattern : kPatterns) {
        for (Mode mode : kModes) {
          cases.push_back({kernel, shape, pattern, mode});
        }
      }
    }
  }
  return cases;
}

std::string CaseName(const ::testing::TestParamInfo<Case>& info) {
  const Case& test = info.param;
  const char* patterns[] = {"Random", "Shifted", "Constant", "WideRange"};
  const char* modes[] = {"Basic", "Inplace", "Unaligned"};
  return std::string(test.kernel.name) + "_" +
         (test.shape.name[0] != '\0' ? std::string(test.shape.name) : ShapeName(test.shape.rows, test.shape.cols)) +
         "_" + patterns[static_cast<int>(test.pattern)] + "_" + modes[static_cast<int>(test.mode)];
}

class SoftmaxLaunchTest : public GpuTest, public ::testing::WithParamInterface<Case> {};

}  // namespace

TEST_P(SoftmaxLaunchTest, MatchesCpuReferenceWithinTolerance) {
  const Case& test = GetParam();
  const int rows = test.shape.rows;
  const int cols = test.shape.cols;
  const size_t n = static_cast<size_t>(rows) * cols;
  std::vector<float> hx = MakePattern(rows, cols, test.pattern);
  std::vector<double> ref = SoftmaxCpuRef(rows, cols, hx);
  const int offset = test.mode == Mode::kUnaligned ? 1 : 0;
  std::vector<float> host_x(n + offset, kSentinel);
  for (size_t i = 0; i < n; ++i) {
    host_x[i + offset] = hx[i];
  }
  DeviceBuffer dx(host_x.size());
  DeviceBuffer dy(test.mode == Mode::kInplace ? 0 : n + 2);
  dx.Upload(host_x);
  if (test.mode == Mode::kInplace) {
    test.kernel.launch(dx.Get() + offset, dx.Get() + offset, rows, cols);
  } else {
    dy.FillNan();
    test.kernel.launch(dx.Get() + offset, dy.Get() + offset, rows, cols);
  }
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaDeviceSynchronize());
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
  const float* out = test.mode == Mode::kInplace ? dx.Get() : dy.Get();
  ExpectClose(ref, Download(out + offset, n), test.kernel.tol);
  if (test.mode != Mode::kInplace) {
    std::vector<float> whole = Download(out, n + 2);
    for (size_t i = 0; i < whole.size(); ++i) {
      if (i < static_cast<size_t>(offset) || i >= n + offset) {
        EXPECT_TRUE(std::isnan(whole[i])) << "element " << i << " written";
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(SoftmaxKernels, SoftmaxLaunchTest, ::testing::ValuesIn(Cases()), CaseName);

namespace {

class SoftmaxEmptySizeTest : public GpuTest, public ::testing::WithParamInterface<Kernel> {};

}  // namespace

TEST_P(SoftmaxEmptySizeTest, LeavesOutputUntouched) {
  DeviceBuffer dx(64);
  DeviceBuffer dy(64);
  std::vector<float> sentinel(64, kSentinel);
  dy.Upload(sentinel);
  GetParam().launch(dx.Get(), dy.Get(), 0, 5);
  GetParam().launch(dx.Get(), dy.Get(), -1, 5);
  GetParam().launch(dx.Get(), dy.Get(), 3, 0);
  GetParam().launch(dx.Get(), dy.Get(), 3, -2);
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaDeviceSynchronize());
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
  EXPECT_EQ(dy.Download(), sentinel);
}

INSTANTIATE_TEST_SUITE_P(SoftmaxKernels, SoftmaxEmptySizeTest, ::testing::ValuesIn(kKernels),
                         [](const ::testing::TestParamInfo<Kernel>& info) { return info.param.name; });

TEST_F(GpuTest, LibraryReferencesMatchCpuReferenceWithinTolerance) {
  std::vector<Kernel> refs;
#ifdef CUDAKERNELOPTEXERCISE_HAS_CUDNN
  refs.push_back({"cudnn", LaunchCudnnSoftmax, 1});
#endif
#ifdef CUDAKERNELOPTEXERCISE_HAS_CUB
  refs.push_back({"cub", LaunchCubSoftmax, 1});
#endif
  refs.push_back({"copy", LaunchCopy4, 0});
  if (refs.size() == 1) {
    GTEST_SKIP() << "no library reference built";
  }
  for (const Shape& shape : Shapes()) {
    const int rows = shape.rows;
    const int cols = shape.cols;
    std::vector<float> hx = MakePattern(rows, cols, Pattern::kRandom);
    DeviceBuffer dx(static_cast<size_t>(rows) * cols);
    DeviceBuffer dy(static_cast<size_t>(rows) * cols);
    dx.Upload(hx);
    for (const Kernel& ref : refs) {
      dy.FillNan();
      ref.launch(dx.Get(), dy.Get(), rows, cols);
      CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaDeviceSynchronize());
      CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
      std::vector<float> got = Download(dy.Get(), dx.Count());
      ASSERT_FALSE(got.empty());
      if (std::string(ref.name) == "copy") {
        EXPECT_EQ(got, hx) << ShapeName(rows, cols);
        continue;
      }
      std::vector<double> cpu = SoftmaxCpuRef(rows, cols, hx);
      ExpectClose(cpu, got, ref.tol);
    }
  }
}
