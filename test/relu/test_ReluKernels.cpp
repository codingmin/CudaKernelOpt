#include "relu/ReluKernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "GpuTest.h"
#include "common/CudaCheck.h"
#include "common/DeviceBuffer.h"

namespace {

using LaunchFn = void (*)(const float*, float*, int);

struct Kernel {
  const char* name;
  LaunchFn launch;
};

struct Shape {
  int n;
  const char* name;
};

enum class Pattern { kRandom, kSpecial };
enum class Mode { kBasic, kInplace, kUnaligned };

struct Case {
  Kernel kernel;
  Shape shape;
  Pattern pattern;
  Mode mode;
};

constexpr Kernel kKernels[] = {
    {"relu_v0_naive", LaunchReluV0Naive},
    {"relu_v1_fmaxf", LaunchReluV1Fmaxf},
    {"relu_v2_float4", LaunchReluV2Float4},
    {"relu_v3_gridstride", LaunchReluV3Gridstride},
    {"relu_v4_ilp4", LaunchReluV4Ilp4},
    {"relu_v5_streaming", LaunchReluV5Streaming},
    {"relu_opt1", LaunchReluOpt1},
};

constexpr Shape kShapes[] = {
    {1, "N1"},         {2, "N2"},         {3, "N3"},          {4, "N4"},
    {5, "N5"},         {6, "N6"},         {7, "N7"},          {8, "N8"},
    {9, "N9"},         {15, "N15"},       {16, "N16"},        {17, "N17"},
    {31, "N31"},       {32, "N32"},       {33, "N33"},        {63, "N63"},
    {64, "N64"},       {65, "N65"},       {255, "N255"},      {256, "N256"},
    {257, "N257"},     {1023, "N1023"},   {1024, "N1024"},    {1025, "N1025"},
    {4095, "N4095"},   {4096, "N4096"},   {4097, "N4097"},    {65535, "N65535"},
    {65536, "N65536"}, {65537, "N65537"}, {1 << 20, "N1M"},   {(1 << 20) + 3, "N1M3"},
    {3 * 65536 + 1, "N196K1"},
};

constexpr Pattern kPatterns[] = {Pattern::kRandom, Pattern::kSpecial};
constexpr Mode kModes[] = {Mode::kBasic, Mode::kInplace, Mode::kUnaligned};
constexpr float kSentinel = 7.f;

std::vector<float> MakePattern(int n, Pattern pattern) {
  std::vector<float> x(static_cast<size_t>(n));
  if (pattern == Pattern::kRandom) {
    FillRandom(x, 7);
    for (int i = 0; i < n; i += 7) {
      x[i] = 0.f;
    }
    for (int i = 3; i < n; i += 11) {
      x[i] = -0.0f;
    }
    return x;
  }
  const float specials[] = {-0.0f, 1e-38f,  -1e-38f, 3.4e38f, -3.4e38f, 1e-45f,
                            -1e-45f, 65504.f, -65504.f, 0.5f,   -0.5f};
  for (int i = 0; i < n; ++i) {
    x[i] = specials[i % 11];
  }
  return x;
}

std::vector<float> CpuRelu(const std::vector<float>& x) {
  std::vector<float> ref(x.size());
  for (size_t i = 0; i < x.size(); ++i) {
    ref[i] = x[i] > 0.f ? x[i] : 0.f;
  }
  return ref;
}

std::vector<float> Download(const float* device, size_t count) {
  std::vector<float> host(count);
  if (count > 0) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(
        cudaMemcpy(host.data(), device, count * sizeof(float), cudaMemcpyDeviceToHost));
  }
  return host;
}

void ExpectExact(const std::vector<float>& ref, const std::vector<float>& got) {
  ASSERT_EQ(ref.size(), got.size());
  for (size_t i = 0; i < ref.size(); ++i) {
    ASSERT_FALSE(std::isnan(got[i])) << "NaN at " << i;
    ASSERT_EQ(got[i], ref[i]) << "mismatch at " << i;
  }
}

std::vector<Case> Cases() {
  std::vector<Case> cases;
  for (const Kernel& kernel : kKernels) {
    for (const Shape& shape : kShapes) {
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
  std::string pattern = test.pattern == Pattern::kRandom ? "Random" : "Special";
  const char* modes[] = {"Basic", "Inplace", "Unaligned"};
  return std::string(test.kernel.name) + "_" + test.shape.name + "_" + pattern + "_" +
         modes[static_cast<int>(test.mode)];
}

class ReluLaunchTest : public GpuTest, public ::testing::WithParamInterface<Case> {};

}

TEST_P(ReluLaunchTest, MatchesCpuReferenceExactly) {
  const Case& test = GetParam();
  const int n = test.shape.n;
  std::vector<float> hx = MakePattern(n, test.pattern);
  std::vector<float> ref = CpuRelu(hx);
  const int x_offset = test.mode == Mode::kUnaligned ? 1 : 0;
  std::vector<float> host_x(static_cast<size_t>(n + x_offset), kSentinel);
  for (int i = 0; i < n; ++i) {
    host_x[i + x_offset] = hx[i];
  }
  DeviceBuffer dx(host_x.size());
  DeviceBuffer dy(test.mode == Mode::kInplace ? 0 : static_cast<size_t>(n) + 2);
  dx.Upload(host_x);
  if (test.mode == Mode::kInplace) {
    test.kernel.launch(dx.Get() + x_offset, dx.Get() + x_offset, n);
  } else {
    dy.FillNan();
    test.kernel.launch(dx.Get() + x_offset, dy.Get() + x_offset, n);
  }
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaDeviceSynchronize());
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
  const float* out = test.mode == Mode::kInplace ? dx.Get() : dy.Get();
  ExpectExact(ref, Download(out + x_offset, static_cast<size_t>(n)));
  if (test.mode != Mode::kInplace) {
    std::vector<float> whole = Download(out, static_cast<size_t>(n) + 2);
    for (int i = 0; i < n + 2; ++i) {
      if (i < x_offset || i >= n + x_offset) {
        EXPECT_TRUE(std::isnan(whole[static_cast<size_t>(i)])) << "element " << i << " written";
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(ReluKernels, ReluLaunchTest, ::testing::ValuesIn(Cases()), CaseName);

namespace {

class ReluEmptySizeTest : public GpuTest, public ::testing::WithParamInterface<Kernel> {};

}

TEST_P(ReluEmptySizeTest, LeavesOutputUntouched) {
  DeviceBuffer dx(64);
  DeviceBuffer dy(64);
  std::vector<float> sentinel(64, kSentinel);
  dy.Upload(sentinel);
  GetParam().launch(dx.Get(), dy.Get(), 0);
  GetParam().launch(dx.Get(), dy.Get(), -7);
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaDeviceSynchronize());
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
  EXPECT_EQ(dy.Download(), sentinel);
}

INSTANTIATE_TEST_SUITE_P(ReluKernels, ReluEmptySizeTest, ::testing::ValuesIn(kKernels),
                         [](const ::testing::TestParamInfo<Kernel>& info) { return info.param.name; });

TEST_F(GpuTest, LibraryReferencesMatchCpuReferenceExactly) {
  std::vector<LaunchFn> refs;
#ifdef CUDAKERNELOPTEXERCISE_HAS_CUDNN
  refs.push_back(LaunchCudnnRelu);
#endif
#ifdef CUDAKERNELOPTEXERCISE_HAS_CUB
  refs.push_back(LaunchThrustRelu);
  refs.push_back(LaunchCubRelu);
#endif
  if (refs.empty()) {
    GTEST_SKIP() << "no library reference built";
  }
  for (int n : {1, 5, 4096, 65537}) {
    std::vector<float> ref = CpuRelu(MakePattern(n, Pattern::kSpecial));
    DeviceBuffer dx(static_cast<size_t>(n));
    DeviceBuffer dy(static_cast<size_t>(n));
    dx.Upload(MakePattern(n, Pattern::kSpecial));
    for (LaunchFn launch : refs) {
      dy.FillNan();
      launch(dx.Get(), dy.Get(), n);
      CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaDeviceSynchronize());
      CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
      ExpectExact(ref, dy.Download());
    }
  }
}
