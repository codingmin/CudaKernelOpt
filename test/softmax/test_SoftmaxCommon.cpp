#include "softmax/SoftmaxCommon.h"

#include <cuda_runtime.h>

#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "GpuTest.h"
#include "common/Bench.h"
#include "common/CudaCheck.h"
#include "common/DeviceBuffer.h"

namespace {

Args MakeArgs(const std::string& kernels) {
  Args args;
  args.kernels = kernels;
  return args;
}

Args MakeBenchArgs() {
  Args args;
  args.iters = 2;
  args.warmup = 1;
  return args;
}

std::vector<float> Download(const float* device, size_t count) {
  std::vector<float> host(count);
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cudaMemcpy(host.data(), device, count * sizeof(float), cudaMemcpyDeviceToHost));
  return host;
}

void Upload(float* device, const std::vector<float>& host) {
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cudaMemcpy(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
}

void Copy(const float* src, float* dst, size_t count) {
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyDeviceToDevice));
}

}  // namespace

TEST(SoftmaxShapesTest, StandardShapesArePositiveWithUniqueNames) {
  std::vector<SoftmaxShape> shapes = SoftmaxShapes();
  ASSERT_EQ(shapes.size(), 9u);
  std::set<std::string> names;
  for (const SoftmaxShape& shape : shapes) {
    EXPECT_GT(shape.rows, 0) << shape.name;
    EXPECT_GT(shape.cols, 0) << shape.name;
    EXPECT_TRUE(names.insert(shape.name).second) << shape.name;
  }
}

TEST(SoftmaxCpuRefTest, RowsSumToOneAndMatchExpDefinition) {
  std::vector<float> x = {0.f, 1.f, 2.f, 1000.f, 1000.f, 1000.f};
  std::vector<double> ref = SoftmaxCpuRef(2, 3, x);
  ASSERT_EQ(ref.size(), 6u);
  const double e0 = std::exp(-2.0), e1 = std::exp(-1.0), e2 = 1.0;
  const double s = e0 + e1 + e2;
  EXPECT_NEAR(ref[0], e0 / s, 1e-15);
  EXPECT_NEAR(ref[1], e1 / s, 1e-15);
  EXPECT_NEAR(ref[2], e2 / s, 1e-15);
  for (int c = 0; c < 3; ++c) {
    EXPECT_DOUBLE_EQ(ref[3 + c], 1.0 / 3.0);
  }
  for (int r = 0; r < 2; ++r) {
    double sum = 0;
    for (int c = 0; c < 3; ++c) {
      sum += ref[static_cast<size_t>(r) * 3 + c];
    }
    EXPECT_NEAR(sum, 1.0, 1e-15);
  }
}

TEST(SoftmaxCaseTest, DefaultStateIsEmpty) {
  SoftmaxCase softmax;
  EXPECT_EQ(softmax.Rows(), 0);
  EXPECT_EQ(softmax.Cols(), 0);
  EXPECT_EQ(softmax.X(), nullptr);
  EXPECT_EQ(softmax.Y(), nullptr);
  EXPECT_EQ(softmax.Ref(), nullptr);
  EXPECT_EQ(softmax.OutputBytes(), 0u);
  EXPECT_EQ(softmax.RelErr(), 0.0);
  EXPECT_NO_THROW(softmax.Destroy());
}

TEST(SoftmaxCaseTest, KernelRegistryStartsWithNaiveAndEndsWithRoofline) {
  SoftmaxCase softmax;
  std::vector<OpKernelDef> kernels = softmax.Kernels();
  ASSERT_GE(kernels.size(), 3u);
  EXPECT_STREQ(kernels.front().name, "softmax_v0_naive");
  EXPECT_FALSE(kernels.front().is_ref);
  EXPECT_TRUE(kernels.front().check);
  EXPECT_STREQ(kernels.back().name, "copy");
  for (size_t i = 0; i + 1 < kernels.size(); ++i) {
    const std::string name = kernels[i].name;
    const bool is_version = name.rfind("softmax_", 0) == 0;
    EXPECT_TRUE(kernels[i].check) << name;
    if (is_version) {
      EXPECT_FALSE(kernels[i].is_ref) << name;
      EXPECT_DOUBLE_EQ(kernels[i].tol, name == "softmax_v5_fastexp" ? 10 : 1) << name;
    } else {
      EXPECT_TRUE(kernels[i].is_ref) << name;
    }
  }
  EXPECT_TRUE(kernels.back().is_ref);
  EXPECT_FALSE(kernels.back().check);
}

TEST_F(GpuTest, SoftmaxInitAllocatesAndSetsSize) {
  SoftmaxCase softmax;
  softmax.Init(16, 1000);
  EXPECT_EQ(softmax.Rows(), 16);
  EXPECT_EQ(softmax.Cols(), 1000);
  EXPECT_NE(softmax.X(), nullptr);
  EXPECT_NE(softmax.Y(), nullptr);
  EXPECT_NE(softmax.Ref(), nullptr);
  EXPECT_EQ(softmax.OutputBytes(), 16000u * sizeof(float));
  EXPECT_EQ(softmax.RelErr(), 0.0);
  ASSERT_EQ(softmax.Metric().size(), 1u);
  EXPECT_STREQ(softmax.Metric()[0].label, "GB/s");
  EXPECT_DOUBLE_EQ(softmax.Metric()[0].value, 16000.0 * 8.0 / 1e6);
}

TEST_F(GpuTest, SoftmaxInitFillsInputAndReference) {
  SoftmaxCase softmax;
  softmax.Init(4, 100);
  std::vector<float> x = Download(softmax.X(), 400);
  std::vector<float> ref = Download(softmax.Ref(), 400);
  std::vector<double> cpu = SoftmaxCpuRef(4, 100, x);
  bool has_negative = false;
  for (size_t i = 0; i < x.size(); ++i) {
    has_negative = has_negative || x[i] < 0.f;
    EXPECT_NEAR(ref[i], cpu[i], 1e-9) << i;
  }
  EXPECT_TRUE(has_negative);
  for (int r = 0; r < 4; ++r) {
    double sum = 0;
    for (int c = 0; c < 100; ++c) {
      sum += ref[static_cast<size_t>(r) * 100 + c];
    }
    EXPECT_NEAR(sum, 1.0, 1e-6);
  }
}

TEST_F(GpuTest, SoftmaxInitRejectsNonPositiveSizeAndStaysEmpty) {
  SoftmaxCase softmax;
  EXPECT_THROW(softmax.Init(0, 5), std::invalid_argument);
  EXPECT_THROW(softmax.Init(5, 0), std::invalid_argument);
  EXPECT_THROW(softmax.Init(-1, 5), std::invalid_argument);
  EXPECT_THROW(softmax.Init(5, -2), std::invalid_argument);
  EXPECT_EQ(softmax.Y(), nullptr);
  EXPECT_EQ(softmax.Rows(), 0);
  EXPECT_EQ(softmax.Cols(), 0);
}

TEST_F(GpuTest, SoftmaxInitTwiceThrows) {
  SoftmaxCase softmax;
  softmax.Init(4, 64);
  EXPECT_THROW(softmax.Init(4, 64), std::logic_error);
  EXPECT_EQ(softmax.Rows(), 4);
  EXPECT_EQ(softmax.Cols(), 64);
}

TEST_F(GpuTest, SoftmaxDestroyRestoresEmptyStateAndAllowsReinit) {
  SoftmaxCase softmax;
  softmax.Init(4, 64);
  softmax.Destroy();
  EXPECT_EQ(softmax.Y(), nullptr);
  EXPECT_EQ(softmax.Ref(), nullptr);
  EXPECT_EQ(softmax.Rows(), 0);
  EXPECT_EQ(softmax.Cols(), 0);
  EXPECT_EQ(softmax.RelErr(), 0.0);
  softmax.Init(3, 129);
  EXPECT_EQ(softmax.Rows(), 3);
  EXPECT_EQ(softmax.Cols(), 129);
  EXPECT_NE(softmax.Y(), nullptr);
}

TEST_F(GpuTest, SoftmaxClearOutputFillsOutputWithNaN) {
  SoftmaxCase softmax;
  softmax.Init(4, 64);
  softmax.ClearOutput();
  for (float value : Download(softmax.Y(), 256)) {
    EXPECT_TRUE(std::isnan(value));
  }
}

TEST_F(GpuTest, SoftmaxVerifyUsesScaledTolerance) {
  SoftmaxCase softmax;
  softmax.Init(4, 100);
  const size_t n = 400;
  std::vector<float> ref = Download(softmax.Ref(), n);
  Copy(softmax.X(), softmax.Y(), n);
  EXPECT_FALSE(softmax.Verify("raw input", 1));
  EXPECT_GT(softmax.RelErr(), 1.0);
  Copy(softmax.Ref(), softmax.Y(), n);
  EXPECT_TRUE(softmax.Verify("reference", 1));
  EXPECT_DOUBLE_EQ(softmax.RelErr(), 0.0);
  std::vector<float> tiny(n), large(n);
  for (size_t i = 0; i < n; ++i) {
    tiny[i] = ref[i] * (1.f + 1e-6f);
    large[i] = ref[i] * (1.f + 1e-4f);
  }
  Upload(softmax.Y(), tiny);
  EXPECT_TRUE(softmax.Verify("within tolerance", 1));
  EXPECT_GT(softmax.RelErr(), 0.0);
  EXPECT_LT(softmax.RelErr(), 1.0);
  Upload(softmax.Y(), large);
  EXPECT_FALSE(softmax.Verify("outside tolerance", 1));
  EXPECT_TRUE(softmax.Verify("outside tolerance but loose tol", 10));
}

TEST_F(GpuTest, SoftmaxVerifyTreatsNaNOutputAsFailure) {
  SoftmaxCase softmax;
  softmax.Init(4, 64);
  softmax.ClearOutput();
  EXPECT_FALSE(softmax.Verify("nan", 1));
}

TEST_F(GpuTest, SoftmaxVerifyOpKernelsPassesRegistryAndSkipsReferences) {
  SoftmaxCase softmax;
  softmax.Init(4, 1024);
  std::vector<OpKernelDef> kernels = softmax.Kernels();
  std::vector<const OpKernelDef*> selected = SelectOpKernels(Args{}, kernels);
  std::vector<OpKernelResult> results;
  EXPECT_EQ(VerifyOpKernels(softmax, selected, results), 0);
  ASSERT_EQ(results.size(), selected.size());
  for (size_t i = 0; i < results.size(); ++i) {
    EXPECT_TRUE(results[i].ok) << selected[i]->name;
    if (!selected[i]->is_ref) {
      EXPECT_LE(results[i].rel_err, selected[i]->tol) << selected[i]->name;
      EXPECT_GT(results[i].rel_err, 0.0) << selected[i]->name;
    } else {
      EXPECT_DOUBLE_EQ(results[i].rel_err, 0.0) << selected[i]->name;
    }
  }
}

TEST_F(GpuTest, SoftmaxRunOpCaseVerifiesAndBenchesByDefault) {
  SoftmaxCase softmax;
  softmax.Init(4, 1024);
  EXPECT_EQ(RunOpCase(softmax, "softmax", "test", MakeBenchArgs()), 0);
}

TEST_F(GpuTest, SoftmaxRunOpCaseKernelFilterSelectsSingleKernel) {
  SoftmaxCase softmax;
  softmax.Init(4, 1024);
  Args args = MakeBenchArgs();
  args.kernels = "softmax_v0_naive";
  EXPECT_EQ(RunOpCase(softmax, "softmax", "test", args), 0);
}

TEST_F(GpuTest, SoftmaxRunOpCaseNoCheckSkipsVerification) {
  SoftmaxCase softmax;
  softmax.Init(4, 1024);
  Args args = MakeBenchArgs();
  args.check = false;
  EXPECT_EQ(RunOpCase(softmax, "softmax", "test", args), 0);
}

TEST_F(GpuTest, SoftmaxRunOpCaseProfileLaunchesEachKernelOnce) {
  SoftmaxCase softmax;
  softmax.Init(4, 1024);
  Args args = MakeBenchArgs();
  args.profile = true;
  EXPECT_EQ(RunOpCase(softmax, "softmax", "test", args), 0);
}

TEST_F(GpuTest, SoftmaxRunOpCaseRejectsZeroIters) {
  SoftmaxCase softmax;
  softmax.Init(4, 1024);
  Args args = MakeBenchArgs();
  args.iters = 0;
  EXPECT_THROW(RunOpCase(softmax, "softmax", "test", args), std::invalid_argument);
}
