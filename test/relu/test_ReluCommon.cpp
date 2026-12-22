#include "relu/ReluCommon.h"

#include <cuda_runtime.h>

#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "GpuTest.h"
#include "common/CudaCheck.h"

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

void Copy(const float* src, float* dst, size_t count) {
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyDeviceToDevice));
}

}

TEST(ReluShapesTest, StandardShapesArePositiveWithUniqueNames) {
  std::vector<ReluShape> shapes = ReluShapes();
  ASSERT_EQ(shapes.size(), 8u);
  std::set<std::string> names;
  for (const ReluShape& shape : shapes) {
    EXPECT_GT(shape.n, 0L) << shape.name;
    EXPECT_TRUE(names.insert(shape.name).second) << shape.name;
  }
}

TEST(ReluCaseTest, DefaultStateIsEmpty) {
  ReluCase relu;
  EXPECT_EQ(relu.N(), 0);
  EXPECT_EQ(relu.X(), nullptr);
  EXPECT_EQ(relu.Y(), nullptr);
  EXPECT_EQ(relu.OutputBytes(), 0u);
  EXPECT_EQ(relu.RelErr(), 0.0);
  EXPECT_NO_THROW(relu.Destroy());
}

TEST(ReluCaseTest, KernelRegistryStartsWithNaiveAndEndsWithRooflines) {
  ReluCase relu;
  std::vector<OpKernelDef> kernels = relu.Kernels();
  ASSERT_GE(kernels.size(), 3u);
  EXPECT_STREQ(kernels.front().name, "relu_v0_naive");
  EXPECT_FALSE(kernels.front().is_ref);
  EXPECT_TRUE(kernels.front().check);
  EXPECT_STREQ(kernels[kernels.size() - 2].name, "copy");
  EXPECT_STREQ(kernels.back().name, "memcpy");
  for (size_t i = 0; i + 2 < kernels.size(); ++i) {
    EXPECT_DOUBLE_EQ(kernels[i].tol, 0) << kernels[i].name;
    EXPECT_TRUE(kernels[i].check) << kernels[i].name;
    if (i > 0) {
      const bool is_version = std::string(kernels[i].name).rfind("relu_", 0) == 0;
      EXPECT_EQ(kernels[i].is_ref, !is_version) << kernels[i].name;
    }
  }
  for (size_t i = kernels.size() - 2; i < kernels.size(); ++i) {
    EXPECT_TRUE(kernels[i].is_ref) << kernels[i].name;
    EXPECT_FALSE(kernels[i].check) << kernels[i].name;
  }
}

TEST_F(GpuTest, ReluInitAllocatesAndSetsSize) {
  ReluCase relu;
  relu.Init(1000);
  EXPECT_EQ(relu.N(), 1000);
  EXPECT_NE(relu.X(), nullptr);
  EXPECT_NE(relu.Y(), nullptr);
  EXPECT_EQ(relu.OutputBytes(), 1000u * sizeof(float));
  EXPECT_EQ(relu.RelErr(), 0.0);
  ASSERT_EQ(relu.Metric().size(), 1u);
  EXPECT_STREQ(relu.Metric()[0].label, "GB/s");
  EXPECT_DOUBLE_EQ(relu.Metric()[0].value, 8000.0 / 1e6);
}

TEST_F(GpuTest, ReluInitFillsInputAndReference) {
  ReluCase relu;
  relu.Init(4096);
  std::vector<float> x = Download(relu.X(), 4096);
  std::vector<float> ref = Download(relu.Ref(), 4096);
  bool has_negative = false;
  for (size_t i = 0; i < x.size(); ++i) {
    EXPECT_FLOAT_EQ(ref[i], x[i] > 0.f ? x[i] : 0.f) << i;
    has_negative = has_negative || x[i] < 0.f;
  }
  EXPECT_TRUE(has_negative);
}

TEST_F(GpuTest, ReluInitRejectsNonPositiveSizeAndStaysEmpty) {
  ReluCase relu;
  EXPECT_THROW(relu.Init(0), std::invalid_argument);
  EXPECT_THROW(relu.Init(-7), std::invalid_argument);
  EXPECT_EQ(relu.Y(), nullptr);
  EXPECT_EQ(relu.N(), 0);
}

TEST_F(GpuTest, ReluInitTwiceThrows) {
  ReluCase relu;
  relu.Init(64);
  EXPECT_THROW(relu.Init(64), std::logic_error);
  EXPECT_EQ(relu.N(), 64);
}

TEST_F(GpuTest, ReluDestroyRestoresEmptyStateAndAllowsReinit) {
  ReluCase relu;
  relu.Init(64);
  relu.Destroy();
  EXPECT_EQ(relu.Y(), nullptr);
  EXPECT_EQ(relu.N(), 0);
  EXPECT_EQ(relu.RelErr(), 0.0);
  relu.Init(4096);
  EXPECT_EQ(relu.N(), 4096);
  EXPECT_NE(relu.Y(), nullptr);
}

TEST_F(GpuTest, ReluClearOutputFillsOutputWithNaN) {
  ReluCase relu;
  relu.Init(64);
  relu.ClearOutput();
  for (float value : Download(relu.Y(), 64)) {
    EXPECT_TRUE(std::isnan(value));
  }
}

TEST_F(GpuTest, ReluVerifyIsExactAgainstReference) {
  ReluCase relu;
  relu.Init(1024);
  Copy(relu.X(), relu.Y(), 1024);
  EXPECT_FALSE(relu.Verify("raw input", 0));
  EXPECT_GT(relu.RelErr(), 0.0);
  Copy(relu.Ref(), relu.Y(), 1024);
  EXPECT_TRUE(relu.Verify("reference", 0));
  EXPECT_DOUBLE_EQ(relu.RelErr(), 0.0);
  std::vector<float> ref = Download(relu.Ref(), 1024);
  size_t zero = ref.size();
  for (size_t i = 0; i < ref.size(); ++i) {
    if (ref[i] == 0.f) {
      zero = i;
      break;
    }
  }
  ASSERT_LT(zero, ref.size());
  const float denormal = 1e-45f;
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cudaMemcpy(relu.Y() + zero, &denormal, sizeof(float), cudaMemcpyHostToDevice));
  EXPECT_FALSE(relu.Verify("denormal difference", 0));
  EXPECT_GT(relu.RelErr(), 0.0);
  EXPECT_LT(relu.RelErr(), 1e-30);
  EXPECT_TRUE(relu.Verify("denormal difference", 1.0));
}

TEST_F(GpuTest, ReluVerifyTreatsNaNOutputAsFailure) {
  ReluCase relu;
  relu.Init(1024);
  relu.ClearOutput();
  EXPECT_FALSE(relu.Verify("nan", 1.0));
}

TEST_F(GpuTest, ReluVerifyOpKernelsPassesRegistryAndSkipsReferences) {
  ReluCase relu;
  relu.Init(4096);
  std::vector<OpKernelDef> kernels = relu.Kernels();
  std::vector<const OpKernelDef*> selected = SelectOpKernels(Args{}, kernels);
  std::vector<OpKernelResult> results;
  EXPECT_EQ(VerifyOpKernels(relu, selected, results), 0);
  ASSERT_EQ(results.size(), selected.size());
  for (size_t i = 0; i < results.size(); ++i) {
    EXPECT_TRUE(results[i].ok) << selected[i]->name;
    if (!selected[i]->is_ref) {
      EXPECT_DOUBLE_EQ(results[i].rel_err, 0.0) << selected[i]->name;
    }
  }
}

TEST_F(GpuTest, ReluRunOpCaseVerifiesAndBenchesByDefault) {
  ReluCase relu;
  relu.Init(1024);
  EXPECT_EQ(RunOpCase(relu, "relu", "test", MakeBenchArgs()), 0);
}

TEST_F(GpuTest, ReluRunOpCaseNoCheckSkipsVerification) {
  ReluCase relu;
  relu.Init(1024);
  Args args = MakeBenchArgs();
  args.check = false;
  EXPECT_EQ(RunOpCase(relu, "relu", "test", args), 0);
}

TEST_F(GpuTest, ReluRunOpCaseProfileLaunchesEachKernelOnce) {
  ReluCase relu;
  relu.Init(1024);
  Args args = MakeBenchArgs();
  args.profile = true;
  EXPECT_EQ(RunOpCase(relu, "relu", "test", args), 0);
}

TEST_F(GpuTest, ReluRunOpCaseRejectsZeroIters) {
  ReluCase relu;
  relu.Init(1024);
  Args args = MakeBenchArgs();
  args.iters = 0;
  EXPECT_THROW(RunOpCase(relu, "relu", "test", args), std::invalid_argument);
}
