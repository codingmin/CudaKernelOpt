#include "gemm/GemmCommon.h"

#include <cuda_runtime.h>

#include <cstddef>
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

std::vector<std::string> Names(const std::vector<const KernelDef*>& kernels) {
  std::vector<std::string> names;
  for (const KernelDef* def : kernels) {
    names.push_back(def->name);
  }
  return names;
}

}

TEST(GemmCaseTest, DefaultStateIsEmpty) {
  GemmCase gemm;
  EXPECT_EQ(gemm.M(), 0);
  EXPECT_EQ(gemm.N(), 0);
  EXPECT_EQ(gemm.K(), 0);
  EXPECT_EQ(gemm.A(), nullptr);
  EXPECT_EQ(gemm.B(), nullptr);
  EXPECT_EQ(gemm.C(), nullptr);
  EXPECT_EQ(gemm.OutputBytes(), 0u);
  EXPECT_EQ(gemm.RelErr(), 0.0);
  EXPECT_NO_THROW(gemm.Destroy());
}

TEST(GemmCaseTest, KernelRegistryListsNaiveAndCublas) {
  GemmCase gemm;
  std::vector<KernelDef> kernels = gemm.Kernels();
  ASSERT_EQ(kernels.size(), 2u);
  EXPECT_STREQ(kernels[0].name, "g0_naive");
  EXPECT_DOUBLE_EQ(kernels[0].tol, 1e-5);
  EXPECT_STREQ(kernels[1].name, "cublasSgemm");
  EXPECT_DOUBLE_EQ(kernels[1].tol, 1e-5);
}

TEST(GemmCaseTest, KernelDefDefaultsTolerance) {
  KernelDef def{"x", [] {}};
  EXPECT_DOUBLE_EQ(def.tol, 2e-6);
}

TEST(IsReferenceTest, CublasIsReferenceAndNaiveIsNot) {
  KernelDef cublas{"cublasSgemm", [] {}};
  KernelDef naive{"g0_naive", [] {}};
  EXPECT_TRUE(IsReference(cublas));
  EXPECT_FALSE(IsReference(naive));
}

TEST(SelectKernelsTest, AllKeepsRegistryOrder) {
  std::vector<KernelDef> kernels = {{"a", [] {}}, {"b", [] {}}, {"c", [] {}}};
  EXPECT_EQ(Names(SelectKernels(MakeArgs("all"), kernels)),
            std::vector<std::string>({"a", "b", "c"}));
}

TEST(SelectKernelsTest, SubsetKeepsRegistryOrderAndDropsUnknown) {
  std::vector<KernelDef> kernels = {{"a", [] {}}, {"b", [] {}}, {"c", [] {}}};
  EXPECT_EQ(Names(SelectKernels(MakeArgs("c,a,zzz"), kernels)),
            std::vector<std::string>({"a", "c"}));
}

TEST(SelectKernelsTest, EmptySelectionDropsEverything) {
  std::vector<KernelDef> kernels = {{"a", [] {}}, {"b", [] {}}};
  EXPECT_TRUE(SelectKernels(MakeArgs(""), kernels).empty());
  EXPECT_TRUE(SelectKernels(MakeArgs("all"), {}).empty());
}

TEST_F(GpuTest, InitAllocatesAndSetsShape) {
  GemmCase gemm;
  gemm.Init(Handle(), 33, 65, 17);
  EXPECT_EQ(gemm.M(), 33);
  EXPECT_EQ(gemm.N(), 65);
  EXPECT_EQ(gemm.K(), 17);
  EXPECT_NE(gemm.A(), nullptr);
  EXPECT_NE(gemm.B(), nullptr);
  EXPECT_NE(gemm.C(), nullptr);
  EXPECT_EQ(gemm.OutputBytes(), 33u * 65u * sizeof(float));
  EXPECT_EQ(gemm.RelErr(), 0.0);
}

TEST_F(GpuTest, InitRejectsNonPositiveShapeAndStaysEmpty) {
  GemmCase gemm;
  EXPECT_THROW(gemm.Init(Handle(), 0, 8, 8), std::invalid_argument);
  EXPECT_THROW(gemm.Init(Handle(), 8, -1, 8), std::invalid_argument);
  EXPECT_THROW(gemm.Init(Handle(), 8, 8, 0), std::invalid_argument);
  EXPECT_EQ(gemm.C(), nullptr);
  EXPECT_EQ(gemm.M(), 0);
}

TEST_F(GpuTest, InitTwiceThrows) {
  GemmCase gemm;
  gemm.Init(Handle(), 8, 8, 8);
  EXPECT_THROW(gemm.Init(Handle(), 8, 8, 8), std::logic_error);
  EXPECT_EQ(gemm.M(), 8);
}

TEST_F(GpuTest, DestroyRestoresEmptyStateAndAllowsReinit) {
  GemmCase gemm;
  gemm.Init(Handle(), 8, 8, 8);
  gemm.Destroy();
  EXPECT_EQ(gemm.C(), nullptr);
  EXPECT_EQ(gemm.M(), 0);
  EXPECT_EQ(gemm.RelErr(), 0.0);
  gemm.Init(Handle(), 9, 33, 5);
  EXPECT_EQ(gemm.M(), 9);
  EXPECT_NE(gemm.C(), nullptr);
}

TEST_F(GpuTest, CublasSgemmMatchesReferenceExactly) {
  GemmCase gemm;
  gemm.Init(Handle(), 64, 48, 32);
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(gemm.C(), 0, gemm.OutputBytes()));
  gemm.CublasSgemm(gemm.C());
  EXPECT_TRUE(gemm.Verify("cublasSgemm", 1e-6));
  EXPECT_DOUBLE_EQ(gemm.RelErr(), 0.0);
}

TEST_F(GpuTest, VerifyReportsMismatchAtToleranceBoundary) {
  GemmCase gemm;
  gemm.Init(Handle(), 16, 16, 16);
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(gemm.C(), 0, gemm.OutputBytes()));
  EXPECT_FALSE(gemm.Verify("zero", 1.0));
  EXPECT_DOUBLE_EQ(gemm.RelErr(), 1.0);
  EXPECT_TRUE(gemm.Verify("zero", 1.0000001));
}

TEST_F(GpuTest, VerifyKernelsPassesRegistryAndSkipsReference) {
  GemmCase gemm;
  gemm.Init(Handle(), 33, 65, 17);
  std::vector<KernelDef> kernels = gemm.Kernels();
  std::vector<const KernelDef*> selected = SelectKernels(Args{}, kernels);
  std::vector<KernelResult> results;
  EXPECT_EQ(VerifyKernels(gemm, selected, results), 0);
  ASSERT_EQ(results.size(), 2u);
  EXPECT_TRUE(results[0].ok);
  EXPECT_GE(results[0].rel_err, 0.0);
  EXPECT_TRUE(results[1].ok);
  EXPECT_DOUBLE_EQ(results[1].rel_err, 0.0);
}

TEST_F(GpuTest, VerifyKernelsCountsBrokenKernel) {
  GemmCase gemm;
  gemm.Init(Handle(), 16, 16, 16);
  size_t bytes = gemm.OutputBytes();
  std::vector<KernelDef> kernels = {
      {"broken", [&] { CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(gemm.C(), 0, bytes)); }, 1e-5}};
  std::vector<const KernelDef*> selected = SelectKernels(Args{}, kernels);
  std::vector<KernelResult> results;
  EXPECT_EQ(VerifyKernels(gemm, selected, results), 1);
  ASSERT_EQ(results.size(), 1u);
  EXPECT_FALSE(results[0].ok);
  EXPECT_DOUBLE_EQ(results[0].rel_err, 1.0);
}

TEST_F(GpuTest, RunCaseVerifiesAndBenchesByDefault) {
  GemmCase gemm;
  gemm.Init(Handle(), 64, 64, 64);
  EXPECT_EQ(RunCase(gemm, MakeBenchArgs()), 0);
}

TEST_F(GpuTest, RunCaseNoCheckSkipsVerification) {
  GemmCase gemm;
  gemm.Init(Handle(), 64, 64, 64);
  Args args = MakeBenchArgs();
  args.check = false;
  EXPECT_EQ(RunCase(gemm, args), 0);
}

TEST_F(GpuTest, RunCaseProfileLaunchesEachKernelOnce) {
  GemmCase gemm;
  gemm.Init(Handle(), 64, 64, 64);
  Args args = MakeBenchArgs();
  args.profile = true;
  EXPECT_EQ(RunCase(gemm, args), 0);
}

TEST_F(GpuTest, RunCaseRejectsZeroIters) {
  GemmCase gemm;
  gemm.Init(Handle(), 64, 64, 64);
  Args args = MakeBenchArgs();
  args.iters = 0;
  EXPECT_THROW(RunCase(gemm, args), std::invalid_argument);
}
