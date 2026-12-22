#include "gemm/GemmKernels.h"

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include "GpuTest.h"
#include "common/CudaCheck.h"
#include "gemm/GemmCommon.h"

namespace {

struct Shape {
  int m;
  int n;
  int k;
  const char* name;
};

constexpr Shape kShapes[] = {
    {1, 1, 1, "Min"},
    {7, 31, 1, "SubBlock"},
    {8, 32, 3, "OneBlock"},
    {9, 33, 5, "CrossBlock"},
    {33, 65, 17, "Rect"},
    {1, 2048, 33, "SingleRow"},
    {2048, 1, 33, "SingleCol"},
    {1024, 1024, 1024, "Square1024"},
    {4096, 4096, 4096, "Square4096"},
};

class LaunchG0NaiveTest : public GpuTest, public ::testing::WithParamInterface<Shape> {};

}

TEST_P(LaunchG0NaiveTest, MatchesCublasReference) {
  GemmCase gemm;
  gemm.Init(Handle(), GetParam().m, GetParam().n, GetParam().k);
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(gemm.C(), 0, gemm.OutputBytes()));
  LaunchG0Naive(gemm.A(), gemm.B(), gemm.C(), gemm.M(), gemm.N(), gemm.K());
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
  EXPECT_TRUE(gemm.Verify("g0_naive", 1e-5)) << GetParam().name;
}

INSTANTIATE_TEST_SUITE_P(Shapes, LaunchG0NaiveTest, ::testing::ValuesIn(kShapes),
                         [](const ::testing::TestParamInfo<Shape>& info) {
                           return info.param.name;
                         });
