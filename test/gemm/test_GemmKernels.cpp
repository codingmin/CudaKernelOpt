#include "gemm/GemmKernels.h"

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <vector>

#include "GpuTest.h"
#include "common/CudaCheck.h"
#include "gemm/GemmCommon.h"

namespace {

using LaunchFn = void (*)(const float*, const float*, float*, int, int, int);

struct Shape {
  int m;
  int n;
  int k;
  const char* name;
};

struct Kernel {
  const char* name;
  LaunchFn launch;
};

struct Case {
  Shape shape;
  Kernel kernel;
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

constexpr Kernel kKernels[] = {
    {"g0_naive", LaunchG0Naive},
    {"g1_smem", LaunchG1Smem},
    {"g2_dbuf", LaunchG2Dbuf},
    {"g3_streamk", LaunchG3Streamk},
};

std::vector<Case> Cases() {
  std::vector<Case> cases;
  for (const Kernel& kernel : kKernels) {
    for (const Shape& shape : kShapes) {
      cases.push_back({shape, kernel});
    }
  }
  return cases;
}

class LaunchTest : public GpuTest, public ::testing::WithParamInterface<Case> {};

}

TEST_P(LaunchTest, MatchesCublasReference) {
  const Case& test = GetParam();
  GemmCase gemm;
  gemm.Init(Handle(), test.shape.m, test.shape.n, test.shape.k);
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(gemm.C(), 0, gemm.OutputBytes()));
  test.kernel.launch(gemm.A(), gemm.B(), gemm.C(), gemm.M(), gemm.N(), gemm.K());
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
  EXPECT_TRUE(gemm.Verify(test.kernel.name, 1e-5)) << test.kernel.name << " " << test.shape.name;
}

INSTANTIATE_TEST_SUITE_P(Kernels, LaunchTest, ::testing::ValuesIn(Cases()),
                         [](const ::testing::TestParamInfo<Case>& info) {
                           return std::string(info.param.kernel.name) + "_" + info.param.shape.name;
                         });
