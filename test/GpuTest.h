#ifndef CUDAKERNELOPTEXERCISE_GPU_TEST_H_
#define CUDAKERNELOPTEXERCISE_GPU_TEST_H_

#include <cuda_runtime.h>

#include <memory>

#include <gtest/gtest.h>

#include "gemm/GemmCommon.h"

class GpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
    handle_ = std::make_unique<CublasHandle>();
  }

  cublasHandle_t Handle() const { return handle_->Get(); }

 private:
  std::unique_ptr<CublasHandle> handle_;
};

#endif
