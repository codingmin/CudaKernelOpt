#include "common/CudnnHandle.h"

void CheckCudnn(cudnnStatus_t status, const char* call) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(call) + " failed: " + cudnnGetErrorString(status));
  }
}

CudnnHandle::CudnnHandle() {
  CheckCudnn(cudnnCreate(&m_handle), "cudnnCreate");
}

CudnnHandle::~CudnnHandle() {
  cudnnDestroy(m_handle);
}

void SetTensorNchw(cudnnTensorDescriptor_t desc, int n, int c, int h, int w) {
  CheckCudnn(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, c, h, w),
             "cudnnSetTensor4dDescriptor");
}

void SetTensorNhwc(cudnnTensorDescriptor_t desc, int n, int c, int h, int w) {
  CheckCudnn(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, n, c, h, w),
             "cudnnSetTensor4dDescriptor");
}
