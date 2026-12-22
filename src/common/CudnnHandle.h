#ifndef CUDAKERNELOPTEXERCISE_CUDNN_HANDLE_H_
#define CUDAKERNELOPTEXERCISE_CUDNN_HANDLE_H_

#include <cudnn.h>

#include <stdexcept>
#include <string>

void CheckCudnn(cudnnStatus_t status, const char* call);

class CudnnHandle {
 public:
  CudnnHandle();
  ~CudnnHandle();
  CudnnHandle(const CudnnHandle&) = delete;
  CudnnHandle& operator=(const CudnnHandle&) = delete;
  CudnnHandle(CudnnHandle&&) = delete;
  CudnnHandle& operator=(CudnnHandle&&) = delete;

  cudnnHandle_t Get() const { return m_handle; }

 private:
  cudnnHandle_t m_handle = nullptr;
};

template <typename T, cudnnStatus_t (*kCreate)(T*), cudnnStatus_t (*kDestroy)(T)>
class CudnnDesc {
 public:
  CudnnDesc() { CheckCudnn(kCreate(&m_desc), "cudnnCreate descriptor"); }
  ~CudnnDesc() { kDestroy(m_desc); }
  CudnnDesc(const CudnnDesc&) = delete;
  CudnnDesc& operator=(const CudnnDesc&) = delete;
  CudnnDesc(CudnnDesc&&) = delete;
  CudnnDesc& operator=(CudnnDesc&&) = delete;

  T Get() const { return m_desc; }

 private:
  T m_desc = nullptr;
};

using CudnnTensorDesc =
    CudnnDesc<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor, cudnnDestroyTensorDescriptor>;
using CudnnActivationDesc = CudnnDesc<cudnnActivationDescriptor_t, cudnnCreateActivationDescriptor,
                                      cudnnDestroyActivationDescriptor>;
using CudnnFilterDesc =
    CudnnDesc<cudnnFilterDescriptor_t, cudnnCreateFilterDescriptor, cudnnDestroyFilterDescriptor>;
using CudnnConvDesc =
    CudnnDesc<cudnnConvolutionDescriptor_t, cudnnCreateConvolutionDescriptor,
              cudnnDestroyConvolutionDescriptor>;

void SetTensorNchw(cudnnTensorDescriptor_t desc, int n, int c, int h, int w);
void SetTensorNhwc(cudnnTensorDescriptor_t desc, int n, int c, int h, int w);

#endif
