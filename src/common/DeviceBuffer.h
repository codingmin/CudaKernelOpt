#ifndef CUDAKERNELOPTEXERCISE_DEVICE_BUFFER_H_
#define CUDAKERNELOPTEXERCISE_DEVICE_BUFFER_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "common/CudaCheck.h"

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t count);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&&) = delete;
  DeviceBuffer& operator=(DeviceBuffer&&) = delete;

  void Alloc(size_t count);
  void Upload(const std::vector<float>& host) const;
  std::vector<float> Download() const;
  void FillNan() const;

  float* Get() const { return m_ptr; }
  size_t Count() const { return m_count; }
  size_t Bytes() const { return m_count * sizeof(float); }

 private:
  float* m_ptr = nullptr;
  size_t m_count = 0;
};

inline DeviceBuffer::DeviceBuffer(size_t count) {
  Alloc(count);
}

inline DeviceBuffer::~DeviceBuffer() {
  cudaFree(m_ptr);
}

inline void DeviceBuffer::Alloc(size_t count) {
  float* ptr = nullptr;
  if (count > 0) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(float)));
  }
  cudaFree(m_ptr);
  m_ptr = ptr;
  m_count = count;
}

inline void DeviceBuffer::Upload(const std::vector<float>& host) const {
  if (host.size() != m_count) {
    throw std::invalid_argument("DeviceBuffer::Upload: host size does not match the buffer");
  }
  if (m_count > 0) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(
        cudaMemcpy(m_ptr, host.data(), Bytes(), cudaMemcpyHostToDevice));
  }
}

inline std::vector<float> DeviceBuffer::Download() const {
  std::vector<float> host(m_count);
  if (m_count > 0) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(
        cudaMemcpy(host.data(), m_ptr, Bytes(), cudaMemcpyDeviceToHost));
  }
  return host;
}

inline void DeviceBuffer::FillNan() const {
  if (m_count > 0) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(m_ptr, 0xff, Bytes()));
  }
}

#endif
