#ifndef CUDAKERNELOPTEXERCISE_RELU_COMMON_H_
#define CUDAKERNELOPTEXERCISE_RELU_COMMON_H_

#include <cstddef>
#include <vector>

#include "common/DeviceBuffer.h"
#include "common/OpBench.h"

struct ReluShape {
  const char* name;
  long n;
};

std::vector<ReluShape> ReluShapes();

class ReluCase {
 public:
  ReluCase() = default;

  void Init(int n);
  void Destroy() noexcept;

  bool Verify(const char* name, double tol);
  std::vector<OpKernelDef> Kernels() const;
  void ClearOutput() const;
  std::vector<OpMetric> Metric() const;

  int N() const { return m_n; }
  const float* X() const { return m_x.Get(); }
  float* Y() const { return m_y.Get(); }
  const float* Ref() const { return m_ref.Get(); }
  size_t OutputBytes() const { return static_cast<size_t>(m_n) * sizeof(float); }
  double RelErr() const { return m_rel_err; }

 private:
  DeviceBuffer m_x;
  DeviceBuffer m_y;
  DeviceBuffer m_ref;
  int m_n = 0;
  double m_rel_err = 0;
};

#endif
