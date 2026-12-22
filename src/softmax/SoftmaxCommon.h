#ifndef CUDAKERNELOPTEXERCISE_SOFTMAX_COMMON_H_
#define CUDAKERNELOPTEXERCISE_SOFTMAX_COMMON_H_

#include <cstddef>
#include <vector>

#include "common/DeviceBuffer.h"
#include "common/OpBench.h"

struct SoftmaxShape {
  const char* name;
  int rows;
  int cols;
};

std::vector<SoftmaxShape> SoftmaxShapes();
std::vector<double> SoftmaxCpuRef(int rows, int cols, const std::vector<float>& x);

class SoftmaxCase {
 public:
  SoftmaxCase() = default;

  void Init(int rows, int cols);
  void Destroy() noexcept;

  bool Verify(const char* name, double tol);
  std::vector<OpKernelDef> Kernels() const;
  void ClearOutput() const;
  std::vector<OpMetric> Metric() const;

  int Rows() const { return m_rows; }
  int Cols() const { return m_cols; }
  const float* X() const { return m_x.Get(); }
  float* Y() const { return m_y.Get(); }
  const float* Ref() const { return m_ref.Get(); }
  size_t OutputBytes() const { return static_cast<size_t>(m_rows) * m_cols * sizeof(float); }
  double RelErr() const { return m_rel_err; }

 private:
  DeviceBuffer m_x;
  DeviceBuffer m_y;
  DeviceBuffer m_ref;
  int m_rows = 0;
  int m_cols = 0;
  double m_rel_err = 0;
};

#endif
