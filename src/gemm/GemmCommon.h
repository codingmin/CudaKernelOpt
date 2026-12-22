#ifndef CUDAKERNELOPTEXERCISE_GEMM_COMMON_H_
#define CUDAKERNELOPTEXERCISE_GEMM_COMMON_H_

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <vector>

#include "common/Bench.h"
#include "gemm/GemmKernels.h"

struct KernelDef {
  const char* name;
  std::function<void()> fn;
  double tol = 2e-6;
};

struct KernelResult {
  bool ok = true;
  double rel_err = 0;
};

void CheckCublas(cublasStatus_t status, const char* call);

class CublasHandle {
 public:
  CublasHandle();
  ~CublasHandle();
  CublasHandle(const CublasHandle&) = delete;
  CublasHandle& operator=(const CublasHandle&) = delete;
  CublasHandle(CublasHandle&&) = delete;
  CublasHandle& operator=(CublasHandle&&) = delete;

  cublasHandle_t Get() const { return m_handle; }

 private:
  cublasHandle_t m_handle = nullptr;
};

bool IsReference(const KernelDef& def);

class GemmCase {
 public:
  GemmCase() = default;
  ~GemmCase();
  GemmCase(const GemmCase&) = delete;
  GemmCase& operator=(const GemmCase&) = delete;
  GemmCase(GemmCase&&) = delete;
  GemmCase& operator=(GemmCase&&) = delete;

  void Init(cublasHandle_t handle, int m, int n, int k);
  void Destroy() noexcept;

  void CublasSgemm(float* out) const;
  bool Verify(const char* name, double tol);
  std::vector<KernelDef> Kernels() const;

  int M() const { return m_m; }
  int N() const { return m_n; }
  int K() const { return m_k; }
  const float* A() const { return m_a; }
  const float* B() const { return m_b; }
  float* C() const { return m_c; }
  size_t OutputBytes() const { return static_cast<size_t>(m_m) * m_n * sizeof(float); }
  double RelErr() const { return m_rel_err; }

 private:
  void Upload(float* dst, size_t count, unsigned seed);

  cublasHandle_t m_handle = nullptr;
  float* m_a = nullptr;
  float* m_b = nullptr;
  float* m_c = nullptr;
  float* m_ref = nullptr;
  int m_m = 0;
  int m_n = 0;
  int m_k = 0;
  double m_rel_err = 0;
};

std::vector<const KernelDef*> SelectKernels(const Args& args,
                                            const std::vector<KernelDef>& kernels);
int VerifyKernels(GemmCase& gemm, const std::vector<const KernelDef*>& selected,
                  std::vector<KernelResult>& results);
void PrintHeader(const Args& args);
void BenchKernels(GemmCase& gemm, const Args& args, const std::vector<const KernelDef*>& selected,
                  const std::vector<KernelResult>& results);
int RunCase(GemmCase& gemm, const Args& args);

#endif
