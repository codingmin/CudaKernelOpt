#include "gemm/GemmCommon.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {

constexpr unsigned kSeedA = 3;
constexpr unsigned kSeedB = 4;
constexpr double kRefMaxFloor = 1e-9;

}

void CheckCublas(cublasStatus_t status, const char* call) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(call) + " failed with cublas status " +
                             std::to_string(status));
  }
}

CublasHandle::CublasHandle() {
  CheckCublas(cublasCreate(&m_handle), "cublasCreate");
  if (cublasSetMathMode(m_handle, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
    cublasDestroy(m_handle);
    m_handle = nullptr;
    throw std::runtime_error("cublasSetMathMode failed");
  }
}

CublasHandle::~CublasHandle() {
  cublasDestroy(m_handle);
}

bool IsReference(const KernelDef& def) {
  return def.name[0] == 'c';
}

GemmCase::~GemmCase() {
  Destroy();
}

void GemmCase::Init(cublasHandle_t handle, int m, int n, int k) {
  if (m_c != nullptr) {
    throw std::logic_error("GemmCase::Init: already initialized, call Destroy first");
  }
  if (m <= 0 || n <= 0 || k <= 0) {
    throw std::invalid_argument("GemmCase::Init: m, n and k must be positive");
  }
  try {
    m_handle = handle;
    m_m = m;
    m_n = n;
    m_k = k;
    size_t a_count = static_cast<size_t>(m) * k;
    size_t b_count = static_cast<size_t>(k) * n;
    size_t c_count = static_cast<size_t>(m) * n;
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMalloc(&m_a, a_count * sizeof(float)));
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMalloc(&m_b, b_count * sizeof(float)));
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMalloc(&m_c, c_count * sizeof(float)));
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMalloc(&m_ref, c_count * sizeof(float)));
    Upload(m_a, a_count, kSeedA);
    Upload(m_b, b_count, kSeedB);
    CublasSgemm(m_ref);
  } catch (...) {
    Destroy();
    throw;
  }
}

void GemmCase::Destroy() noexcept {
  cudaFree(m_a);
  cudaFree(m_b);
  cudaFree(m_c);
  cudaFree(m_ref);
  m_handle = nullptr;
  m_a = nullptr;
  m_b = nullptr;
  m_c = nullptr;
  m_ref = nullptr;
  m_m = 0;
  m_n = 0;
  m_k = 0;
  m_rel_err = 0;
}

void GemmCase::Upload(float* dst, size_t count, unsigned seed) {
  std::vector<float> host(count);
  FillRandom(host, seed);
  for (float& value : host) {
    value = __half2float(__float2half_rn(value));
  }
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cudaMemcpy(dst, host.data(), count * sizeof(float), cudaMemcpyHostToDevice));
}

void GemmCase::CublasSgemm(float* out) const {
  float alpha = 1.f;
  float beta = 0.f;
  CheckCublas(cublasSgemm(m_handle, CUBLAS_OP_N, CUBLAS_OP_N, m_n, m_m, m_k, &alpha, m_b, m_n, m_a,
                          m_k, &beta, out, m_n),
              "cublasSgemm");
}

bool GemmCase::Verify(const char* name, double tol) {
  size_t count = static_cast<size_t>(m_m) * m_n;
  std::vector<float> out(count);
  std::vector<float> ref(count);
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cudaMemcpy(out.data(), m_c, count * sizeof(float), cudaMemcpyDeviceToHost));
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(
      cudaMemcpy(ref.data(), m_ref, count * sizeof(float), cudaMemcpyDeviceToHost));
  double max_err = 0;
  double ref_max = kRefMaxFloor;
  for (size_t i = 0; i < count; ++i) {
    max_err = std::fmax(max_err, std::fabs(static_cast<double>(out[i]) - ref[i]));
    ref_max = std::fmax(ref_max, std::fabs(ref[i]));
  }
  m_rel_err = max_err / ref_max;
  if (!(m_rel_err < tol)) {
    fprintf(stderr, "%s: max abs err %.4g (rel %.3g > %.1g)\n", name, max_err, m_rel_err, tol);
    return false;
  }
  return true;
}

std::vector<KernelDef> GemmCase::Kernels() const {
  return {
      {"g0_naive", [this] { LaunchG0Naive(m_a, m_b, m_c, m_m, m_n, m_k); }, 1e-5},
      {"g1_smem", [this] { LaunchG1Smem(m_a, m_b, m_c, m_m, m_n, m_k); }, 1e-5},
      {"g2_dbuf", [this] { LaunchG2Dbuf(m_a, m_b, m_c, m_m, m_n, m_k); }, 1e-5},
      {"g3_streamk", [this] { LaunchG3Streamk(m_a, m_b, m_c, m_m, m_n, m_k); }, 1e-5},
      {"cublasSgemm", [this] { CublasSgemm(m_c); }, 1e-5},
  };
}

std::vector<const KernelDef*> SelectKernels(const Args& args,
                                            const std::vector<KernelDef>& kernels) {
  std::vector<const KernelDef*> selected;
  for (const KernelDef& def : kernels) {
    if (KernelSelected(args, def.name)) {
      selected.push_back(&def);
    }
  }
  return selected;
}

int VerifyKernels(GemmCase& gemm, const std::vector<const KernelDef*>& selected,
                  std::vector<KernelResult>& results) {
  results.assign(selected.size(), KernelResult{});
  int fails = 0;
  for (size_t i = 0; i < selected.size(); ++i) {
    if (IsReference(*selected[i])) {
      continue;
    }
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(gemm.C(), 0, gemm.OutputBytes()));
    selected[i]->fn();
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
    results[i].ok = gemm.Verify(selected[i]->name, selected[i]->tol);
    results[i].rel_err = gemm.RelErr();
    fails += results[i].ok ? 0 : 1;
  }
  return fails;
}

void PrintHeader(const Args& args) {
  if (args.csv) {
    return;
  }
  printf("%-14s %-16s %11s %11s %9s %6s %9s %4s\n", "kernel", "MNK", "med_ms", "min_ms", "TFLOPS",
         "spread", "relerr", "ok");
}

void BenchKernels(GemmCase& gemm, const Args& args, const std::vector<const KernelDef*>& selected,
                  const std::vector<KernelResult>& results) {
  int rounds = OptInt(args, "--rounds", 1);
  if (rounds < 1) {
    throw std::invalid_argument("--rounds must be >= 1");
  }
  double tflop = 2.0 * gemm.M() * gemm.N() * gemm.K() / 1e12;
  std::vector<Timing> best(selected.size());
  std::vector<double> worst(selected.size(), 0.0);
  for (int round = 0; round < rounds; ++round) {
    for (size_t i = 0; i < selected.size(); ++i) {
      Timing timing = TimeLaunch(selected[i]->fn, args.warmup, args.iters);
      if (round == 0 || timing.med_ms < best[i].med_ms) {
        best[i] = timing;
      }
      worst[i] = std::fmax(worst[i], timing.med_ms);
    }
  }
  char mnk[32];
  snprintf(mnk, sizeof mnk, "%dx%dx%d", gemm.M(), gemm.N(), gemm.K());
  for (size_t i = 0; i < selected.size(); ++i) {
    double tflops = tflop / (best[i].med_ms * 1e-3);
    double spread = worst[i] / best[i].med_ms;
    KernelResult result = i < results.size() ? results[i] : KernelResult{};
    if (args.csv) {
      printf("gemm,%s,%s,%.5f,%.5f,%.2f,%d,%.2f,%.2e\n", selected[i]->name, mnk, best[i].med_ms,
             best[i].min_ms, tflops, result.ok ? 1 : 0, spread, result.rel_err);
    } else {
      printf("%-14s %-16s %11.4f %11.4f %9.2f %6.2f %9.2e %4s\n", selected[i]->name, mnk,
             best[i].med_ms, best[i].min_ms, tflops, spread, result.rel_err,
             result.ok ? "ok" : "BAD");
    }
  }
}

int RunCase(GemmCase& gemm, const Args& args) {
  std::vector<KernelDef> kernels = gemm.Kernels();
  std::vector<const KernelDef*> selected = SelectKernels(args, kernels);
  std::vector<KernelResult> results;
  int fails = 0;
  if (args.check && !args.profile) {
    fails = VerifyKernels(gemm, selected, results);
  }
  if (args.profile) {
    for (const KernelDef* def : selected) {
      if (!IsReference(*def)) {
        CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaMemset(gemm.C(), 0, gemm.OutputBytes()));
      }
      def->fn();
      CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
    }
  } else {
    BenchKernels(gemm, args, selected, results);
  }
  return fails;
}
