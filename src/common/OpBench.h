#ifndef CUDAKERNELOPTEXERCISE_OP_BENCH_H_
#define CUDAKERNELOPTEXERCISE_OP_BENCH_H_

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "common/Bench.h"
#include "common/CudaCheck.h"

struct OpKernelDef {
  const char* name;
  std::function<void()> fn;
  double tol = 2e-6;
  bool is_ref = false;
  bool check = true;
};

struct OpKernelResult {
  bool ok = true;
  double rel_err = 0;
};

struct OpMetric {
  const char* label;
  double value;
};

inline std::vector<const OpKernelDef*> SelectOpKernels(const Args& args,
                                                       const std::vector<OpKernelDef>& kernels) {
  std::vector<const OpKernelDef*> selected;
  for (const OpKernelDef& def : kernels) {
    if (KernelSelected(args, def.name)) {
      selected.push_back(&def);
    }
  }
  return selected;
}

template <typename Case>
int VerifyOpKernels(Case& op, const std::vector<const OpKernelDef*>& selected,
                    std::vector<OpKernelResult>& results) {
  results.assign(selected.size(), OpKernelResult{});
  int fails = 0;
  for (size_t i = 0; i < selected.size(); ++i) {
    if (selected[i]->is_ref || !selected[i]->check) {
      continue;
    }
    op.ClearOutput();
    selected[i]->fn();
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
    results[i].ok = op.Verify(selected[i]->name, selected[i]->tol);
    results[i].rel_err = op.RelErr();
    fails += results[i].ok ? 0 : 1;
  }
  return fails;
}

template <typename Case>
void PrintOpHeader(const Args& args, const Case& op) {
  if (args.csv) {
    return;
  }
  printf("%-18s %-22s %11s %11s", "kernel", "shape", "med_ms", "min_ms");
  for (const OpMetric& metric : op.Metric()) {
    printf(" %9s", metric.label);
  }
  printf(" %6s %9s %4s\n", "spread", "relerr", "ok");
}

template <typename Case>
void BenchOpKernels(Case& op, const char* op_name, const char* shape_label, const Args& args,
                    const std::vector<const OpKernelDef*>& selected,
                    const std::vector<OpKernelResult>& results) {
  int rounds = OptInt(args, "--rounds", 1);
  if (rounds < 1) {
    throw std::invalid_argument("--rounds must be >= 1");
  }
  std::vector<OpMetric> metrics = op.Metric();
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
  for (size_t i = 0; i < selected.size(); ++i) {
    OpKernelResult result = i < results.size() ? results[i] : OpKernelResult{};
    double spread = worst[i] / best[i].med_ms;
    if (args.csv) {
      printf("%s,%s,%s,%.5f,%.5f", op_name, shape_label, selected[i]->name, best[i].med_ms,
             best[i].min_ms);
      for (const OpMetric& metric : metrics) {
        printf(",%.2f", metric.value / best[i].med_ms);
      }
      printf(",%d,%.2f,%.2e\n", result.ok ? 1 : 0, spread, result.rel_err);
    } else {
      printf("%-18s %-22s %11.4f %11.4f", selected[i]->name, shape_label, best[i].med_ms,
             best[i].min_ms);
      for (const OpMetric& metric : metrics) {
        printf(" %9.2f", metric.value / best[i].med_ms);
      }
      printf(" %6.2f %9.2e %4s\n", spread, result.rel_err, result.ok ? "ok" : "BAD");
    }
  }
}

template <typename Case>
int RunOpCase(Case& op, const char* op_name, const char* shape_label, const Args& args) {
  PrintOpHeader(args, op);
  std::vector<OpKernelDef> kernels = op.Kernels();
  std::vector<const OpKernelDef*> selected = SelectOpKernels(args, kernels);
  std::vector<OpKernelResult> results;
  int fails = 0;
  if (args.check && !args.profile) {
    fails = VerifyOpKernels(op, selected, results);
  }
  if (args.profile) {
    for (const OpKernelDef* def : selected) {
      if (!def->is_ref && def->check) {
        op.ClearOutput();
      }
      def->fn();
      CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaGetLastError());
    }
  } else {
    BenchOpKernels(op, op_name, shape_label, args, selected, results);
  }
  return fails;
}

#endif
