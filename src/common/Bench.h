#ifndef CUDAKERNELOPTEXERCISE_BENCH_H_
#define CUDAKERNELOPTEXERCISE_BENCH_H_

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/CudaCheck.h"

struct Timing {
  double med_ms;
  double min_ms;
  double mean_ms;
};

struct Args {
  std::string kernels = "all";
  std::vector<long> sizes;
  std::vector<std::string> size_labels;
  int iters = 30;
  int warmup = 5;
  bool profile = false;
  bool csv = false;
  bool check = true;
  std::vector<std::pair<std::string, std::string>> opts;
};

inline Timing TimeLaunch(const std::function<void()>& launch, int warmup, int iters) {
  if (iters < 1 || warmup < 0) {
    throw std::invalid_argument("TimeLaunch: iters must be >= 1 and warmup must be >= 0");
  }
  for (int i = 0; i < warmup; ++i) {
    launch();
  }
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<cudaEvent_t> events(iters + 1);
  for (auto& event : events) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaEventCreate(&event));
  }
  std::vector<float> ms(iters);
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaEventRecord(events[0]));
  for (int i = 0; i < iters; ++i) {
    launch();
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaEventRecord(events[i + 1]));
  }
  CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaDeviceSynchronize());
  for (int i = 0; i < iters; ++i) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaEventElapsedTime(&ms[i], events[i], events[i + 1]));
  }
  for (auto& event : events) {
    CUDAKERNELOPTEXERCISE_CUDA_CHECK(cudaEventDestroy(event));
  }
  std::vector<float> sorted = ms;
  std::sort(sorted.begin(), sorted.end());
  double sum = 0;
  for (float value : ms) {
    sum += value;
  }
  return {sorted[iters / 2], sorted[0], sum / iters};
}

inline int OptInt(const Args& args, const char* key, int default_value) {
  for (const auto& kv : args.opts) {
    if (kv.first == key) {
      return std::atoi(kv.second.c_str());
    }
  }
  return default_value;
}

inline double OptDouble(const Args& args, const char* key, double default_value) {
  for (const auto& kv : args.opts) {
    if (kv.first == key) {
      return std::atof(kv.second.c_str());
    }
  }
  return default_value;
}

inline Args ParseArgs(int argc, char** argv) {
  Args args;
  auto next = [&](int& i) { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    if (key == "--kernels" || key == "-k") {
      args.kernels = next(i);
    } else if (key == "--sizes" || key == "-s") {
      std::string value = next(i);
      size_t pos = 0;
      while (pos < value.size()) {
        size_t comma = value.find(',', pos);
        if (comma == std::string::npos) {
          comma = value.size();
        }
        std::string token = value.substr(pos, comma - pos);
        args.sizes.push_back(std::atol(token.c_str()));
        args.size_labels.push_back(token);
        pos = comma + 1;
      }
    } else if (key == "--iters") {
      args.iters = std::atoi(next(i).c_str());
    } else if (key == "--warmup") {
      args.warmup = std::atoi(next(i).c_str());
    } else if (key == "--profile") {
      args.profile = true;
    } else if (key == "--csv") {
      args.csv = true;
    } else if (key == "--nocheck") {
      args.check = false;
    } else if (key.rfind("--", 0) == 0) {
      args.opts.emplace_back(key, next(i));
    } else {
      throw std::invalid_argument("unknown arg " + key);
    }
  }
  return args;
}

inline bool KernelSelected(const Args& args, const char* name) {
  if (args.kernels == "all") {
    return true;
  }
  size_t pos = 0;
  while (pos <= args.kernels.size()) {
    size_t comma = args.kernels.find(',', pos);
    if (comma == std::string::npos) {
      comma = args.kernels.size();
    }
    if (args.kernels.substr(pos, comma - pos) == name) {
      return true;
    }
    pos = comma + 1;
  }
  return false;
}

inline void FillRandom(std::vector<float>& values, unsigned seed = 1) {
  unsigned x = seed * 2654435761u + 12345u;
  for (auto& value : values) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    value = static_cast<int>(x % 2001) * 0.001f - 1.0f;
  }
}

#endif
