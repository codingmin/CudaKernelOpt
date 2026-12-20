#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#define CUDA_CHECK(x)                                                              \
    do {                                                                           \
        cudaError_t e = (x);                                                       \
        if (e != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e),     \
                    __FILE__, __LINE__);                                           \
            exit(1);                                                               \
        }                                                                          \
    } while (0)

struct Timing {
    double med_ms, min_ms, mean_ms;
};

inline Timing time_launch(const std::function<void()>& launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<cudaEvent_t> ev(iters + 1);
    for (auto& e : ev) cudaEventCreate(&e);
    std::vector<float> ms(iters);
    cudaEventRecord(ev[0]);
    for (int i = 0; i < iters; ++i) {
        launch();
        cudaEventRecord(ev[i + 1]);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < iters; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
    for (auto& e : ev) cudaEventDestroy(e);
    std::vector<float> s = ms;
    std::sort(s.begin(), s.end());
    Timing t;
    t.med_ms = s[iters / 2];
    t.min_ms = s[0];
    double sum = 0;
    for (float v : ms) sum += v;
    t.mean_ms = sum / iters;
    return t;
}

struct Args {
    std::string kernels = "all";
    std::vector<long> sizes;
    int iters = 30;
    int warmup = 5;
    bool profile = false;
    bool csv = false;
    int check = 1;
    std::vector<std::pair<std::string, std::string>> opts;  // 其它 --key value 选项
};

inline int opt_int(const Args& a, const char* key, int def) {
    for (auto& kv : a.opts)
        if (kv.first == key) return atoi(kv.second.c_str());
    return def;
}

inline double opt_double(const Args& a, const char* key, double def) {
    for (auto& kv : a.opts)
        if (kv.first == key) return atof(kv.second.c_str());
    return def;
}

inline Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (k == "--kernels" || k == "-k") a.kernels = next();
        else if (k == "--sizes" || k == "-s") {
            std::string s = next();
            size_t p = 0;
            while (p < s.size()) {
                size_t c = s.find(',', p);
                if (c == std::string::npos) c = s.size();
                a.sizes.push_back(atol(s.substr(p, c - p).c_str()));
                p = c + 1;
            }
        }
        else if (k == "--iters") a.iters = atoi(next().c_str());
        else if (k == "--warmup") a.warmup = atoi(next().c_str());
        else if (k == "--profile") a.profile = true;
        else if (k == "--csv") a.csv = true;
        else if (k == "--nocheck") a.check = 0;
        else if (k.rfind("--", 0) == 0) a.opts.emplace_back(k, next());
        else { fprintf(stderr, "unknown arg %s\n", argv[i]); exit(1); }
    }
    return a;
}

inline bool kernel_selected(const Args& a, const char* name) {
    if (a.kernels == "all") return true;
    size_t p = 0;
    while (p <= a.kernels.size()) {
        size_t c = a.kernels.find(',', p);
        if (c == std::string::npos) c = a.kernels.size();
        std::string one = a.kernels.substr(p, c - p);
        if (one == name) return true;
        p = c + 1;
    }
    return false;
}

inline void fill_random(std::vector<float>& h, unsigned seed = 1) {
    unsigned x = seed * 2654435761u + 12345u;
    for (auto& v : h) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        v = (int)(x % 2001) * 0.001f - 1.0f;
    }
}
