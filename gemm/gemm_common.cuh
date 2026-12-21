#pragma once
#include "../common/bench.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <functional>
#include <string>
#include <vector>
#include "kernels.cuh"

struct KDef
{
    const char *name;
    std::function<void()> fn;
    double tol = 2e-6;
};

struct KResult
{
    bool ok = true;
    double relerr = 0;
};

inline bool is_reference(const KDef &k) { return k.name[0] == 'c'; }

inline cublasHandle_t create_handle()
{
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
        return nullptr;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    return h;
}

struct GemmCase
{
    cublasHandle_t handle = nullptr;
    float *A = nullptr, *B = nullptr, *C = nullptr, *Cref = nullptr;
    int M = 0, N = 0, K = 0;
    double relerr = 0;

    void init(cublasHandle_t h, int m, int n, int k)
    {
        handle = h;
        M = m;
        N = n;
        K = k;
        size_t na = (size_t)M * K, nb = (size_t)K * N, nc = (size_t)M * N;
        CUDA_CHECK(cudaMalloc(&A, na * 4));
        CUDA_CHECK(cudaMalloc(&B, nb * 4));
        CUDA_CHECK(cudaMalloc(&C, nc * 4));
        CUDA_CHECK(cudaMalloc(&Cref, nc * 4));
        std::vector<float> buf(na > nb ? na : nb);
        auto upload = [&](float *d, size_t cnt, unsigned seed)
        {
            fill_random(buf, seed);
            for (size_t i = 0; i < cnt; ++i)
                buf[i] = __half2float(__float2half_rn(buf[i]));
            CUDA_CHECK(cudaMemcpy(d, buf.data(), cnt * 4, cudaMemcpyHostToDevice));
        };
        upload(A, na, 3);
        upload(B, nb, 4);
        cublas_sgemm(Cref);
        CUDA_CHECK(cudaGetLastError());
    }

    void destroy()
    {
        cudaFree(A);
        cudaFree(B);
        cudaFree(C);
        cudaFree(Cref);
        A = B = C = Cref = nullptr;
        M = N = K = 0;
    }

    void cublas_sgemm(float *out) const
    {
        float al = 1.f, be = 0.f;
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &al, B, N, A, K, &be, out, N);
    }

    bool verify(const char *name, double tol)
    {
        size_t n = (size_t)M * N;
        std::vector<float> h(n), r(n);
        CUDA_CHECK(cudaMemcpy(h.data(), C, n * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r.data(), Cref, n * 4, cudaMemcpyDeviceToHost));
        double maxerr = 0, refmax = 1e-9;
        for (size_t i = 0; i < n; ++i)
        {
            maxerr = fmax(maxerr, fabs((double)h[i] - (double)r[i]));
            refmax = fmax(refmax, fabs((double)r[i]));
        }
        relerr = maxerr / refmax;
        if (!(relerr < tol))
        {
            fprintf(stderr, "%s: max abs err %.4g (rel %.3g > %.1g)\n", name, maxerr, relerr, tol);
            return false;
        }
        return true;
    }

    std::vector<KDef> kernels() const
    {
        std::vector<KDef> ks;
        ks.push_back({"g0_naive", [this]
                      { launch_g0_naive(A, B, C, M, N, K); }, 1e-5});
        ks.push_back({"cublasSgemm", [this]
                      { cublas_sgemm(C); }, 1e-5});
        return ks;
    }
};

inline std::vector<const KDef *> select_kernels(const Args &args, const std::vector<KDef> &ks)
{
    std::vector<const KDef *> sel;
    for (auto &k : ks)
        if (kernel_selected(args, k.name))
            sel.push_back(&k);
    return sel;
}

inline int verify_kernels(GemmCase &g, const std::vector<const KDef *> &sel, std::vector<KResult> &res)
{
    res.assign(sel.size(), KResult());
    int fails = 0;
    for (size_t i = 0; i < sel.size(); ++i)
    {
        if (is_reference(*sel[i]))
            continue;
        CUDA_CHECK(cudaMemset(g.C, 0, (size_t)g.M * g.N * 4));
        sel[i]->fn();
        CUDA_CHECK(cudaGetLastError());
        res[i].ok = g.verify(sel[i]->name, sel[i]->tol);
        res[i].relerr = g.relerr;
        fails += !res[i].ok;
    }
    return fails;
}

inline void print_header(const Args &args)
{
    if (!args.csv)
        printf("%-26s %6s %11s %11s %9s %6s %9s %4s\n", "kernel", "N", "med_ms", "min_ms", "TFLOPS", "spread", "relerr", "ok");
}

inline void bench_kernels(GemmCase &g, const Args &args, const std::vector<const KDef *> &sel, const std::vector<KResult> &res)
{
    int rounds = opt_int(args, "--rounds", 1);
    double tflop = 2.0 * g.M * g.N * g.K / 1e12;
    std::vector<Timing> best(sel.size());
    std::vector<double> worst(sel.size(), 0.0);
    for (int r = 0; r < rounds; ++r)
        for (size_t i = 0; i < sel.size(); ++i)
        {
            Timing t = time_launch(sel[i]->fn, args.warmup, args.iters);
            if (r == 0 || t.med_ms < best[i].med_ms)
                best[i] = t;
            worst[i] = fmax(worst[i], t.med_ms);
        }
    for (size_t i = 0; i < sel.size(); ++i)
    {
        double tflops = tflop / (best[i].med_ms * 1e-3);
        double spread = worst[i] / best[i].med_ms;
        KResult kr = i < res.size() ? res[i] : KResult();
        if (args.csv)
            printf("gemm,%s,%d,%.5f,%.5f,%.2f,%d,%.2f,%.2e\n", sel[i]->name, g.M, best[i].med_ms, best[i].min_ms, tflops, (int)kr.ok, spread, kr.relerr);
        else
            printf("%-26s %6d %11.4f %11.4f %9.2f %6.2f %9.2e %4s\n", sel[i]->name, g.M, best[i].med_ms, best[i].min_ms, tflops, spread,
                   kr.relerr, kr.ok ? "ok" : "BAD");
    }
}

inline int run_case(GemmCase &g, const Args &args)
{
    std::vector<KDef> ks = g.kernels();
    std::vector<const KDef *> sel = select_kernels(args, ks);
    std::vector<KResult> res;
    int fails = 0;
    if (args.check && !args.profile)
        fails = verify_kernels(g, sel, res);
    if (args.profile)
        for (auto k : sel)
        {
            if (!is_reference(*k))
                CUDA_CHECK(cudaMemset(g.C, 0, (size_t)g.M * g.N * 4));
            k->fn();
            CUDA_CHECK(cudaGetLastError());
        }
    else
        bench_kernels(g, args, sel, res);
    return fails;
}
