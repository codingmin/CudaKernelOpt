#include "../common/bench.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <functional>
#include <string>
#include <vector>

// C[M x N] = A[M x K] * B[K x N]，全部行主序，FP32。

// g0: 一线程算一个输出，直接读全局内存。
__global__ void g0_naive(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

static float *g_A, *g_B, *g_C, *g_Cref;
static int g_M, g_N, g_K;
static cublasHandle_t g_handle;
static double g_relerr = 0;  // verify() 记录的最大相对误差（最大绝对误差 / 参考结果最大值）

static bool verify(const char* name, double tol) {
    size_t n = (size_t)g_M * g_N;
    std::vector<float> h(n), r(n);
    CUDA_CHECK(cudaMemcpy(h.data(), g_C, n * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.data(), g_Cref, n * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0, refmax = 1e-9;
    for (size_t i = 0; i < n; ++i) {
        maxerr = fmax(maxerr, fabs((double)h[i] - (double)r[i]));
        refmax = fmax(refmax, fabs((double)r[i]));
    }
    g_relerr = maxerr / refmax;
    if (!(g_relerr < tol)) {
        fprintf(stderr, "%s: max abs err %.4g (rel %.3g > %.1g)\n", name, maxerr, g_relerr, tol);
        return false;
    }
    return true;
}

static void cublas_sgemm(float* out) {
    // cuBLAS 按列主序：把行主序 C[N x M]^T = (B^T x A^T) 当成列主序来算
    float al = 1.f, be = 0.f;
    cublasSgemm(g_handle, CUBLAS_OP_N, CUBLAS_OP_N, g_N, g_M, g_K, &al, g_B, g_N, g_A, g_K, &be, out, g_N);
}

struct KDef {
    const char* name;
    std::function<void()> fn;
    double tol = 2e-6;
};

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    if (args.sizes.empty()) args.sizes = {512, 2048, 4096};
    int mnk_fixed = opt_int(args, "--mnk", 0);
    if (mnk_fixed) args.sizes = {mnk_fixed};
    int rounds = opt_int(args, "--rounds", 3);  // 多轮交错计时，取最好的一轮（屏蔽桌面负载的突发干扰）
    if (cublasCreate(&g_handle) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 1; }
    cublasSetMathMode(g_handle, CUBLAS_DEFAULT_MATH);  // FP32 GEMM 不使用 TF32
    if (!args.csv)
        printf("%-26s %6s %11s %11s %9s %6s %9s %4s\n", "kernel", "N", "med_ms", "min_ms", "TFLOPS", "spread", "relerr", "ok");

    for (long sz : args.sizes) {
        int M = g_M = opt_int(args, "--m", (int)sz), N = g_N = opt_int(args, "--n", (int)sz), K = g_K = opt_int(args, "--k", (int)sz);
        size_t na = (size_t)M * K, nb = (size_t)K * N, nc = (size_t)M * N;
        CUDA_CHECK(cudaMalloc(&g_A, na * 4));
        CUDA_CHECK(cudaMalloc(&g_B, nb * 4));
        CUDA_CHECK(cudaMalloc(&g_C, nc * 4));
        CUDA_CHECK(cudaMalloc(&g_Cref, nc * 4));
        // 输入先四舍五入到 FP16 再存成 float：每个数在 FP16 下精确可表示，kernel 与参考之间的误差只来自乘加顺序
        std::vector<float> h(na > nb ? na : nb);
        auto upload = [&](float* d, size_t n, unsigned seed) {
            fill_random(h, seed);
            for (size_t i = 0; i < n; ++i) h[i] = __half2float(__float2half_rn(h[i]));
            CUDA_CHECK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
        };
        upload(g_A, na, 3);
        upload(g_B, nb, 4);
        cublas_sgemm(g_Cref);
        CUDA_CHECK(cudaGetLastError());
        double tflop = 2.0 * M * N * K / 1e12;

        std::vector<KDef> ks;
        ks.push_back({"g0_naive", [&] { g0_naive<<<dim3((N + 31) / 32, (M + 7) / 8), dim3(32, 8)>>>(g_A, g_B, g_C, M, N, K); }, 1e-5});
        ks.push_back({"cublasSgemm", [&] { cublas_sgemm(g_C); }, 1e-5});

        std::vector<const KDef*> sel;
        for (auto& k : ks)
            if (kernel_selected(args, k.name)) sel.push_back(&k);

        // 校验（每个 kernel 一次）
        std::vector<bool> ok(sel.size(), true);
        std::vector<double> err(sel.size(), 0.0);
        if (args.check && !args.profile)
            for (size_t i = 0; i < sel.size(); ++i) {
                if (sel[i]->name[0] == 'c') continue;  // cublas* 自己就是参考
                CUDA_CHECK(cudaMemset(g_C, 0, nc * 4));
                sel[i]->fn();
                CUDA_CHECK(cudaGetLastError());
                ok[i] = verify(sel[i]->name, sel[i]->tol);
                err[i] = g_relerr;
            }

        if (args.profile) {
            for (auto k : sel) {
                if (std::string(k->name) != "cublasSgemm") CUDA_CHECK(cudaMemset(g_C, 0, nc * 4));
                k->fn();
                CUDA_CHECK(cudaGetLastError());
            }
        } else {
            std::vector<Timing> best(sel.size());
            std::vector<double> worst(sel.size(), 0.0);
            for (int r = 0; r < rounds; ++r)
                for (size_t i = 0; i < sel.size(); ++i) {
                    Timing t = time_launch(sel[i]->fn, args.warmup, args.iters);
                    if (r == 0 || t.med_ms < best[i].med_ms) best[i] = t;
                    worst[i] = fmax(worst[i], t.med_ms);
                }
            for (size_t i = 0; i < sel.size(); ++i) {
                double tflops = tflop / (best[i].med_ms * 1e-3);
                double spread = worst[i] / best[i].med_ms;
                if (args.csv)
                    printf("gemm,%s,%d,%.5f,%.5f,%.2f,%d,%.2f,%.2e\n", sel[i]->name, M, best[i].med_ms, best[i].min_ms, tflops, (int)ok[i], spread, err[i]);
                else
                    printf("%-26s %6d %11.4f %11.4f %9.2f %6.2f %9.2e %4s\n", sel[i]->name, M, best[i].med_ms, best[i].min_ms, tflops, spread,
                           err[i], ok[i] ? "ok" : "BAD");
            }
        }
        cudaFree(g_A); cudaFree(g_B); cudaFree(g_C); cudaFree(g_Cref);
    }
    cublasDestroy(g_handle);
    return 0;
}
