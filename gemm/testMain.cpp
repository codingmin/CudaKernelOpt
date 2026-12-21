#include "gemm_common.cuh"

struct Shape
{
    int M, N, K;
    const char *why;
};
static const Shape kShapes[] = {
    {1, 1, 1, "最小规模"},
    {7, 31, 1, "不足一个 block"},
    {8, 32, 3, "刚好一个 block"},
    {9, 33, 5, "越过 block 边界"},
    {33, 65, 17, "非方阵"},
    {1024, 1024, 1024, "与 main 一致"},
    {4096, 4096, 4096, "大规模"},
};

static int run_matrix(cublasHandle_t handle)
{
    printf("%-16s %-14s %9s %6s  %s\n", "shape", "kernel", "relerr", "result", "note");
    int fails = 0;
    Args args;
    for (const Shape &s : kShapes)
    {
        GemmCase g;
        g.init(handle, s.M, s.N, s.K);
        std::vector<KDef> ks = g.kernels();
        std::vector<const KDef *> sel = select_kernels(args, ks);
        std::vector<KResult> res;
        verify_kernels(g, sel, res);
        char shape[48];
        snprintf(shape, sizeof shape, "%dx%dx%d", s.M, s.N, s.K);
        for (size_t i = 0; i < sel.size(); ++i)
        {
            if (is_reference(*sel[i]))
                continue;
            fails += !res[i].ok;
            printf("%-16s %-14s %9.2e %6s  %s\n", shape, sel[i]->name, res[i].relerr, res[i].ok ? "PASS" : "FAIL", s.why);
        }
        g.destroy();
    }
    printf("%s: %d failure(s)\n", fails ? "FAILED" : "PASSED", fails);
    return fails;
}

static int run_cli(cublasHandle_t handle, int argc, char **argv)
{
    Args args = parse_args(argc, argv);
    if (args.sizes.empty())
        args.sizes = {4096};
    int mnk_fixed = opt_int(args, "--mnk", 0);
    if (mnk_fixed)
        args.sizes = {mnk_fixed};
    print_header(args);
    int fails = 0;
    for (long sz : args.sizes)
    {
        GemmCase g;
        g.init(handle, opt_int(args, "--m", (int)sz), opt_int(args, "--n", (int)sz), opt_int(args, "--k", (int)sz));
        fails += run_case(g, args);
        g.destroy();
    }
    return fails;
}

int main(int argc, char **argv)
{
    cublasHandle_t handle = create_handle();
    if (!handle)
    {
        fprintf(stderr, "cublasCreate failed\n");
        return 1;
    }
    int fails = argc > 1 ? run_cli(handle, argc, argv) : run_matrix(handle);
    cublasDestroy(handle);
    return fails;
}
