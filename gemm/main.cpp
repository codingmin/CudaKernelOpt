#include "gemm_common.cuh"

int main(int argc, char **argv)
{
    if (argc > 1)
    {
        fprintf(stderr, "gemm 不接受参数，其它规模或 --profile 请用 build/bin/test_gemm\n");
        return 1;
    }
    cublasHandle_t handle = create_handle();
    if (!handle)
    {
        fprintf(stderr, "cublasCreate failed\n");
        return 1;
    }
    Args args;
    print_header(args);
    GemmCase g;
    g.init(handle, 1024, 1024, 1024);
    int fails = run_case(g, args);
    g.destroy();
    cublasDestroy(handle);
    return fails;
}
