#include "gemm/GemmCommon.h"

#include <cstdio>
#include <exception>

namespace {

constexpr int kFixedMnk = 1024;

}

int main(int argc, char**) {
  if (argc > 1) {
    fprintf(stderr, "gemm takes no arguments; use build/gemm_bench for other sizes or --profile\n");
    return 1;
  }
  try {
    CublasHandle handle;
    Args args;
    PrintHeader(args);
    GemmCase gemm;
    gemm.Init(handle.Get(), kFixedMnk, kFixedMnk, kFixedMnk);
    int fails = RunCase(gemm, args);
    return fails;
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
