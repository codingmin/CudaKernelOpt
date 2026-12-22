#include "gemm/GemmCommon.h"

#include <cstdio>
#include <exception>

namespace {

constexpr long kDefaultSize = 4096;

}

int main(int argc, char** argv) {
  try {
    Args args = ParseArgs(argc, argv);
    if (args.sizes.empty()) {
      args.sizes = {kDefaultSize};
    }
    int mnk = OptInt(args, "--mnk", 0);
    if (mnk > 0) {
      args.sizes = {mnk};
    }
    CublasHandle handle;
    PrintHeader(args);
    int fails = 0;
    for (long size : args.sizes) {
      GemmCase gemm;
      gemm.Init(handle.Get(), OptInt(args, "--m", static_cast<int>(size)),
                OptInt(args, "--n", static_cast<int>(size)),
                OptInt(args, "--k", static_cast<int>(size)));
      fails += RunCase(gemm, args);
    }
    return fails;
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
