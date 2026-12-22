#include "relu/ReluCommon.h"

#include <cstdio>
#include <exception>

namespace {

constexpr long kDefaultSize = 1L << 26;

}

int main(int argc, char** argv) {
  try {
    Args args = ParseArgs(argc, argv);
    if (args.sizes.empty()) {
      args.sizes = {kDefaultSize};
    }
    int fails = 0;
    for (long n : args.sizes) {
      ReluCase relu;
      relu.Init(static_cast<int>(n));
      char label[32];
      snprintf(label, sizeof label, "%ld", n);
      fails += RunOpCase(relu, "relu", label, args);
    }
    return fails;
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
