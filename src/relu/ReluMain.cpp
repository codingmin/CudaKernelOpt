#include "relu/ReluCommon.h"

#include <cstdio>
#include <exception>

int main(int argc, char** argv) {
  try {
    Args args = ParseArgs(argc, argv);
    int fails = 0;
    for (const ReluShape& shape : ReluShapes()) {
      ReluCase relu;
      relu.Init(static_cast<int>(shape.n));
      fails += RunOpCase(relu, "relu", shape.name, args);
    }
    return fails;
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
