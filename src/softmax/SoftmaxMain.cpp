#include "softmax/SoftmaxCommon.h"

#include <cstdio>
#include <exception>

int main(int argc, char** argv) {
  try {
    Args args = ParseArgs(argc, argv);
    int fails = 0;
    for (const SoftmaxShape& shape : SoftmaxShapes()) {
      SoftmaxCase softmax;
      softmax.Init(shape.rows, shape.cols);
      fails += RunOpCase(softmax, "softmax", shape.name, args);
    }
    return fails;
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
