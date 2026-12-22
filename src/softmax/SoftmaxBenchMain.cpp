#include "softmax/SoftmaxCommon.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

namespace {

constexpr const char* kDefaultShape = "512x128256";

std::pair<int, int> ParseRowsCols(const std::string& token) {
  size_t x = token.find('x');
  int rows = 1;
  int cols = 0;
  if (x == std::string::npos) {
    cols = std::atoi(token.c_str());
  } else {
    rows = std::atoi(token.substr(0, x).c_str());
    cols = std::atoi(token.substr(x + 1).c_str());
  }
  if (rows <= 0 || cols <= 0) {
    throw std::invalid_argument("softmax shape must be rowsxcols, got " + token);
  }
  return {rows, cols};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Args args = ParseArgs(argc, argv);
    if (args.size_labels.empty()) {
      args.size_labels = {kDefaultShape};
    }
    int fails = 0;
    for (const std::string& label : args.size_labels) {
      auto [rows, cols] = ParseRowsCols(label);
      SoftmaxCase softmax;
      softmax.Init(rows, cols);
      fails += RunOpCase(softmax, "softmax", label.c_str(), args);
    }
    return fails;
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
