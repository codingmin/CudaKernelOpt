#include "relu/ReluKernels.h"

void LaunchReluOpt1(const float* x, float* y, int n) {
  LaunchReluV2Float4(x, y, n);
}
