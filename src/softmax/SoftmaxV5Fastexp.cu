#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

void LaunchSoftmaxV5Fastexp(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV4<softmax_detail::ExpFast>(x, y, rows, cols);
}
