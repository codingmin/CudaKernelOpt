#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

void LaunchSoftmaxOpt1(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  using softmax_detail::ExpStd;
  if (cols <= softmax_detail::kWarpMaxCols) {
    softmax_detail::LaunchV7<ExpStd>(x, y, rows, cols);
  } else if (cols <= softmax_detail::kWarpMidMaxCols) {
    softmax_detail::LaunchV15<ExpStd>(x, y, rows, cols);
  } else if (cols <= softmax_detail::kReg16MaxCols) {
    softmax_detail::LaunchV16<ExpStd>(x, y, rows, cols);
  } else {
    softmax_detail::LaunchV11<ExpStd>(x, y, rows, cols);
  }
}
