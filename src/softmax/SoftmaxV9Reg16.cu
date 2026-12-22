#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace softmax_detail {

template <typename E>
void LaunchV9(const float* x, float* y, int rows, int cols) {
  if (cols > kReg16MaxCols || (cols & 3) != 0 || !Aligned16(x) || !Aligned16(y)) {
    LaunchV7<E>(x, y, rows, cols);
    return;
  }
  LaunchReg<E>(x, y, rows, cols, true);
}

template void LaunchV9<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV9Reg16(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV9<softmax_detail::ExpStd>(x, y, rows, cols);
}
