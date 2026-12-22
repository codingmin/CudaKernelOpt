#include "softmax/SoftmaxKernels.h"

#include "softmax/SoftmaxDetail.cuh"

namespace softmax_detail {

template <typename E>
void LaunchV12(const float* x, float* y, int rows, int cols) {
  if (cols <= kWarpMaxCols) {
    LaunchV7<E>(x, y, rows, cols);
    return;
  }
  if (cols > kReg16MaxCols) {
    LaunchV11<E>(x, y, rows, cols);
    return;
  }
  const bool vec = ((cols & 3) == 0) && Aligned16(x) && Aligned16(y);
  LaunchReg<E>(x, y, rows, cols, vec);
}

template void LaunchV12<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV12RegScalar(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV12<softmax_detail::ExpStd>(x, y, rows, cols);
}
