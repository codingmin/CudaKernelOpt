#include "softmax/SoftmaxKernels.h"

#include <algorithm>

#include "softmax/SoftmaxDetail.cuh"

namespace {

constexpr size_t kTileBytes = size_t(8) << 20;

}  // namespace

namespace softmax_detail {

template <typename E>
void LaunchV10(const float* x, float* y, int rows, int cols) {
  if (cols <= kReg16MaxCols) {
    LaunchV9<E>(x, y, rows, cols);
    return;
  }
  const int chunks = (cols + kSplitChunk - 1) / kSplitChunk;
  const int tile_rows = int(std::max<size_t>(1, kTileBytes / (size_t(cols) * sizeof(float))));
  const size_t nb_tile = size_t(tile_rows) * chunks;
  float* ws = SplitWorkspace(2 * nb_tile + 2 * size_t(tile_rows));
  float* pm = ws;
  float* ps = pm + nb_tile;
  float* rm = ps + nb_tile;
  float* rs = rm + tile_rows;
  for (int r0 = 0; r0 < rows; r0 += tile_rows) {
    const int nr = std::min(tile_rows, rows - r0);
    const size_t nb = size_t(nr) * chunks;
    const float* xs = x + size_t(r0) * cols;
    float* ys = y + size_t(r0) * cols;
    LaunchSplitPartial<E>(xs, cols, chunks, nb, pm, ps);
    LaunchSplitCombine(pm, ps, chunks, nr, rm, rs);
    LaunchSplitWrite<E>(xs, ys, cols, chunks, nb, rm, rs);
  }
}

template void LaunchV10<ExpStd>(const float*, float*, int, int);

}  // namespace softmax_detail

void LaunchSoftmaxV10L2tile(const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  softmax_detail::LaunchV10<softmax_detail::ExpStd>(x, y, rows, cols);
}
