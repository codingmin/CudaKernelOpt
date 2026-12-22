#ifndef CUDAKERNELOPTEXERCISE_SOFTMAX_KERNELS_H_
#define CUDAKERNELOPTEXERCISE_SOFTMAX_KERNELS_H_

void LaunchSoftmaxV0Naive(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV1Smem(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV2RegFloat4(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV3Online(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV4Warp(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV5Fastexp(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV6Split(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV7WarpFloat4(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV8Split2(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV9Reg16(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV10L2tile(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV11TileFused(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV12RegScalar(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV13WarpMulti(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV14WarpInterleave(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV15WarpExact(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxV16RegInterleave(const float* x, float* y, int rows, int cols);
void LaunchSoftmaxOpt1(const float* x, float* y, int rows, int cols);

void LaunchCudnnSoftmax(const float* x, float* y, int rows, int cols);
void LaunchCubSoftmax(const float* x, float* y, int rows, int cols);
void LaunchCopy4(const float* x, float* y, int rows, int cols);

#endif
