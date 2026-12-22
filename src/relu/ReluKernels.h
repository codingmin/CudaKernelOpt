#ifndef CUDAKERNELOPTEXERCISE_RELU_KERNELS_H_
#define CUDAKERNELOPTEXERCISE_RELU_KERNELS_H_

void LaunchReluV0Naive(const float* x, float* y, int n);
void LaunchReluV1Fmaxf(const float* x, float* y, int n);
void LaunchReluV2Float4(const float* x, float* y, int n);
void LaunchReluV3Gridstride(const float* x, float* y, int n);
void LaunchReluV4Ilp4(const float* x, float* y, int n);
void LaunchReluV5Streaming(const float* x, float* y, int n);
void LaunchReluOpt1(const float* x, float* y, int n);

void LaunchReluScalar(const float* x, float* y, int n);
int ReluGridBlocks256();

void LaunchCudnnRelu(const float* x, float* y, int n);
void LaunchThrustRelu(const float* x, float* y, int n);
void LaunchCubRelu(const float* x, float* y, int n);
void LaunchCopy4(const float* x, float* y, int n);
void LaunchMemcpy(const float* x, float* y, int n);

#endif
