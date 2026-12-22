#ifndef CUDAKERNELOPTEXERCISE_GEMM_KERNELS_H_
#define CUDAKERNELOPTEXERCISE_GEMM_KERNELS_H_

void LaunchG0Naive(const float* a, const float* b, float* c, int m, int n, int k);
void LaunchG1Smem(const float* a, const float* b, float* c, int m, int n, int k);
void LaunchG2Dbuf(const float* a, const float* b, float* c, int m, int n, int k);
void LaunchG3Streamk(const float* a, const float* b, float* c, int m, int n, int k);

#endif
