add_library(gemm_kernels kernels.cu)

add_executable(gemm main.cpp)
target_link_libraries(gemm gemm_kernels CUDA::cudart CUDA::cublas)

add_executable(test_gemm testMain.cpp)
target_link_libraries(test_gemm gemm_kernels CUDA::cudart CUDA::cublas)
add_test(NAME gemm COMMAND test_gemm)
