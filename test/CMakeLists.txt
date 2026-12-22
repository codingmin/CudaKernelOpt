find_package(GTest REQUIRED)

add_executable(CudaKernelOptExerciseTests
  main.cpp
  common/test_Bench.cpp
  common/test_DeviceBuffer.cpp
  common/test_OpBench.cpp
  gemm/test_GemmCommon.cpp
  gemm/test_GemmKernels.cpp
  relu/test_ReluCommon.cpp
  relu/test_ReluKernels.cpp
  softmax/test_SoftmaxCommon.cpp
  softmax/test_SoftmaxKernels.cpp
)

target_include_directories(CudaKernelOptExerciseTests PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/test
)
target_link_libraries(CudaKernelOptExerciseTests PRIVATE
  GTest::gtest gemm_common relu_common softmax_common CUDA::cudart CUDA::cublas
)
add_test(NAME CudaKernelOptExerciseTests COMMAND CudaKernelOptExerciseTests)

reference_rpath(CudaKernelOptExerciseTests)
