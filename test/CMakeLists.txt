find_package(GTest REQUIRED)

add_executable(CudaKernelOptExerciseTests
  main.cpp
  common/test_Bench.cpp
  gemm/test_GemmCommon.cpp
  gemm/test_GemmKernels.cpp
)

target_include_directories(CudaKernelOptExerciseTests PRIVATE
  ${CMAKE_SOURCE_DIR}/src
  ${CMAKE_SOURCE_DIR}/test
)
target_link_libraries(CudaKernelOptExerciseTests PRIVATE
  GTest::gtest gemm_common CUDA::cudart CUDA::cublas
)
add_test(NAME CudaKernelOptExerciseTests COMMAND CudaKernelOptExerciseTests)
