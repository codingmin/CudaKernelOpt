add_library(gemm_kernels STATIC
  GemmG0Naive.cu
  GemmG1Smem.cu
  GemmG2Dbuf.cu
  GemmG3Streamk.cu
)

target_include_directories(gemm_kernels
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)

add_library(gemm_common STATIC
  GemmCommon.cpp
)

target_include_directories(gemm_common
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(gemm_common
  PUBLIC gemm_kernels CUDA::cudart CUDA::cublas
)

add_executable(gemm GemmMain.cpp)
target_link_libraries(gemm
  PRIVATE gemm_common
)

add_executable(gemm_bench GemmBenchMain.cpp)
target_link_libraries(gemm_bench
  PRIVATE gemm_common
)

set_target_properties(gemm gemm_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
