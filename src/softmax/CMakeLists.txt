add_library(softmax_kernels STATIC
  SoftmaxV0Naive.cu
  SoftmaxV1Smem.cu
  SoftmaxV2RegFloat4.cu
  SoftmaxV3Online.cu
  SoftmaxV4Warp.cu
  SoftmaxV5Fastexp.cu
  SoftmaxV6Split.cu
  SoftmaxV7WarpFloat4.cu
  SoftmaxV8Split2.cu
  SoftmaxV9Reg16.cu
  SoftmaxV10L2tile.cu
  SoftmaxV11TileFused.cu
  SoftmaxV12RegScalar.cu
  SoftmaxV13WarpMulti.cu
  SoftmaxV14WarpInterleave.cu
  SoftmaxV15WarpExact.cu
  SoftmaxV16RegInterleave.cu
  SoftmaxOpt1.cu
  SoftmaxRef.cu
)

target_include_directories(softmax_kernels
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(softmax_kernels
  PUBLIC CUDA::cudart
)

if(CUDAKERNELOPTEXERCISE_HAS_CUDNN)
  target_compile_definitions(softmax_kernels PUBLIC CUDAKERNELOPTEXERCISE_HAS_CUDNN)
  target_link_libraries(softmax_kernels PUBLIC cudnn_handle)
endif()

if(CUDAKERNELOPTEXERCISE_HAS_CUB)
  target_compile_definitions(softmax_kernels PUBLIC CUDAKERNELOPTEXERCISE_HAS_CUB)
  target_link_libraries(softmax_kernels PUBLIC CudaKernelOptExercise::cccl)
endif()

add_library(softmax_common STATIC
  SoftmaxCommon.cpp
)

target_include_directories(softmax_common
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(softmax_common
  PUBLIC softmax_kernels
)

add_executable(softmax SoftmaxMain.cpp)
target_link_libraries(softmax
  PRIVATE softmax_common
)

add_executable(softmax_bench SoftmaxBenchMain.cpp)
target_link_libraries(softmax_bench
  PRIVATE softmax_common
)

set_target_properties(softmax softmax_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

reference_rpath(softmax softmax_bench)
