add_library(relu_kernels STATIC
  ReluV0Naive.cu
  ReluV1Fmaxf.cu
  ReluV2Float4.cu
  ReluV3Gridstride.cu
  ReluV4Ilp4.cu
  ReluV5Streaming.cu
  ReluOpt1.cu
  ReluScalar.cu
  ReluRef.cu
)

target_include_directories(relu_kernels
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(relu_kernels
  PUBLIC CUDA::cudart
)

if(CUDAKERNELOPTEXERCISE_HAS_CUDNN)
  target_compile_definitions(relu_kernels PUBLIC CUDAKERNELOPTEXERCISE_HAS_CUDNN)
  target_link_libraries(relu_kernels PUBLIC cudnn_handle)
endif()

if(CUDAKERNELOPTEXERCISE_HAS_CUB)
  target_compile_definitions(relu_kernels PUBLIC CUDAKERNELOPTEXERCISE_HAS_CUB)
  target_link_libraries(relu_kernels PUBLIC CudaKernelOptExercise::cccl)
endif()

add_library(relu_common STATIC
  ReluCommon.cpp
)

target_include_directories(relu_common
  PUBLIC ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(relu_common
  PUBLIC relu_kernels
)

add_executable(relu ReluMain.cpp)
target_link_libraries(relu
  PRIVATE relu_common
)

add_executable(relu_bench ReluBenchMain.cpp)
target_link_libraries(relu_bench
  PRIVATE relu_common
)

set_target_properties(relu relu_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

reference_rpath(relu relu_bench)
