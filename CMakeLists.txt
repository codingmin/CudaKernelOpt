CMAKE_MINIMUM_REQUIRED(VERSION 3.28)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(CudaKernelOptExercise CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -lineinfo")

add_compile_options(
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler>
  $<$<COMPILE_LANGUAGE:CUDA>:-Wall,-Wextra>
)

find_package(CUDAToolkit REQUIRED)

include(${PROJECT_SOURCE_DIR}/cmake/References.cmake)

add_subdirectory(src/common)
add_subdirectory(src/gemm)
add_subdirectory(src/relu)
add_subdirectory(src/softmax)

option(CUDAKERNELOPTEXERCISE_BUILD_TESTS "Build unit tests" ON)
if(CUDAKERNELOPTEXERCISE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()
