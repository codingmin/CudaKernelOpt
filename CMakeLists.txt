cmake_minimum_required(VERSION 3.24)

# 默认按本机显卡的架构编译（nvcc -arch=native，只生成这一种架构的 SASS、不含 PTX）；构建机上没有显卡（容器、CI）或要指定架构时，用 -DCMAKE_CUDA_ARCHITECTURES=<架构> 覆盖。
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(CudaKernelOptExercise LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
# Release 默认是 -O3 -DNDEBUG；追加 -lineinfo 让 ncu 能把 SASS 对应回源码行
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -lineinfo")

find_package(CUDAToolkit REQUIRED)

# 可执行文件直接输出到 build/（build/gemm），不按子目录分层
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

add_subdirectory(Gemm)
