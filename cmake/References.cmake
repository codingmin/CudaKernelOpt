include(CheckSourceCompiles)

option(CUDAKERNELOPTEXERCISE_BUILD_REFERENCES
  "Build library reference kernels (cuDNN, CUB, Thrust, CUTLASS) when the library is found" ON)

set(CUDAKERNELOPTEXERCISE_CUDNN_ROOT "${PROJECT_SOURCE_DIR}/third_party/cudnn"
  CACHE PATH "cuDNN root directory containing include/ and lib/")
set(CUDAKERNELOPTEXERCISE_CUTLASS_ROOT "${PROJECT_SOURCE_DIR}/third_party/cutlass"
  CACHE PATH "CUTLASS root directory containing include/")

set(CUDAKERNELOPTEXERCISE_CUDNN_LIB_DIR "")
if(CUDAKERNELOPTEXERCISE_BUILD_REFERENCES
   AND EXISTS "${CUDAKERNELOPTEXERCISE_CUDNN_ROOT}/include/cudnn.h")
  file(GLOB _cudnn_libs "${CUDAKERNELOPTEXERCISE_CUDNN_ROOT}/lib/libcudnn.so*")
  list(SORT _cudnn_libs ORDER DESCENDING COMPARE NATURAL)
  if(_cudnn_libs)
    list(GET _cudnn_libs 0 _cudnn_lib)
    get_filename_component(CUDAKERNELOPTEXERCISE_CUDNN_LIB_DIR "${_cudnn_lib}" DIRECTORY)
    add_library(CudaKernelOptExerciseCudnn UNKNOWN IMPORTED)
    set_target_properties(CudaKernelOptExerciseCudnn PROPERTIES
      IMPORTED_LOCATION "${_cudnn_lib}"
      INTERFACE_INCLUDE_DIRECTORIES "${CUDAKERNELOPTEXERCISE_CUDNN_ROOT}/include")
    add_library(CudaKernelOptExercise::cudnn ALIAS CudaKernelOptExerciseCudnn)
    set(CUDAKERNELOPTEXERCISE_HAS_CUDNN ON)
    message(STATUS "cuDNN reference: ${_cudnn_lib}")
  endif()
endif()
if(NOT CUDAKERNELOPTEXERCISE_HAS_CUDNN)
  message(STATUS "cuDNN reference: not found (CUDAKERNELOPTEXERCISE_CUDNN_ROOT=${CUDAKERNELOPTEXERCISE_CUDNN_ROOT})")
endif()

if(CUDAKERNELOPTEXERCISE_BUILD_REFERENCES
   AND EXISTS "${CUDAKERNELOPTEXERCISE_CUTLASS_ROOT}/include/cutlass/version.h")
  add_library(CudaKernelOptExerciseCutlass INTERFACE)
  target_include_directories(CudaKernelOptExerciseCutlass
    INTERFACE "${CUDAKERNELOPTEXERCISE_CUTLASS_ROOT}/include")
  add_library(CudaKernelOptExercise::cutlass ALIAS CudaKernelOptExerciseCutlass)
  set(CUDAKERNELOPTEXERCISE_HAS_CUTLASS ON)
  message(STATUS "CUTLASS reference: ${CUDAKERNELOPTEXERCISE_CUTLASS_ROOT}")
else()
  message(STATUS "CUTLASS reference: not found (CUDAKERNELOPTEXERCISE_CUTLASS_ROOT=${CUDAKERNELOPTEXERCISE_CUTLASS_ROOT})")
endif()

check_source_compiles(CUDA
  "#include <cub/cub.cuh>
#include <cuda/std/tuple>
struct Op {
  __device__ float operator()(float v) const { return v; }
};
int main() {
  const float* x = nullptr;
  float* y = nullptr;
  return cub::DeviceTransform::Transform(::cuda::std::make_tuple(x), y, 1, Op(),
                                         static_cast<cudaStream_t>(nullptr)) != cudaSuccess;
}
" CUDAKERNELOPTEXERCISE_HAS_CUB)
if(CUDAKERNELOPTEXERCISE_HAS_CUB)
  add_library(CudaKernelOptExerciseCccl INTERFACE)
  target_link_libraries(CudaKernelOptExerciseCccl INTERFACE CUDA::cudart)
  add_library(CudaKernelOptExercise::cccl ALIAS CudaKernelOptExerciseCccl)
  message(STATUS "CCCL reference: cub::DeviceTransform available")
else()
  message(STATUS "CCCL reference: cub::DeviceTransform not available")
endif()

function(reference_rpath)
  if(CUDAKERNELOPTEXERCISE_HAS_CUDNN)
    set_property(TARGET ${ARGV} APPEND PROPERTY BUILD_RPATH "${CUDAKERNELOPTEXERCISE_CUDNN_LIB_DIR}")
  endif()
endfunction()
