if(CUDAKERNELOPTEXERCISE_HAS_CUDNN)
  add_library(cudnn_handle STATIC
    CudnnHandle.cpp
  )

  target_include_directories(cudnn_handle
    PUBLIC ${PROJECT_SOURCE_DIR}/src
  )

  target_link_libraries(cudnn_handle
    PUBLIC CudaKernelOptExercise::cudnn CUDA::cudart
  )
endif()
