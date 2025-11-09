cmake_minimum_required(VERSION 3.20)
project(llama_inference)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDA REQUIRED)
enable_language(CUDA)

# Find cuBLAS
find_library(CUBLAS_LIB cublas PATHS ${CUDA_TOOLKIT_ROOT_DIR}/lib64)

# Find pybind11
find_package(pybind11 REQUIRED)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CUDA_INCLUDE_DIRS})

# Source files
set(SOURCES
    src/model_loader.cpp
    src/tokenizer.cpp
    src/llama_model.cpp
    src/inference.cpp
    src/kernels.cu
    src/python_bindings.cpp
)

# Create library
add_library(llama_inference_lib STATIC
    ${SOURCES}
)

target_link_libraries(llama_inference_lib
    ${CUDA_LIBRARIES}
    ${CUBLAS_LIB}
    ${CUDA_CUDART_LIBRARY}
)

target_include_directories(llama_inference_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDA_INCLUDE_DIRS}
)

# Set CUDA properties
set_property(TARGET llama_inference_lib PROPERTY CUDA_SEPARABLE_COMPILATION ON)
set_property(TARGET llama_inference_lib PROPERTY CUDA_ARCHITECTURES "90")  # H100 compute capability

# Python module
pybind11_add_module(llama_inference
    src/python_bindings.cpp
)

target_link_libraries(llama_inference PRIVATE
    llama_inference_lib
    ${CUDA_LIBRARIES}
    ${CUBLAS_LIB}
    ${CUDA_CUDART_LIBRARY}
)

target_include_directories(llama_inference PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDA_INCLUDE_DIRS}
)

# Compiler flags
target_compile_options(llama_inference_lib PRIVATE
    -O3
    -Wall
    -Wextra
)

target_compile_options(llama_inference PRIVATE
    -O3
    -Wall
    -Wextra
)

# CUDA flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -arch=sm_90")

