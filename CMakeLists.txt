cmake_minimum_required(VERSION 3.18...3.27)

set(CMAKE_CUDA_ARCHITECTURES native)

project(AlexLLM LANGUAGES CXX CUDA) # Replace 'my_project' with the name of your project
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)


if (CMAKE_VERSION VERSION_LESS 3.18)
  set(DEV_MODULE Development)
else()
  set(DEV_MODULE Development.Module)
endif()

find_package(Python 3.10 COMPONENTS Interpreter ${DEV_MODULE} REQUIRED)


if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# Detect the installed nanobind package and import it into CMake
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

add_library(alexllm_core STATIC
    src/tensor.cpp 
    src/storage.cpp
    src/tensor_kernels.cu
    src/tensor_util.cpp
    include/tensor_util.h
    src/cuda_util.cpp
)
set_target_properties(alexllm_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(alexllm_core PUBLIC include)
target_link_libraries(alexllm_core PUBLIC CUDA::cudart_static)

nanobind_add_module(alexllm_ext src/alexllm_ext.cpp)
target_link_libraries(alexllm_ext PRIVATE alexllm_core)


# ---------------- Tests ----------------
include(FetchContent)

FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

# Windows/MSVC: make GoogleTest use the same C runtime as the rest of the project
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(alexllm_tests
  tests/test_storage.cpp
  tests/test_tensor.cpp
  tests/test_tensor_util.cpp
  tests/test_finite_difference.cpp
)
target_link_libraries(alexllm_tests PRIVATE alexllm_core GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(alexllm_tests)

