cmake_minimum_required(VERSION 3.18)
project(simd_image_filters VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SIF_ENABLE_CUDA   "Build the CUDA backend if a CUDA compiler is found" ON)
option(SIF_BUILD_TESTS   "Build unit tests (GoogleTest)" ON)
option(SIF_BUILD_BENCH   "Build the benchmark executable" ON)

# ----------------------------------------------------------------------------- library
add_library(sif
  src/image.cpp
  src/metrics.cpp
  src/scalar.cpp
  src/avx2.cpp
  src/dispatch.cpp)
target_include_directories(sif PUBLIC include PRIVATE src)

if(MSVC)
  target_compile_options(sif PRIVATE /W4 /fp:precise)
  set_source_files_properties(src/avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  target_compile_options(sif PRIVATE -Wall -Wextra -ffp-contract=off)
  # The scalar baseline must stay scalar: no auto-vectorisation, no FMA contraction.
  set_source_files_properties(src/scalar.cpp PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize;-fno-tree-slp-vectorize")
  set_source_files_properties(src/avx2.cpp   PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sif PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(sif PUBLIC SIF_HAVE_OPENMP)
else()
  message(WARNING "OpenMP not found: the AVX2+OpenMP backend will be unavailable")
endif()

# ----------------------------------------------------------------------------- CUDA
set(SIF_HAVE_CUDA OFF)
if(SIF_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(SIF_HAVE_CUDA ON)
  endif()
endif()

if(SIF_HAVE_CUDA)
  target_sources(sif PRIVATE src/cuda.cu)
  set_target_properties(sif PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                                       CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_link_libraries(sif PUBLIC CUDA::cudart)
  target_compile_definitions(sif PUBLIC SIF_HAVE_CUDA)
  message(STATUS "sif: CUDA backend enabled (${CMAKE_CUDA_COMPILER_VERSION}, arch ${CMAKE_CUDA_ARCHITECTURES})")
else()
  target_sources(sif PRIVATE src/cuda_stub.cpp)
  message(STATUS "sif: CUDA backend disabled")
endif()

# ----------------------------------------------------------------------------- benchmark
if(SIF_BUILD_BENCH)
  add_executable(sif_bench bench/bench.cpp)
  target_link_libraries(sif_bench PRIVATE sif)
endif()

# ----------------------------------------------------------------------------- tests
if(SIF_BUILD_TESTS)
  enable_testing()
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
  endif()
  add_executable(sif_tests tests/test_filters.cpp)
  target_link_libraries(sif_tests PRIVATE sif GTest::gtest_main)
  target_include_directories(sif_tests PRIVATE src)
  include(GoogleTest)
  gtest_discover_tests(sif_tests)
endif()
