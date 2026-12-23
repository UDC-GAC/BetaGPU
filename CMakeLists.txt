cmake_minimum_required(VERSION 3.20 FATAL_ERROR)
project(beta_dist_cuda VERSION 1.1.0 LANGUAGES CXX CUDA)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(BETA_TOP_LEVEL ON)
else()
  set(BETA_TOP_LEVEL OFF)
endif()

# The library itself only needs CUDA and OpenMP. Everything else is optional, and its dependencies
# are only looked for when the option is on.
option(BETA_BUILD_TESTS      "Build the tests (needs GSL and GoogleTest)" ${BETA_TOP_LEVEL})
option(BETA_BUILD_BENCHMARKS "Build the benchmarks (needs GSL)"           ${BETA_TOP_LEVEL})
option(BETA_BUILD_PYTHON     "Build the Python module (needs pybind11)"   OFF)
option(BETA_BUILD_R          "Build the R package (needs R)"              OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# No CUDA_ARCHITECTURES here on purpose: the default is the generic code of the CUDA toolkit, which
# the driver compiles for the installed GPU the first time it runs (and then caches), so the same
# build works on any GPU. To embed code for known GPUs and skip that first-run compilation:
#   cmake -DCMAKE_CUDA_ARCHITECTURES="75;80;86" ..

if(BETA_TOP_LEVEL)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()

  set(CMAKE_DEBUG_POSTFIX "d")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")
  set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -DDEBUG")
  set(CMAKE_CXX_FLAGS_RELEASE "-O3")
  set(CMAKE_CUDA_FLAGS_DEBUG "-g -lineinfo -DDEBUG")
  set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

  # The scripts in scripts/ expect the programs in bin/. pip builds keep everything in their folder.
  if(NOT DEFINED CMAKE_ARCHIVE_OUTPUT_DIRECTORY AND NOT SKBUILD)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)
  endif()
  if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY AND NOT SKBUILD)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin)
  endif()
endif()

find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

#
# Library
#

add_library(beta_cuda STATIC
  src/src_cuda/BetaDistCuda.cu
  src/src_cuda/GPU_Array.cu)
add_library(BetaCuda::beta_cuda ALIAS beta_cuda)
target_compile_features(beta_cuda PUBLIC cxx_std_17)
target_include_directories(beta_cuda PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
set_target_properties(beta_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
# OpenMP::OpenMP_CXX only adds its flag to C++ files. The .cu files also have host loops, so
# without this their '#pragma omp' lines are ignored and the loops run on one thread.
target_compile_options(beta_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>)
target_link_libraries(beta_cuda
  PUBLIC CUDA::cudart_static
  PRIVATE OpenMP::OpenMP_CXX)

#
# GSL reference implementation, used by the tests and benchmarks
#

if(BETA_BUILD_TESTS OR BETA_BUILD_BENCHMARKS)
  find_package(GSL REQUIRED)
  add_library(beta_gsl STATIC src/src_ref/BetaDistGsl.cpp)
  target_compile_features(beta_gsl PUBLIC cxx_std_17)
  target_link_libraries(beta_gsl PRIVATE GSL::gsl)
endif()

#
# Tests
#

if(BETA_BUILD_TESTS)
  enable_testing()
  include(GoogleTest)
  find_package(GTest REQUIRED)

  add_executable(test_gtest src/test.cpp)
  target_link_libraries(test_gtest PRIVATE beta_gsl beta_cuda OpenMP::OpenMP_CXX GTest::GTest GTest::Main)
  gtest_discover_tests(test_gtest)
endif()

#
# Benchmarks
#

if(BETA_BUILD_BENCHMARKS)
  add_executable(main_gsl_test src/main_gsl.cpp)
  target_link_libraries(main_gsl_test PRIVATE beta_gsl)

  add_executable(main_cuda_test src/main_cu.cpp)
  target_link_libraries(main_cuda_test PRIVATE beta_cuda)

  add_executable(benchmark_test src/profiling_tests/benchmark_test.cpp)
  target_link_libraries(benchmark_test PRIVATE beta_cuda beta_gsl OpenMP::OpenMP_CXX)

  add_executable(benchmark_cont_frac src/profiling_tests/benchmark_cont_frac.cpp)

  add_executable(bench_base src/profiling_tests/bench.cu)
  target_compile_options(bench_base PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${OpenMP_CXX_FLAGS}>)
  target_link_libraries(bench_base PRIVATE beta_cuda beta_gsl OpenMP::OpenMP_CXX)
endif()

#
# Python module
#

if(BETA_BUILD_PYTHON)
  # Choose the interpreter with -DPython_EXECUTABLE=/path/to/python
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

  # A pip-installed pybind11 is only visible through its own interpreter
  if(NOT pybind11_DIR)
    execute_process(
      COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
      OUTPUT_VARIABLE BETA_PYBIND11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET RESULT_VARIABLE BETA_PYBIND11_RESULT)
    if(BETA_PYBIND11_RESULT EQUAL 0)
      set(pybind11_DIR "${BETA_PYBIND11_DIR}" CACHE PATH "pybind11 CMake directory" FORCE)
    endif()
  endif()
  find_package(pybind11 CONFIG REQUIRED)

  pybind11_add_module(BetaDistCuda MODULE src/pybindings/BetaDistCuda.cpp)
  # The file name must match the module name, also in Debug builds
  # Link with the C++ compiler: linking a CUDA library would select nvcc's host compiler, which can
  # be another version of GCC, with another C++ runtime
  set_target_properties(BetaDistCuda PROPERTIES DEBUG_POSTFIX "" LINKER_LANGUAGE CXX)
  target_link_libraries(BetaDistCuda PRIVATE beta_cuda)
  # Python environments such as conda bring their own C++ runtime, often older than the one of the
  # compiler, and then the module fails to load. With its own copy it works in any of them. The
  # folder is given explicitly because CMake also adds the one of nvcc's host compiler.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.a
      OUTPUT_VARIABLE BETA_LIBSTDCXX OUTPUT_STRIP_TRAILING_WHITESPACE)
    get_filename_component(BETA_LIBSTDCXX_DIR "${BETA_LIBSTDCXX}" DIRECTORY)
    target_link_options(BetaDistCuda PRIVATE
      "-L${BETA_LIBSTDCXX_DIR}" -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
  endif()

  if(SKBUILD) # set by scikit-build-core, when building with pip
    install(TARGETS BetaDistCuda LIBRARY DESTINATION . COMPONENT python)
  endif()

  if(BETA_BUILD_TESTS)
    add_test(NAME python_bindings
      COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/src/pybindings/test_bindings.py)
    set_tests_properties(python_bindings PROPERTIES
      ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:BetaDistCuda>;PYTHONDONTWRITEBYTECODE=1")
  endif()
endif()

#
# R package
#

if(BETA_BUILD_R)
  find_program(R_EXECUTABLE R REQUIRED)

  # Built from a copy, to keep the compiled files out of the sources, and installed in the build
  # directory: library(BetaGPU, lib.loc = "build/R-lib")
  set(BETA_R_SOURCE ${PROJECT_SOURCE_DIR}/src/BetaGPU)
  set(BETA_R_COPY ${CMAKE_CURRENT_BINARY_DIR}/BetaGPU)
  set(BETA_R_LIBRARY ${CMAKE_CURRENT_BINARY_DIR}/R-lib)
  file(GLOB_RECURSE BETA_R_FILES CONFIGURE_DEPENDS ${BETA_R_SOURCE}/*)

  add_custom_command(
    OUTPUT ${BETA_R_LIBRARY}/BetaGPU/DESCRIPTION
    COMMAND ${CMAKE_COMMAND} -E make_directory ${BETA_R_LIBRARY}
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${BETA_R_SOURCE} ${BETA_R_COPY}
    COMMAND ${CMAKE_COMMAND} -E env
      BETA_CUDA_INCLUDE=${PROJECT_SOURCE_DIR}/include
      BETA_CUDA_LIBRARY=$<TARGET_FILE:beta_cuda>
      CUDART_LIBRARY=${CUDA_cudart_static_LIBRARY}
      ${R_EXECUTABLE} CMD INSTALL --preclean --library=${BETA_R_LIBRARY} ${BETA_R_COPY}
    DEPENDS beta_cuda ${BETA_R_FILES}
    COMMENT "Building the R package BetaGPU"
    VERBATIM)
  add_custom_target(r_package ALL DEPENDS ${BETA_R_LIBRARY}/BetaGPU/DESCRIPTION)

  if(BETA_BUILD_TESTS)
    add_test(NAME r_package
      COMMAND ${R_EXECUTABLE} --vanilla --quiet --no-echo -f ${BETA_R_SOURCE}/tests/test-beta.R)
    set_tests_properties(r_package PROPERTIES ENVIRONMENT "R_LIBS=${BETA_R_LIBRARY}")
  endif()
endif()

#
# Install
#

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(BETA_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/BetaCuda)

install(TARGETS beta_cuda EXPORT BetaCudaTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/beta_cuda DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} FILES_MATCHING PATTERN "*.hpp")
install(EXPORT BetaCudaTargets NAMESPACE BetaCuda:: DESTINATION ${BETA_CMAKE_DIR})
configure_package_config_file(cmake/BetaCudaConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/BetaCudaConfig.cmake INSTALL_DESTINATION ${BETA_CMAKE_DIR})
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/BetaCudaConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/BetaCudaConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/BetaCudaConfigVersion.cmake
  DESTINATION ${BETA_CMAKE_DIR})
