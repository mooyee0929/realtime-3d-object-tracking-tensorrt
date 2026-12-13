cmake_minimum_required(VERSION 3.22)
project(rt3d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RT3D_WITH_TRT "Build the TensorRT backend (needs CUDA + TensorRT)" OFF)
option(RT3D_WITH_ORT "Build the ONNX Runtime backend" OFF)
option(RT3D_BUILD_TESTS "Build Catch2 tests" ON)

# Eigen: prefer its CMake package, fall back to a plain include directory (e.g. HPC modules).
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  find_path(EIGEN3_INCLUDE Eigen/Dense HINTS $ENV{EIGEN3_DIR} $ENV{Eigen3_ROOT} PATH_SUFFIXES eigen3)
  if(NOT EIGEN3_INCLUDE)
    message(FATAL_ERROR "Eigen3 not found")
  endif()
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES ${EIGEN3_INCLUDE})
endif()

find_package(Threads REQUIRED)

# Core: geometry, filtering, association, metrics, simulation, image utilities. No GPU.
add_library(rt3d_core
  cpp/src/ekf.cpp
  cpp/src/hungarian.cpp
  cpp/src/lifting.cpp
  cpp/src/tracker.cpp
  cpp/src/metrics.cpp
  cpp/src/sim.cpp
  cpp/src/image.cpp
  cpp/src/postprocess.cpp
  cpp/src/bev_render.cpp)
target_include_directories(rt3d_core PUBLIC cpp/include third_party)
target_link_libraries(rt3d_core PUBLIC Eigen3::Eigen Threads::Threads)
target_compile_options(rt3d_core PRIVATE -Wall -Wextra)

add_executable(sim_eval cpp/apps/sim_eval.cpp)
target_link_libraries(sim_eval PRIVATE rt3d_core)

set(RT3D_BACKEND_SOURCES)
set(RT3D_BACKEND_LIBS)
set(RT3D_BACKEND_DEFS)

if(RT3D_WITH_TRT)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(TRT_ROOT $ENV{TRT_ROOT} CACHE PATH "TensorRT root")
  find_path(TRT_INCLUDE NvInfer.h HINTS ${TRT_ROOT}/include)
  find_library(TRT_NVINFER nvinfer HINTS ${TRT_ROOT}/lib)
  find_library(TRT_ONNXPARSER nvonnxparser HINTS ${TRT_ROOT}/lib)
  if(NOT TRT_INCLUDE OR NOT TRT_NVINFER OR NOT TRT_ONNXPARSER)
    message(FATAL_ERROR "TensorRT not found (set TRT_ROOT)")
  endif()
  add_library(rt3d_trt cpp/src/trt_detector.cpp cpp/src/trt_builder.cpp)
  target_include_directories(rt3d_trt PUBLIC ${TRT_INCLUDE})
  target_link_libraries(rt3d_trt PUBLIC rt3d_core ${TRT_NVINFER} ${TRT_ONNXPARSER} CUDA::cudart)
  target_compile_definitions(rt3d_trt PUBLIC RT3D_WITH_TRT)
  list(APPEND RT3D_BACKEND_LIBS rt3d_trt)
  add_executable(build_engine cpp/apps/build_engine.cpp)
  target_link_libraries(build_engine PRIVATE rt3d_trt)
endif()

if(RT3D_WITH_ORT)
  # ORT_LIB: libonnxruntime.so (e.g. from the onnxruntime-gpu wheel).
  # ORT_INCLUDE: directory with onnxruntime_cxx_api.h (headers of the same release).
  set(ORT_LIB "" CACHE FILEPATH "Path to libonnxruntime.so")
  set(ORT_INCLUDE "" CACHE PATH "Directory with onnxruntime_cxx_api.h")
  if(NOT EXISTS "${ORT_LIB}" OR NOT EXISTS "${ORT_INCLUDE}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "Set ORT_LIB and ORT_INCLUDE (see scripts/fetch_ort_headers.sh)")
  endif()
  add_library(rt3d_ort cpp/src/ort_detector.cpp)
  target_include_directories(rt3d_ort PUBLIC ${ORT_INCLUDE})
  target_link_libraries(rt3d_ort PUBLIC rt3d_core ${ORT_LIB})
  target_compile_definitions(rt3d_ort PUBLIC RT3D_WITH_ORT)
  list(APPEND RT3D_BACKEND_LIBS rt3d_ort)
endif()

if(RT3D_BACKEND_LIBS)
  add_executable(bench_detector cpp/apps/bench_detector.cpp)
  target_link_libraries(bench_detector PRIVATE ${RT3D_BACKEND_LIBS})
  add_executable(track cpp/apps/track.cpp)
  target_link_libraries(track PRIVATE ${RT3D_BACKEND_LIBS})
endif()

if(RT3D_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.7.1
    GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(Catch2)
  add_executable(rt3d_tests
    cpp/tests/test_hungarian.cpp
    cpp/tests/test_ekf.cpp
    cpp/tests/test_lifting.cpp
    cpp/tests/test_tracker.cpp
    cpp/tests/test_metrics.cpp
    cpp/tests/test_sim_pipeline.cpp
    cpp/tests/test_queue.cpp
    cpp/tests/test_image.cpp
    cpp/tests/test_postprocess.cpp)
  target_link_libraries(rt3d_tests PRIVATE rt3d_core Catch2::Catch2WithMain)
  include(CTest)
  include(${catch2_SOURCE_DIR}/extras/Catch.cmake)
  catch_discover_tests(rt3d_tests)
endif()
