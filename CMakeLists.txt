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
  cpp/src/bev_render.cpp
  cpp/src/kitti_io.cpp
  cpp/src/lidar.cpp
  cpp/src/depth_map.cpp
  cpp/src/meas_model.cpp)
target_include_directories(rt3d_core PUBLIC cpp/include third_party)
target_link_libraries(rt3d_core PUBLIC Eigen3::Eigen Threads::Threads)
target_compile_options(rt3d_core PRIVATE -Wall -Wextra)

add_executable(sim_eval cpp/apps/sim_eval.cpp)
target_link_libraries(sim_eval PRIVATE rt3d_core)
add_executable(track_dets cpp/apps/track_dets.cpp)
target_link_libraries(track_dets PRIVATE rt3d_core)
add_executable(lift_eval cpp/apps/lift_eval.cpp)
target_link_libraries(lift_eval PRIVATE rt3d_core)

# Detector backends. rt3d_detect always exists (the factory reports missing backends at run
# time); TensorRT and ONNX Runtime sources are added when enabled.
add_library(rt3d_detect cpp/src/detector_factory.cpp)
target_link_libraries(rt3d_detect PUBLIC rt3d_core)

if(RT3D_WITH_TRT)
  enable_language(CUDA)
  set(RT3D_CUDA_ARCHS "70;80" CACHE STRING "CUDA architectures of the preprocessing kernel (V100, A100)")
  find_package(CUDAToolkit REQUIRED)
  set(TRT_ROOT $ENV{TRT_ROOT} CACHE PATH "TensorRT root")
  find_path(TRT_INCLUDE NvInfer.h HINTS ${TRT_ROOT}/include)
  find_library(TRT_NVINFER nvinfer HINTS ${TRT_ROOT}/lib)
  find_library(TRT_ONNXPARSER nvonnxparser HINTS ${TRT_ROOT}/lib)
  if(NOT TRT_INCLUDE OR NOT TRT_NVINFER OR NOT TRT_ONNXPARSER)
    message(FATAL_ERROR "TensorRT not found (set TRT_ROOT)")
  endif()
  target_sources(rt3d_detect PRIVATE cpp/src/trt_detector.cpp cpp/src/trt_builder.cpp
                 cpp/src/preprocess_gpu.cu)
  set(RT3D_CUDA_ARCHS "70;80" CACHE STRING "CUDA architectures (V100, A100)")
  set_target_properties(rt3d_detect PROPERTIES CUDA_ARCHITECTURES "${RT3D_CUDA_ARCHS}")
  set_target_properties(rt3d_detect PROPERTIES CUDA_ARCHITECTURES "${RT3D_CUDA_ARCHS}")
  target_include_directories(rt3d_detect PUBLIC ${TRT_INCLUDE})
  target_link_libraries(rt3d_detect PUBLIC ${TRT_NVINFER} ${TRT_ONNXPARSER} CUDA::cudart)
  target_compile_definitions(rt3d_detect PUBLIC RT3D_WITH_TRT)
  add_executable(build_engine cpp/apps/build_engine.cpp)
  target_link_libraries(build_engine PRIVATE rt3d_detect)
endif()

if(RT3D_WITH_ORT)
  # ORT_LIB: libonnxruntime.so.<ver> (from the onnxruntime(-gpu) wheel's capi/ folder or the
  # lib/ folder of an official release tarball), or libonnxruntime.<ver>.dylib on macOS (the
  # onnxruntime-osx-arm64 release, which includes the CoreML EP). Headers of the same release
  # (1.32) are vendored in third_party/onnxruntime (MIT).
  set(ORT_LIB "" CACHE FILEPATH "Path to libonnxruntime.so / .dylib")
  if(NOT EXISTS "${ORT_LIB}")
    message(FATAL_ERROR "Set ORT_LIB to libonnxruntime.so or .dylib (see README)")
  endif()
  target_sources(rt3d_detect PRIVATE cpp/src/ort_detector.cpp)
  target_include_directories(rt3d_detect PUBLIC third_party/onnxruntime)
  if(APPLE)
    # The dylib's install name is @rpath/...; CMake puts its directory in the build RPATH.
    target_link_libraries(rt3d_detect PUBLIC ${ORT_LIB})
  else()
    # The wheel ships only the versioned file; give the loader its SONAME next to the binaries.
    set(ORT_LINK_DIR ${CMAKE_BINARY_DIR}/ort_lib)
    file(MAKE_DIRECTORY ${ORT_LINK_DIR})
    file(CREATE_LINK ${ORT_LIB} ${ORT_LINK_DIR}/libonnxruntime.so.1 SYMBOLIC)
    file(CREATE_LINK ${ORT_LIB} ${ORT_LINK_DIR}/libonnxruntime.so SYMBOLIC)
    target_link_directories(rt3d_detect PUBLIC ${ORT_LINK_DIR})
    target_link_libraries(rt3d_detect PUBLIC onnxruntime)
    set(CMAKE_BUILD_RPATH ${ORT_LINK_DIR})
  endif()
  target_compile_definitions(rt3d_detect PUBLIC RT3D_WITH_ORT)
endif()

add_executable(bench_detector cpp/apps/bench_detector.cpp)
target_link_libraries(bench_detector PRIVATE rt3d_detect)
add_executable(track cpp/apps/track.cpp)
target_link_libraries(track PRIVATE rt3d_detect)
set_target_properties(bench_detector track PROPERTIES CXX_STANDARD 20)
if(RT3D_WITH_ORT)
  # CPU EP vs another EP (CoreML) on the same ONNX model, see cpp/apps/ort_ep_parity.cpp.
  add_executable(ort_ep_parity cpp/apps/ort_ep_parity.cpp)
  target_link_libraries(ort_ep_parity PRIVATE rt3d_detect)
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
    cpp/tests/test_postprocess.cpp
    cpp/tests/test_kitti_io.cpp
    cpp/tests/test_lidar.cpp
    cpp/tests/test_depth_tracker.cpp
    cpp/tests/test_meas_model.cpp)
  target_link_libraries(rt3d_tests PRIVATE rt3d_core Catch2::Catch2WithMain)
  include(CTest)
  include(${catch2_SOURCE_DIR}/extras/Catch.cmake)
  catch_discover_tests(rt3d_tests)
endif()
