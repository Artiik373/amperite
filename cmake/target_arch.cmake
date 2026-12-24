# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC  86 (Ampere), the one compute capability the kernels are built for (include/basalt/cuda_target.hpp).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures" FORCE)
endif()
# Each entry must be the supported architecture; the kernels use its instructions and nothing else is tested.
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "-(real|virtual)$" "" _base "${_a}")
  if(NOT _base MATCHES "^86$")
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': Amperite builds for compute capability 8.6 only")
  endif()
endforeach()
set(BASALT_CUDA_CC 86)
# Architecture-specific kernels build for the one supported architecture (sm_86 has no `a` variant).
set(BASALT_CUDA_ARCH_A ${BASALT_CUDA_CC})
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
# CMake's finder looks in lib/x64 on Windows (3.31), and CUDA's windows-arm64 packages lay their import libraries in
# lib/arm64 beside it, so name the directory when the toolkit has one. A caller that named it is left alone.
if(BASALT_ARM64 AND WIN32 AND NOT CUDAToolkit_LIBRARY_DIR AND CMAKE_CUDA_COMPILER)
  get_filename_component(_basalt_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
  get_filename_component(_basalt_cuda_root "${_basalt_cuda_bin}" DIRECTORY)
  if(IS_DIRECTORY "${_basalt_cuda_root}/lib/arm64")
    set(CUDAToolkit_LIBRARY_DIR "${_basalt_cuda_root}/lib/arm64" CACHE PATH "CUDA's Windows Arm64 libraries")
  endif()
endif()
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
