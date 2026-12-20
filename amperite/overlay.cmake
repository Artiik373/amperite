# Amperite's build hook, included from the root CMakeLists.txt right after cmake/target_arch.cmake (one line, listed in
# amperite/overrides.toml). It schedules amperite_apply() for the end of the top
# CMakeLists.txt, when every target exists, to swap Basalt kernel sources for their sm_86 twins in amperite/sm86/.
#
# amperite/tests.cmake registers Amperite's own tests.
# amperite/twins.cmake lists the swaps as  <basalt path> <twin path under amperite/sm86>  pairs in AMPERITE_TWINS.
set(AMPERITE_ROOT ${CMAKE_CURRENT_LIST_DIR})
include(${AMPERITE_ROOT}/twins.cmake)

function(amperite_apply)
  # header twins: amperite/sm86/include/basalt/... comes before include/ on every compiled target, so a
  # "basalt/..." include finds Amperite's copy (all such includes are written from the include root)
  get_property(_all DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTY BUILDSYSTEM_TARGETS)
  foreach(_t IN LISTS _all)
    get_target_property(_type ${_t} TYPE)
    # mistral5_image builds Basalt's image encoder against Basalt's own headers (mistral5_vision.cmake)
    if(_type MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY)$" AND NOT _t STREQUAL "mistral5_image")
      target_include_directories(${_t} BEFORE PRIVATE ${AMPERITE_ROOT}/sm86/include)
    endif()
  endforeach()
  # FITQ kernels (Amperite-only: CPU scalar + AVX2 in kernels_cpu, CUDA in kernels)
  if(TARGET kernels)
    target_sources(kernels PRIVATE ${AMPERITE_ROOT}/sm86/kernels/cuda/fitq_kernels.cu
                                   ${AMPERITE_ROOT}/sm86/kernels/cuda/fitq1_dense.cu
                                   ${AMPERITE_ROOT}/sm86/kernels/cuda/fitq1_expert.cu
                                   ${AMPERITE_ROOT}/sm86/kernels/cuda/q4u_experts_sm86.cu
                                   ${AMPERITE_ROOT}/sm86/kernels/cuda/hc_mean.cu)
    set_source_files_properties(${AMPERITE_ROOT}/sm86/kernels/cuda/fitq_kernels.cu
      DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>")
  endif()
  if(TARGET window_gemm)
    target_sources(window_gemm PRIVATE ${AMPERITE_ROOT}/sm86/kernels/cuda/q4u_sm86.cu)
  endif()
  # FITQ1 prompt experts: a member of the prefill's expert group, whose private header sits beside its sources
  if(TARGET model_qwen4exp_prefill)
    target_sources(model_qwen4exp_prefill PRIVATE ${AMPERITE_ROOT}/sm86/prefill/fitq1_prefill.cpp)
    set_source_files_properties(${AMPERITE_ROOT}/sm86/prefill/fitq1_prefill.cpp
      DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTIES INCLUDE_DIRECTORIES ${CMAKE_SOURCE_DIR}/src/models/qwen4exp/prefill)
  endif()
  if(TARGET kernels_cpu)
    target_sources(kernels_cpu PRIVATE ${AMPERITE_ROOT}/sm86/kernels/cpu/fitq_cpu.cpp
                                       ${AMPERITE_ROOT}/sm86/kernels/cpu/fitq1_cpu.cpp
                                       ${AMPERITE_ROOT}/sm86/kernels/cpu/fitq_native.cpp)
    if(NOT BASALT_ARM64)
      target_sources(kernels_cpu PRIVATE ${AMPERITE_ROOT}/sm86/kernels/cpu/fitq_avx2.cpp
                                         ${AMPERITE_ROOT}/sm86/kernels/cpu/fitq_avx2_vnni.cpp)
      set_source_files_properties(${AMPERITE_ROOT}/sm86/kernels/cpu/fitq_avx2_vnni.cpp
        DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
      target_sources(kernels_cpu PRIVATE ${AMPERITE_ROOT}/sm86/kernels/cpu/fitq1_avx2.cpp
                                         ${AMPERITE_ROOT}/sm86/kernels/cpu/fitq1_avx2_vnni.cpp)
      set_source_files_properties(${AMPERITE_ROOT}/sm86/kernels/cpu/fitq1_avx2.cpp
        DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
      set_source_files_properties(${AMPERITE_ROOT}/sm86/kernels/cpu/fitq1_avx2_vnni.cpp
        DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTIES COMPILE_OPTIONS "${_isa_avxvnni_flags}")
      set_source_files_properties(${AMPERITE_ROOT}/sm86/kernels/cpu/fitq_avx2.cpp
        DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags}")
    endif()
  endif()
  list(LENGTH AMPERITE_TWINS _n)
  if(_n EQUAL 0)
    return()
  endif()
  math(EXPR _last "${_n} - 1")
  get_property(_targets DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTY BUILDSYSTEM_TARGETS)
  foreach(_i RANGE 0 ${_last} 2)
    math(EXPR _j "${_i} + 1")
    list(GET AMPERITE_TWINS ${_i} _orig)
    list(GET AMPERITE_TWINS ${_j} _twin)
    set(_orig_abs ${CMAKE_SOURCE_DIR}/${_orig})
    set(_twin_abs ${AMPERITE_ROOT}/sm86/${_twin})
    if(NOT EXISTS ${_orig_abs})
      message(FATAL_ERROR "amperite: ${_orig} in amperite/twins.cmake is not a file of this tree")
    endif()
    if(NOT EXISTS ${_twin_abs})
      message(FATAL_ERROR "amperite: twin ${_twin_abs} for ${_orig} does not exist")
    endif()
    # per-source compile options of the original (set_source_files_properties in the top CMakeLists.txt) go to its twin
    get_source_file_property(_opts ${_orig_abs} DIRECTORY ${CMAKE_SOURCE_DIR} COMPILE_OPTIONS)
    if(_opts)
      set_source_files_properties(${_twin_abs} DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTIES COMPILE_OPTIONS "${_opts}")
    endif()
    set(_swapped FALSE)
    foreach(_t IN LISTS _targets)
      get_target_property(_type ${_t} TYPE)
      if(_type STREQUAL "INTERFACE_LIBRARY")
        continue()
      endif()
      get_target_property(_srcs ${_t} SOURCES)
      if(NOT _srcs)
        continue()
      endif()
      list(FIND _srcs ${_orig} _k)
      if(_k EQUAL -1)
        list(FIND _srcs ${_orig_abs} _k)
      endif()
      if(NOT _k EQUAL -1)
        list(REMOVE_AT _srcs ${_k})
        list(INSERT _srcs ${_k} ${_twin_abs})
        set_property(TARGET ${_t} PROPERTY SOURCES ${_srcs})
        # the twin's quoted includes ("prep.cuh") resolved next to the original; keep that folder on the target's path
        get_filename_component(_orig_dir ${_orig_abs} DIRECTORY)
        target_include_directories(${_t} PRIVATE ${_orig_dir})
        set(_swapped TRUE)
      endif()
    endforeach()
    # a model left out of BASALT_MODELS compiles none of its sources: nothing to swap, not an error
    if(NOT _swapped)
      message(VERBOSE "amperite: no target compiles ${_orig} in this build; twin ${_twin} unused")
    endif()
  endforeach()
endfunction()

# Amperite-only tests, registered first so the swaps and header twins reach them too
cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL include ${AMPERITE_ROOT}/tests.cmake)
cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL amperite_apply)
