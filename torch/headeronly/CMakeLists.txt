cmake_minimum_required(VERSION 3.27 FATAL_ERROR)

project(headeronly CXX)

set(CMAKE_CXX_STANDARD 20 CACHE STRING "The C++ standard whose features are requested to build this target.")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Main build file for torch/headeronly, except there's no build cuz this lib is header-only!

# ---[ Configure macro file.
set(C10_USE_GFLAGS ${USE_GFLAGS}) # used in cmake_macros.h.in
set(C10_USE_GLOG ${USE_GLOG}) # used in cmake_macros.h.in
set(C10_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS}) # used in cmake_macros.h.in
set(C10_USE_NUMA ${USE_NUMA}) # used in cmake_macros.h.in
set(C10_USE_MSVC_STATIC_RUNTIME ${CAFFE2_USE_MSVC_STATIC_RUNTIME}) # used in cmake_macros.h.in
set(C10_USE_ROCM_KERNEL_ASSERT ${USE_ROCM_KERNEL_ASSERT}) # used in cmake_macros.h.in
set(c10_macros "${CMAKE_BINARY_DIR}/torch/headeronly/macros/cmake_macros.h")
configure_file(macros/cmake_macros.h.in "${c10_macros}")

if(WIN32 AND MSVC AND C10_BUILD_SHARED_LIBS AND NOT BUILD_LIBTORCHLESS)
  # The build tree shares one header across configurations. Only the installed
  # copy should describe the runtime of the DLLs selected by --config.
  set(runtime "${CMAKE_MSVC_RUNTIME_LIBRARY}")
  if(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    set(runtime "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
  endif()
  set(C10_MSVC_DEBUG_RUNTIME "$<STREQUAL:${runtime},MultiThreadedDebugDLL>")
  configure_file(macros/cmake_macros.h.in "${c10_macros}.in")
  set(install_macros
      "${CMAKE_BINARY_DIR}/libtorch_include/$<CONFIG>/torch/headeronly/macros/cmake_macros.h")
  set(dynamic_runtime "$<IN_LIST:${runtime},MultiThreadedDLL;MultiThreadedDebugDLL>")
  file(GENERATE OUTPUT "${install_macros}" INPUT "${c10_macros}.in" CONDITION "${dynamic_runtime}")
  file(GENERATE OUTPUT "${install_macros}" INPUT "${c10_macros}" CONDITION "$<NOT:${dynamic_runtime}>")
  # Headers generated together can have identical timestamps. Compare contents
  # when installing another configuration into the same prefix.
  install(CODE "
    set(dst \"\${CMAKE_INSTALL_PREFIX}/include/torch/headeronly/macros/cmake_macros.h\")
    configure_file(\"${install_macros}\" \"\$ENV{DESTDIR}\${dst}\" COPYONLY)
    list(APPEND CMAKE_INSTALL_MANIFEST_FILES \"\${dst}\")
  ")
else()
  install(FILES "${c10_macros}" DESTINATION include/torch/headeronly/macros)
endif()

file(GLOB HEADERONLY_HEADERS CONFIGURE_DEPENDS
    core/**/*.h
    cpu/**/*.h
    cuda/*.h
    cuda/detail/*.h
    macros/*.h
    native/*.h
    native/**/*.h
    util/*.h
)

# version.h is configure_file'd into this source directory (see
# caffe2/CMakeLists.txt) and is the only top-level header. List it explicitly
# rather than via a CONFIGURE_DEPENDS glob: a generated file appearing after the
# glob snapshot forces a build-time regenerate that MSBuild reports as a failed
# custom build (MSB8066) on Windows multi-config generators.
set_source_files_properties(version.h PROPERTIES GENERATED TRUE)
list(APPEND HEADERONLY_HEADERS ${CMAKE_CURRENT_LIST_DIR}/version.h)

add_library(headeronly INTERFACE ${HEADERONLY_HEADERS})

install(FILES ${CMAKE_BINARY_DIR}/torch/headeronly/core/enum_tag.h
        DESTINATION include/torch/headeronly/core)

if(NOT BUILD_LIBTORCHLESS)
  # ---[ Installation copied from c10/CMakeLists.txt
  install(TARGETS headeronly EXPORT Caffe2Targets DESTINATION lib)
endif()
