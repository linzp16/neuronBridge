include_guard(GLOBAL)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)

if(WIN32)
  set(_nr_default_dependency_platform "windows-x64-msvc")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(_nr_default_dependency_platform "linux-x86_64-gcc-cuda12")
endif()
set(NR_DEPENDENCY_PLATFORM_KEY "${_nr_default_dependency_platform}" CACHE STRING
    "Bundled dependency platform key")
set(NR_DEPENDENCY_ROOT "" CACHE PATH
    "Explicit expanded dependency root")

if(NR_DEPENDENCY_MODE STREQUAL "AUTO" OR NR_DEPENDENCY_MODE STREQUAL "BUNDLED")
  if(NOT NR_DEPENDENCY_ROOT)
    set(_nr_manifest_path
        "${CMAKE_SOURCE_DIR}/dependencies/manifest.json")
    if(EXISTS "${_nr_manifest_path}")
      file(READ "${_nr_manifest_path}" _nr_manifest_json)
      string(JSON _nr_bundle_count LENGTH "${_nr_manifest_json}" bundles)
      if(_nr_bundle_count GREATER 0)
        math(EXPR _nr_bundle_last "${_nr_bundle_count} - 1")
        foreach(_nr_index RANGE 0 ${_nr_bundle_last})
          string(JSON _nr_key GET "${_nr_manifest_json}"
                 bundles ${_nr_index} platform_key)
          if(_nr_key STREQUAL NR_DEPENDENCY_PLATFORM_KEY)
            string(JSON _nr_install_subdir GET "${_nr_manifest_json}"
                   bundles ${_nr_index} install_subdir)
            set(NR_DEPENDENCY_ROOT
                "${CMAKE_SOURCE_DIR}/dependencies/vendor/${_nr_install_subdir}")
            break()
          endif()
        endforeach()
      endif()
    endif()
  endif()
endif()

if(NR_DEPENDENCY_MODE STREQUAL "BUNDLED" AND
   NOT IS_DIRECTORY "${NR_DEPENDENCY_ROOT}")
  message(FATAL_ERROR
      "Bundled dependencies for ${NR_DEPENDENCY_PLATFORM_KEY} are not "
      "installed. Set NR_DEPENDENCY_ROOT or bootstrap the platform bundle "
      "before configuring.")
endif()

set(_nr_use_bundled OFF)
if(NOT NR_DEPENDENCY_MODE STREQUAL "SYSTEM" AND IS_DIRECTORY "${NR_DEPENDENCY_ROOT}")
  set(_nr_use_bundled ON)
elseif(NR_DEPENDENCY_MODE STREQUAL "AUTO")
  message(STATUS "Bundled dependencies are unavailable; trying system packages")
endif()

if(_nr_use_bundled)
  set(_nr_zmq_default "${NR_DEPENDENCY_ROOT}/zeromq")
  if(WIN32)
    set(_nr_pinocchio_default
        "${NR_DEPENDENCY_ROOT}/pinocchio-cpp/Library")
  elseif(IS_DIRECTORY "${NR_DEPENDENCY_ROOT}/conda-meta")
    # The Linux toolchain bundle installs all native dependencies in one prefix.
    set(_nr_pinocchio_default "${NR_DEPENDENCY_ROOT}")
    set(_nr_zmq_default "${NR_DEPENDENCY_ROOT}")
  else()
    set(_nr_pinocchio_default "${NR_DEPENDENCY_ROOT}/pinocchio")
  endif()
  set(NR_PINOCCHIO_PREFIX "${_nr_pinocchio_default}" CACHE PATH "" FORCE)
  set(NR_ZEROMQ_PREFIX
      "${_nr_zmq_default}" CACHE PATH "" FORCE)

  list(PREPEND CMAKE_PREFIX_PATH
      "${NR_PINOCCHIO_PREFIX}"
      "${NR_PINOCCHIO_PREFIX}/lib/cmake"
      "${NR_PINOCCHIO_PREFIX}/share"
      "${NR_ZEROMQ_PREFIX}")
  set(CMAKE_FIND_PACKAGE_PREFER_CONFIG ON)

  find_package(pinocchio CONFIG REQUIRED
      PATHS "${NR_PINOCCHIO_PREFIX}/lib/cmake/pinocchio"
      NO_DEFAULT_PATH)

  find_library(NR_ZEROMQ_LIBRARY
      NAMES libzmq-mt-4_3_5 libzmq zmq
      PATHS "${NR_ZEROMQ_PREFIX}/lib" "${NR_ZEROMQ_PREFIX}/lib64"
      NO_DEFAULT_PATH REQUIRED)
  find_path(NR_ZEROMQ_INCLUDE_DIR
      NAMES zmq.h
      PATHS "${NR_ZEROMQ_PREFIX}/include"
      NO_DEFAULT_PATH REQUIRED)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NR_FOCAL_PREFIX)
  # Link only the URDF model reader built with the baseline host compiler.
  add_library(pinocchio::pinocchio_headers INTERFACE IMPORTED)
  set_target_properties(pinocchio::pinocchio_headers PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${NR_FOCAL_PREFIX}/include;${NR_FOCAL_PREFIX}/include/eigen3"
      INTERFACE_COMPILE_DEFINITIONS "BOOST_MPL_LIMIT_LIST_SIZE=30;BOOST_MPL_LIMIT_VECTOR_SIZE=30;BOOST_MPL_CFG_NO_PREPROCESSED_HEADERS")
  add_library(nr_urdf_parser STATIC "${NR_FOCAL_PREFIX}/model.cpp" "${NR_FOCAL_PREFIX}/utils.cpp")
  set_target_properties(nr_urdf_parser PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 17)
  target_link_libraries(nr_urdf_parser PUBLIC pinocchio::pinocchio_headers
      "${NR_FOCAL_PREFIX}/lib/liburdfdom_model.so")
  add_library(pinocchio::pinocchio_parsers ALIAS nr_urdf_parser)
  find_library(NR_ZEROMQ_LIBRARY NAMES zmq PATHS /usr/lib/x86_64-linux-gnu NO_DEFAULT_PATH REQUIRED)
  find_path(NR_ZEROMQ_INCLUDE_DIR NAMES zmq.h PATHS /usr/include NO_DEFAULT_PATH REQUIRED)
  set(NR_CPPZMQ_INCLUDE_DIR "${NR_FOCAL_PREFIX}/include")
else()
  find_package(pinocchio CONFIG REQUIRED)
  find_library(NR_ZEROMQ_LIBRARY NAMES libzmq-mt-4_3_5 libzmq zmq REQUIRED)
  find_path(NR_ZEROMQ_INCLUDE_DIR NAMES zmq.h REQUIRED)
endif()

if(WIN32)
  find_path(NR_CPPZMQ_INCLUDE_DIR NAMES zmq.hpp
      HINTS "${NR_ZEROMQ_PREFIX}/include" "${NR_ZEROMQ_INCLUDE_DIR}")
else()
  find_path(NR_CPPZMQ_INCLUDE_DIR NAMES zmq.hpp
      HINTS "${NR_ZEROMQ_PREFIX}/include" "${NR_ZEROMQ_INCLUDE_DIR}"
      REQUIRED)
endif()

set(_nr_zeromq_include_dirs "${NR_ZEROMQ_INCLUDE_DIR}")
if(NR_CPPZMQ_INCLUDE_DIR)
  list(APPEND _nr_zeromq_include_dirs "${NR_CPPZMQ_INCLUDE_DIR}")
endif()

if(NOT TARGET NeuronBridgeZeroMQ)
  if(WIN32)
    add_library(NeuronBridgeZeroMQ SHARED IMPORTED)
  else()
    add_library(NeuronBridgeZeroMQ UNKNOWN IMPORTED)
  endif()
  set_target_properties(NeuronBridgeZeroMQ PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${_nr_zeromq_include_dirs}")
  if(WIN32)
    set_target_properties(NeuronBridgeZeroMQ PROPERTIES
        IMPORTED_IMPLIB "${NR_ZEROMQ_LIBRARY}")
  else()
    set_target_properties(NeuronBridgeZeroMQ PROPERTIES
        IMPORTED_LOCATION "${NR_ZEROMQ_LIBRARY}")
  endif()
  if(WIN32 AND _nr_use_bundled)
    set_target_properties(NeuronBridgeZeroMQ PROPERTIES
        IMPORTED_LOCATION "${NR_ZEROMQ_PREFIX}/bin/libzmq-mt-4_3_5.dll")
  endif()
  add_library(NeuronBridge::ZeroMQ ALIAS NeuronBridgeZeroMQ)
endif()

add_library(neuronbridge_dependencies INTERFACE)
add_library(NeuronBridge::Dependencies ALIAS neuronbridge_dependencies)
target_link_libraries(neuronbridge_dependencies INTERFACE
    OpenMP::OpenMP_CXX
    Threads::Threads
    NeuronBridge::ZeroMQ)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # ROKAEArm calls the compiled URDF parser. Keep the existing template
  # instantiations for the other arms independent of parser compile options.
  target_link_libraries(neuronbridge_dependencies INTERFACE
      pinocchio::pinocchio_headers
      "$<LINK_ONLY:pinocchio::pinocchio_parsers>"
      ${CMAKE_DL_LIBS})
  target_link_options(neuronbridge_dependencies INTERFACE
      "-Wl,--as-needed")
else()
  target_link_libraries(neuronbridge_dependencies INTERFACE
      pinocchio::pinocchio)
endif()
if(WIN32)
  target_compile_definitions(neuronbridge_dependencies INTERFACE
      _WIN32_WINNT=0x0A00
      WINVER=0x0A00)
endif()

set(NR_USING_BUNDLED_DEPENDENCIES "${_nr_use_bundled}" CACHE INTERNAL "")
message(STATUS "NeuronBridge dependency mode: ${NR_DEPENDENCY_MODE}")
message(STATUS "NeuronBridge dependency root: ${NR_DEPENDENCY_ROOT}")
