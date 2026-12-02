# CMake build of GIZMO, next to the Makefile. Config.sh stays the user interface:
#   cmake -S src -B build -DGIZMO_CONFIG=/path/to/Config.sh -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_CXX_FLAGS="-O2 -g"
#   cmake --build build -j4
cmake_minimum_required(VERSION 3.21)
project(GIZMO LANGUAGES C CXX)

set(GIZMO_CONFIG "${CMAKE_SOURCE_DIR}/Config.sh" CACHE FILEPATH "Config.sh with the compile-time options")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# GIZMO_config.h and compile_time_info.cc are generated into the build directory.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(GEN "${CMAKE_BINARY_DIR}/gen")
file(MAKE_DIRECTORY "${GEN}/up1" "${GEN}/up2/up1")
if(EXISTS "${CMAKE_SOURCE_DIR}/GIZMO_config.h")
  message(FATAL_ERROR "${CMAKE_SOURCE_DIR}/GIZMO_config.h is left over from a Makefile build and would be used instead of the generated one: run 'make clean' in src.")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GIZMO_CONFIG}" "${CMAKE_SOURCE_DIR}/Template_Config.sh"
             "${CMAKE_SOURCE_DIR}/declarations/precompiler_logic.h")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/buildsystem/prepare_config.py" "${GIZMO_CONFIG}" "${GEN}" "${CMAKE_SOURCE_DIR}"
                RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "reading ${GIZMO_CONFIG} failed")
endif()
file(READ "${GEN}/GIZMO_config.h" CONFIGVARS)
string(APPEND CONFIGVARS " OPENMP")

# like the Makefile's $(findstring X,$(CONFIGVARS)): true if X is a substring of any active option
function(gizmo_has result text)
  string(FIND "${CONFIGVARS}" "${text}" pos)
  if(pos EQUAL -1)
    set(${result} OFF PARENT_SCOPE)
  else()
    set(${result} ON PARENT_SCOPE)
  endif()
endfunction()

# The sources are the Makefile's own OBJS lists and Config-dependent blocks, read by makefile_sources.py.
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/buildsystem/makefile_sources.py" "${CMAKE_SOURCE_DIR}/Makefile"
                "${GEN}/GIZMO_config.h" OUTPUT_VARIABLE GIZMO_SOURCES_TEXT RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "reading the source lists from the Makefile failed")
endif()
string(REGEX REPLACE "\n+$" "" GIZMO_SOURCES_TEXT "${GIZMO_SOURCES_TEXT}")
string(REPLACE "\n" ";" GIZMO_SOURCES_ALL "${GIZMO_SOURCES_TEXT}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/Makefile")

# options that select libraries (the Makefile's findstring tests)
gizmo_has(HAS_PMGRID PMGRID)
gizmo_has(HAS_SPECTRUMGRID TURB_DRIVING_SPECTRUMGRID)
gizmo_has(HAS_DOUBLE_FFTW DOUBLEPRECISION_FFTW)
gizmo_has(HAS_MG MHD_MODIFIED_GRADIENT)
gizmo_has(HAS_MG_NO_HYPRE MHD_MODIFIED_GRADIENT_CG_ONLY)
gizmo_has(HAS_MG_PARDISO MHD_MODIFIED_GRADIENT_USE_PARDISO)
if(HAS_MG_PARDISO)
  message(FATAL_ERROR "MHD_MODIFIED_GRADIENT_USE_PARDISO needs MKL (MKL_INCL/MKL_LIBS of a Makefile machine block), which the CMake build does not link: build this Config with the Makefile")
endif()
gizmo_has(HAS_SUNDIALS CHIMES)
gizmo_has(HAS_GRACKLE COOL_GRACKLE)
gizmo_has(HAS_SKYNET "NUCLEAR_NETWORK_SOLVER 1") # solver 2 is a stub that links nothing: its source file comes from the Makefile lists
if(HAS_MG AND NOT HAS_MG_NO_HYPRE AND NOT HAS_MG_PARDISO)
  set(HAS_HYPRE ON)
endif()
foreach(lib HYPRE SUNDIALS GRACKLE SKYNET)
  if(HAS_${lib})
    message(FATAL_ERROR "this Config needs ${lib}, which the CMake build does not link: build it with the Makefile")
  endif()
endforeach()

add_executable(GIZMO ${GIZMO_SOURCES_ALL} "${GEN}/compile_time_info.cc")
set_source_files_properties("${GEN}/compile_time_info.cc" PROPERTIES INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}")
# sources include "../GIZMO_config.h" (or "../../"), which resolves next to the sources in a Makefile build:
# these two directories make the same includes find the generated header in the build directory
target_include_directories(GIZMO PRIVATE "${GEN}/up1" "${GEN}/up2/up1")
# a GIZMO_config.h that a Makefile run writes into src after configuring would be found first: stop the build then
add_custom_target(gizmo_no_makefile_header VERBATIM COMMAND "${Python3_EXECUTABLE}" -c
  "import os, sys; f = '${CMAKE_SOURCE_DIR}/GIZMO_config.h'; sys.exit(f + ' is left over from a Makefile build: run make clean in src' if os.path.exists(f) else 0)")
add_dependencies(GIZMO gizmo_no_makefile_header)

# build information as the Makefile writes it (here taken at configure time)
find_package(Git QUIET)
set(commit "")
set(branch "")
set(repo "")
set(dirty "")
if(GIT_FOUND)
  execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                  OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  execute_process(COMMAND "${GIT_EXECUTABLE}" config --get remote.origin.url WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                  OUTPUT_VARIABLE repo OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --abbrev-ref HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                  OUTPUT_VARIABLE branch OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(commit)
    execute_process(COMMAND "${GIT_EXECUTABLE}" diff --quiet HEAD -- . WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" RESULT_VARIABLE rc ERROR_QUIET)
    if(NOT rc EQUAL 0)
      set(dirty "-tracked-dirty")
    endif()
  endif()
endif()
set(host "$ENV{HOSTNAME}")
if(NOT host)
  cmake_host_system_information(RESULT host QUERY HOSTNAME)
endif()
target_compile_definitions(GIZMO PRIVATE "BUILDINFO=\"Build on ${host} by $ENV{USER} from ${branch}:${commit}${dirty} at ${repo}\""
                           "GIZMO_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}/\"" H5_USE_16_API)

# libraries
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(HDF5 REQUIRED COMPONENTS C)
find_package(ZLIB REQUIRED)
find_package(Kokkos REQUIRED)
# Kokkos' include directory and libraries only, as in the Makefile: its targets also carry the compile options of the Kokkos
# build (e.g. -march from Kokkos_ARCH_*), which the machine blocks deliberately leave out
target_include_directories(GIZMO PRIVATE $<TARGET_PROPERTY:Kokkos::kokkoscore,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(GIZMO PRIVATE $<TARGET_FILE:Kokkos::kokkoscore> $<TARGET_FILE:Kokkos::kokkoscontainers> ${CMAKE_DL_LIBS})
# HDF5's include path and libraries only: its imported target also adds feature-test defines the Makefile build does not set
target_include_directories(GIZMO PRIVATE ${HDF5_C_INCLUDE_DIRS})
target_link_libraries(GIZMO PRIVATE MPI::MPI_CXX OpenMP::OpenMP_CXX ${HDF5_C_LIBRARIES} ZLIB::ZLIB m)

set(FFTW_ROOT "$ENV{FFTW_HOME}" CACHE PATH "FFTW installation (also read from FFTW_HOME)")
unset(FFTW_INCLUDE_DIR CACHE) # searched again on every configure, so a changed Config or FFTW_ROOT takes effect
find_path(FFTW_INCLUDE_DIR fftw3-mpi.h HINTS "${FFTW_ROOT}/include")
if(FFTW_INCLUDE_DIR)
  target_include_directories(GIZMO PRIVATE "${FFTW_INCLUDE_DIR}")
endif()
if(HAS_PMGRID OR HAS_SPECTRUMGRID)
  set(suffix "") # single precision libraries (fftw3f) unless DOUBLEPRECISION_FFTW
  if(NOT HAS_DOUBLE_FFTW)
    set(suffix "f")
  endif()
  unset(FFTW_MPI_LIB CACHE)
  unset(FFTW_LIB CACHE)
  find_library(FFTW_MPI_LIB fftw3${suffix}_mpi HINTS "${FFTW_ROOT}/lib" "${FFTW_ROOT}/lib64" REQUIRED)
  find_library(FFTW_LIB fftw3${suffix} HINTS "${FFTW_ROOT}/lib" "${FFTW_ROOT}/lib64" REQUIRED)
  target_link_libraries(GIZMO PRIVATE "${FFTW_MPI_LIB}" "${FFTW_LIB}")
endif()
