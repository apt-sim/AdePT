# SPDX-FileCopyrightText: 2020 CERN
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.25.2)

# Record the command line invoking the cmake command. Replay with recmake_initial.sh.
include(cmake/RecordCmdLine.cmake)

project(AdePT
  VERSION 0.4.3
  DESCRIPTION "Accelerated detector Particle Transport"
  LANGUAGES C CXX
)

# Minimum VecGeom release; it is also required by the installed AdePTConfig.cmake
set(ADEPT_VECGEOM_MIN_VERSION 2.2.1)

# Set versions of G4VG and covfie that are pulled in the CMake configuration
set(ADEPT_G4VG_VERSION 1.1.0)
set(ADEPT_G4VG_TAG v${ADEPT_G4VG_VERSION})
set(ADEPT_COVFIE_TAG_VERSION 0.15.5)
set(ADEPT_COVFIE_TAG v${ADEPT_COVFIE_TAG_VERSION})
# covfie tag v0.15.5 still exports CMake package version 0.15.3.
set(ADEPT_COVFIE_PACKAGE_VERSION 0.15.3)

#----------------------------------------------------------------------------#
# CMake and Build Settings
#----------------------------------------------------------------------------#
# - Include needed custom/core modules
set(CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake" ${CMAKE_MODULE_PATH})
include(CMakeSettings)
include(CTest)
include(CheckCXXSourceCompiles)

# - Core/C++/CUDA build and dependency settings
# For single-mode generators, default to Optimized with Debug if nothing is specified
if(NOT CMAKE_CONFIGURATION_TYPES)
  set(__DEFAULT_CMAKE_BUILD_TYPE RelWithDebInfo)
  if(CMAKE_BUILD_TYPE)
    set(__DEFAULT_CMAKE_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
  endif()
  set(CMAKE_BUILD_TYPE "${__DEFAULT_CMAKE_BUILD_TYPE}"
    CACHE STRING "Choose the type of build, options are: None Release MinSizeRel Debug RelWithDebInfo."
    FORCE
  )
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# AdePT uses no C++20 modules: skip the dependency scan CMake runs with clang (needs clang-scan-deps)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_CUDA_STANDARD ${CMAKE_CXX_STANDARD})
set(CMAKE_CUDA_STANDARD_REQUIRED ${CMAKE_CXX_STANDARD_REQUIRED})
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_INCLUDE_DIRECTORIES_PROJECT_BEFORE ON)

#----------------------------------------------------------------------------#
# User options
#----------------------------------------------------------------------------#

# Options
option(ADEPT_USE_SURF "Enable surface model navigation on GPU" OFF)
option(ADEPT_ENABLE_WDT "Enable Woodcock tracking" ON)
option(ADEPT_MIXED_PRECISION "Use B-field integration and surface model in mixed precision" OFF)
option(ADEPT_USE_SPLIT_KERNELS "Run split version of the transport kernels" OFF)
option(ADEPT_USE_EXT_BFIELD "Use external B field from file via the covfie library" OFF)
option(ADEPT_ENABLE_NSYS_PROFILING "Compile CUDA profiler API hooks for transport-loop nsys captures" OFF)
set(ADEPT_DEBUG_TRACK 0 CACHE STRING "Debug tracking level (0=off, >0=on with levels)")
option(ADEPT_ENFORCE_STRICT_FLAGS "Enforce strict compiler flags, as also used in CMSSW" OFF)
option(ADEPT_ENABLE_POWER_METER "Compile the code for consumption measurement" OFF)
option(ADEPT_BUILD_TESTING "Build unit and regression tests" OFF)
option(ADEPT_BUILD_EXAMPLES "Build examples" OFF)

# Backend options
# Available backend options
set(_backend_opts CUDA HIP)
set(_backend_default CUDA)
# Set backend option default value and store in CMake cache
set(ADEPT_COMPUTE_BACKEND CUDA CACHE STRING "Backend to compile for")
# Store the possible options in the cache
set_property(CACHE ADEPT_COMPUTE_BACKEND PROPERTY STRINGS ${_backend_opts})
# Check that the selected option is correct
list(FIND _backend_opts "${ADEPT_COMPUTE_BACKEND}" idx)
if(idx EQUAL -1)
    message(FATAL_ERROR
        "Invalid ADEPT_COMPUTE_BACKEND='${ADEPT_COMPUTE_BACKEND}'. Available options: ${_backend_opts}"
    )
endif()

if(ADEPT_COMPUTE_BACKEND STREQUAL CUDA)
  set(ADEPT_USE_CUDA TRUE)
elseif(ADEPT_COMPUTE_BACKEND STREQUAL HIP)
  set(ADEPT_USE_HIP TRUE)
endif()

if(ADEPT_ENABLE_NSYS_PROFILING AND NOT ADEPT_USE_CUDA)
  message(FATAL_ERROR
    "ADEPT_ENABLE_NSYS_PROFILING requires ADEPT_COMPUTE_BACKEND=CUDA because "
    "it uses the CUDA profiler API used by nsys capture ranges."
  )
endif()

if(ADEPT_USE_CUDA)
  enable_language(CUDA)
elseif(ADEPT_USE_HIP)
  enable_language(HIP)
endif()

message(STATUS "${Green}${ADEPT_COMPUTE_BACKEND} backend enabled${ColorReset}")

# Ensure that ctest is enabled when ADEPT_BUILD_TESTING is ON
if(ADEPT_BUILD_TESTING)
  set(BUILD_TESTING ON)

  # Try using GoogleTest from the system/dev toolchain.
  # Set CMAKE_REQUIRE_FIND_PACKAGE_GTest=ON to require a toolchain-provided
  # package, or CMAKE_DISABLE_FIND_PACKAGE_GTest=ON to force the pinned
  # FetchContent fallback.
  set(ADEPT_GTEST_MIN_VERSION 1.17.0)
  find_package(GTest ${ADEPT_GTEST_MIN_VERSION} CONFIG QUIET)

  if(GTest_FOUND)
    message(STATUS "Found GTest at ${GTest_DIR}")
  else()
    message(STATUS "Using FetchContent to import GoogleTest ${ADEPT_GTEST_MIN_VERSION} locally")
    include(FetchContent)
    FetchContent_Declare(
      googletest
      # v1.17.0
      URL https://github.com/google/googletest/archive/52eb8108c5bdec04579160ae17225d66034bd723.zip)
    # For Windows: Prevent overriding the parent project compiler/linker settings.
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    # Do not install gtest itself.
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
  endif()
  unset(ADEPT_GTEST_MIN_VERSION)
endif()

# Compile flag for AdePT SteppingActions on the GPU
set(ADEPT_STEPPINGACTION "NONE" CACHE STRING "SteppingAction: NONE|CMS|LHCb|ATLAS")
set_property(CACHE ADEPT_STEPPINGACTION PROPERTY STRINGS NONE CMS LHCb ATLAS)

if(ADEPT_STEPPINGACTION STREQUAL "CMS")
  set(_ADEPT_STEPACTION_TYPE 1)
elseif(ADEPT_STEPPINGACTION STREQUAL "LHCb")
  set(_ADEPT_STEPACTION_TYPE 2)
elseif(ADEPT_STEPPINGACTION STREQUAL "ATLAS")
  set(_ADEPT_STEPACTION_TYPE 3)
else()
  set(_ADEPT_STEPACTION_TYPE 0)
endif()

message(STATUS "AdePT SteppingAction: ${Green}${ADEPT_STEPPINGACTION} ${ColorReset}")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")

  set(_warn_flags
    -Wall
    -Wextra
    -Wpedantic
    -Wno-non-template-friend
    -Wno-long-long
    -Wreturn-type
    -Wpessimizing-move
    -Wclass-memaccess
    -Wno-cast-function-type
    -Wno-unused-but-set-parameter
    -Wno-ignored-qualifiers
    -Wno-unused-parameter
    -Wunused
    -Wparentheses
    -Wnon-virtual-dtor
    -Wno-unused-local-typedefs
    -Wno-attributes
    -Wno-psabi
  )

  set(_error_flags
    -Werror=main
    -Werror=switch
    -Werror=pointer-arith
    -Werror=overlength-strings
    -Werror=overflow
    -Werror=array-bounds
    -Werror=format-contains-nul
    -Werror=type-limits
    -Werror=return-type
    -Werror=missing-braces
    -Werror=unused-value
    -Werror=unused-label
    -Werror=address
    -Werror=format
    -Werror=sign-compare
    -Werror=write-strings
    -Werror=delete-non-virtual-dtor
    -Werror=strict-aliasing
    -Werror=narrowing
    -Werror=unused-but-set-variable
    -Werror=reorder
    -Werror=unused-variable
    -Werror=conversion-null
    -Werror=return-local-addr
  )

  # In soft mode, convert all -Werror=foo to just -Wfoo
  if(NOT ADEPT_ENFORCE_STRICT_FLAGS)
    set(_converted_errors "")
    foreach(f IN LISTS _error_flags)
      string(REPLACE "-Werror=" "-W" _wflag "${f}")
      list(APPEND _converted_errors "${_wflag}")
    endforeach()
    set(_final_flags ${_warn_flags} ${_converted_errors})
  else()
    message(STATUS "Enabling strict compiler flags")
    set(_final_flags ${_warn_flags} ${_error_flags})
  endif()

  string(JOIN " " _final_flags_str ${_final_flags})
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${_final_flags_str}")
endif()


#----------------------------------------------------------------------------#
# Dependencies
#----------------------------------------------------------------------------#
if(ADEPT_USE_CUDA)
  # With CUDA language enabled above, this should find the toolkit alongside the compiler
  find_package(CUDAToolkit REQUIRED)
  set(ADEPT_DEVICE_RUNTIME CUDA::cudart)
  set(ADEPT_COVFIE_DEVICE covfie::cuda)
elseif(ADEPT_USE_HIP)
  find_package(hip REQUIRED)
  set(ADEPT_DEVICE_RUNTIME hip::host)
  set(ADEPT_COVFIE_DEVICE covfie::hip)
endif()

#Find VecCore with correct backend
set(VecCore_VERSION 0.5.2)
if(ADEPT_USE_CUDA)
  set(VecCore_BACKEND CUDA)
else()
  set(VecCore_BACKEND "")
endif()
find_package(VecCore ${VecCore_VERSION} REQUIRED COMPONENTS ${VecCore_BACKEND})
message(STATUS "Using VecCore version ${Cyan}${VecCore_VERSION}${ColorReset}")

# Before looking for other packages, try to find XercesC explicitly to avoid
# problems with G4HepEm not finding Geant4 11.1 even though we find it here.
find_package(XercesC REQUIRED)

# Find VecGeom geometry headers library. The version check uses the release number VecGeom_VERSION;
# VecGeom_VERSION_STRING may add the git distance and hash of a development build (e.g. '2.2.1-12+abc123').
find_package(VecGeom ${ADEPT_VECGEOM_MIN_VERSION} REQUIRED)

if(ADEPT_USE_CUDA AND NOT VecGeom_CUDA_FOUND)
  message(FATAL_ERROR
    "AdePT requires a VecGeom build with CUDA support when "
    "ADEPT_COMPUTE_BACKEND=CUDA. Rebuild/reinstall VecGeom with CUDA enabled "
    "and point CMake to that installation."
  )
endif()
if(ADEPT_USE_HIP AND NOT VecGeom_HIP_FOUND)
  message(FATAL_ERROR
    "AdePT requires a VecGeom build with HIP support (VECGEOM_ENABLE_HIP) when ADEPT_COMPUTE_BACKEND=HIP."
  )
endif()

if(NOT VecGeom_VERSION_STRING)
  set(VecGeom_VERSION_STRING ${VecGeom_VERSION})
endif()
message(STATUS "Using VecGeom version ${Cyan}${VecGeom_VERSION_STRING}${ColorReset}")

# Check whether VecGeom::vgdml is enabled
if(TARGET VecGeom::vgdml)
  set(VECGEOM_GDML_SUPPORT TRUE)
  add_compile_definitions(VECGEOM_GDML_SUPPORT)
else()
  set(VECGEOM_GDML_SUPPORT FALSE)
  message(STATUS "VecGeom was compiled without GDML support, only in-memory geometry conversion via g4vg will be available")
endif()

# Run split kernels
if (ADEPT_USE_SPLIT_KERNELS)
  add_compile_definitions(ADEPT_USE_SPLIT_KERNELS)
  message(STATUS "${Green}AdePT will run with split kernels${ColorReset}")
endif()
if (ADEPT_ENABLE_NSYS_PROFILING)
  add_compile_definitions(ADEPT_ENABLE_NSYS_PROFILING)
  message(STATUS "${Green}AdePT will compile nsys CUDA profiler hooks${ColorReset}")
endif()
# Check for RK integration precision
if (ADEPT_MIXED_PRECISION)
  message(STATUS "${Green}Using single precision in RK integration${ColorReset}")
  add_compile_definitions(ADEPT_MIXED_PRECISION)
else()
  message(STATUS "${Green}Using double precision in RK integration${ColorReset}")
endif()
# Check for surface model support in VecGeom
if(ADEPT_USE_SURF)
  if(VecGeom_SURF_FOUND)
    if (ADEPT_MIXED_PRECISION)
      message(STATUS "${Green}Using the surface model in VecGeom in mixed precision${ColorReset}")
    else()
      message(STATUS "${Green}Using the surface model in VecGeom in double precision${ColorReset}")
    endif()
    add_compile_definitions(ADEPT_USE_SURF)
    if(ADEPT_ENABLE_WDT)
      message(STATUS "${Magenta}Surface navigation currently disables Woodcock tracking${ColorReset}")
      set(ADEPT_ENABLE_WDT OFF CACHE BOOL "Enable Woodcock tracking" FORCE)
    endif()
  else()
    message(STATUS "${Magenta}No VecGeom surface support. Forcing ADEPT_USE_SURF to OFF${ColorReset}")
    set(ADEPT_USE_SURF OFF CACHE BOOL "Disable using the surface model" FORCE)
  endif()
else()
  message(STATUS "${Green}Using the solid model in VecGeom${ColorReset}")
endif()
if(ADEPT_ENABLE_WDT)
  message(STATUS "${Green}Woodcock tracking enabled${ColorReset}")
  add_compile_definitions(ADEPT_ENABLE_WDT)
else()
  message(STATUS "${Magenta}Woodcock tracking disabled${ColorReset}")
endif()

# Find Geant4, optional for now
find_package(Geant4 REQUIRED)
message(STATUS "Using Geant4 version ${Cyan}${Geant4_VERSION}${ColorReset} from ${Geant4_INCLUDE_DIRS}")

# Build AdePT with the same library type as Geant4:
# prefer static libraries when they are available, otherwise use shared.
if(Geant4_static_FOUND)
  set(_adept_library_type STATIC)
  if(Geant4_shared_FOUND)
    message(STATUS "Both static and shared Geant4 libraries are available; AdePT will use static libraries.")
  endif()
elseif(Geant4_shared_FOUND)
  set(_adept_library_type SHARED)
else()
  message(FATAL_ERROR
    "Could not determine the Geant4 library type: neither "
    "Geant4_static_FOUND nor Geant4_shared_FOUND is set."
  )
endif()
if(ADEPT_USE_HIP)
  # HIP links the relocatable device code into each executable: AdePT libraries must be static
  set(_adept_library_type STATIC)
endif()
message(STATUS "AdePT library type: ${Green}${_adept_library_type}${ColorReset}")

# If both Geant4 STATIC and SHARED are installed, plain Geant4_LIBRARIES still refers to
# the default imported SHARED targets. Remap those targets to their -static siblings
# when AdePT itself is built as a static library.
set(_adept_geant4_libraries)
foreach(_g4lib IN LISTS Geant4_LIBRARIES)
  set(_adept_g4lib ${_g4lib})
  if(_adept_library_type STREQUAL "STATIC" AND _g4lib MATCHES "^Geant4::" AND TARGET "${_g4lib}-static")
    set(_adept_g4lib "${_g4lib}-static")
  endif()
  list(APPEND _adept_geant4_libraries "${_adept_g4lib}")
endforeach()

block()
  set(CMAKE_REQUIRED_INCLUDES ${Geant4_INCLUDE_DIRS})
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  # Check if Geant4 is supports G4VTrackingManager
  # Always available from v11.0, but experiments may backport it to earlier versions
  # so we do a compile check.
  check_cxx_source_compiles([[
    #include "G4VTrackingManager.hh"
    #include "G4Track.hh"

    struct testtm_ : G4VTrackingManager {
      void HandOverOneTrack(G4Track*) override {}
    };

    int main() {
      testtm_ t;
      return 0;
    }
    ]] AdePT_HAS_G4VTRACKINGMANAGER)

  # Include transitive dependencies such as external CLHEP when checking G4Track.hh.
  set(CMAKE_REQUIRED_LIBRARIES ${_adept_geant4_libraries})
  # Check whether G4Track can increment the current step number by nSteps
  check_cxx_source_compiles([[
    #include "G4Track.hh"

    int main() {
      auto increment = static_cast<void (G4Track::*)(G4int)>(&G4Track::IncrementCurrentStepNumber);
      (void)increment;
      return 0;
    }
    ]] ADEPT_HAS_G4TRACK_NSTEP_INCREMENT)
  if(ADEPT_HAS_G4TRACK_NSTEP_INCREMENT)
    add_compile_definitions(ADEPT_HAS_G4TRACK_NSTEP_INCREMENT)
  endif()
endblock()

# Find HepMC3, used by integration examples to load realistic events
find_package(HepMC3 QUIET)
if(HepMC3_FOUND)
  message(STATUS "HepMC3 found ${HEPMC3_INCLUDE_DIR}")
  add_compile_definitions(HEPMC3_FOUND)
endif()

# Find G4VG
# Default to use FetchContent'd G4VG for current ease of use and until CI
# includes an install. Also allows easy testing of upstream patches until
# fully stable across projects.
# NB: Though the option can be switched in a given build directory after the initial
# build, if you have an install of G4VG that could/would be picked up, you may get
# CMake-generate time warnings about safe runtime paths. Generally, you should
# pick one way to pickup G4VG and stick with that throughout the lifetime of
# the build directory.
# The eventual fix for this will be to move to require an external G4VG only
option(ADEPT_USE_BUILTIN_G4VG "Fetch and build G4VG as part of AdePT" ON)
if(ADEPT_USE_BUILTIN_G4VG)
  # Fetch it locally
  include(FetchContent)
  FetchContent_Declare(
    g4vg
    GIT_REPOSITORY https://github.com/celeritas-project/g4vg
    GIT_TAG ${ADEPT_G4VG_TAG}
  )
  # Keep the fetched G4VG library type aligned with AdePT.
  if(_adept_library_type STREQUAL "SHARED")
    set(BUILD_SHARED_LIBS ON)
  else()
    set(BUILD_SHARED_LIBS OFF)
  endif()
  FetchContent_MakeAvailable(g4vg)
  message(STATUS "Using FetchContent to build G4VG as part of AdePT")
else()
  find_package(G4VG ${ADEPT_G4VG_VERSION} REQUIRED)
  message(STATUS "Found G4VG: ${G4VG_DIR}")
endif()

# Find covfie to load external fields from file.
if(ADEPT_USE_EXT_BFIELD)
  # An 3D magnetic field map requires the covfie library.
  # The default is to use an installed covfie version. If no covfie installation is provided,
  # it is fetched from source and made available via FetchContent

  message(STATUS "Compiling with external magnetic field support via covfie")
  add_compile_definitions(ADEPT_USE_EXT_BFIELD)

  find_package(covfie ${ADEPT_COVFIE_PACKAGE_VERSION} QUIET)
  if (covfie_FOUND)
    get_target_property(COVFIE_INCLUDE_DIR covfie::core INTERFACE_INCLUDE_DIRECTORIES)
    message(STATUS "covfie found at: ${COVFIE_INCLUDE_DIR}")
  else()
    set(ADEPT_COVFIE_REPO "https://github.com/acts-project/covfie.git")

    message(STATUS "No covfie provided, fetching from: ${ADEPT_COVFIE_REPO} (tag: ${ADEPT_COVFIE_TAG})")

    include(FetchContent)
    FetchContent_Declare(
      covfie
      GIT_REPOSITORY ${ADEPT_COVFIE_REPO}
      GIT_TAG ${ADEPT_COVFIE_TAG}
    )

    if(ADEPT_USE_HIP)
      set(COVFIE_PLATFORM_HIP ON CACHE BOOL "Enable HIP support in covfie" FORCE)
    else()
      set(COVFIE_PLATFORM_CUDA ON CACHE BOOL "Enable CUDA support in covfie" FORCE)
    endif()
    FetchContent_MakeAvailable(covfie)

    FetchContent_GetProperties(covfie)
    if(NOT covfie_POPULATED)
      message(FATAL_ERROR "Fetching covfie failed!")
    endif()

  endif()
endif()

if(ADEPT_ENABLE_POWER_METER)
  find_package(Power_meter QUIET)
  if(Power_meter_FOUND)
    message(STATUS "Power_meter found ${Power_meter_INCLUDE_DIR}")
  else()
    # Fetch it locally
    include(FetchContent)

    FetchContent_Declare(
      power_meter
      GIT_REPOSITORY https://github.com/apt-sim/power_meter
      GIT_TAG 458fa2f4f72287d7128de25ed570d2803f0fbe89
    )

    FetchContent_MakeAvailable(power_meter)
    message(STATUS "Using FetchContent to build Power_meter")

    FetchContent_GetProperties(power_meter)
    if(NOT power_meter_POPULATED)
      message(FATAL_ERROR "Fetching Power_meter failed!")
    endif()

  endif()
endif()

# Set up debugging levels for CUDA:
# - For RelWithDebInfo (the default), generate line info to enable profiling.
add_compile_options("$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RelWithDebInfo>>:--generate-line-info>")
# - For Debug, generate full debug information - this completely disables optimizations!
add_compile_options("$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:--device-debug>")
# - For both, interleave the source in PTX to enhance the debugging experience.
add_compile_options("$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<OR:$<CONFIG:RelWithDebInfo>,$<CONFIG:Debug>>>:--source-in-ptx>")
# Disable warnings from the CUDA frontend about unknown GCC pragmas - let the compiler decide what it likes.
add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe;--diag_suppress=unrecognized_gcc_pragma>")
# Add track debug as compile definition for CUDA if debugging requested
if(ADEPT_DEBUG_TRACK GREATER 0)
  add_compile_options("$<$<COMPILE_LANGUAGE:CUDA,HIP>:-DADEPT_DEBUG_TRACK=${ADEPT_DEBUG_TRACK}>")
endif()
# HIP: relocatable device code (-fgpu-rdc) comes with VecGeom::vecgeom

find_package(G4HepEm CONFIG REQUIRED)
if(G4HepEm_FOUND)
  message(STATUS "G4HepEm found ${G4HepEm_INCLUDE_DIR}")
endif()
if(ADEPT_USE_HIP AND NOT G4HepEm_hip_FOUND)
  message(FATAL_ERROR "AdePT requires a G4HepEm build with HIP support (G4HepEm_HIP_BUILD) when ADEPT_COMPUTE_BACKEND=HIP.")
endif()

#----------------------------------------------------------------------------#
# Build Targets
#----------------------------------------------------------------------------#
set(ADEPT_CORE_SRCS
  src/transport/g4hepem/AdePTG4HepEmState.cpp
  src/transport/AdePTTransport.cc
  src/transport/AdePTTransport.cu
  src/transport/steps/HostCircularBuffer.cpp
)

set(ADEPT_G4_INTEGRATION_SRCS
  src/g4integration/config/AdePTConfiguration.cc
  src/g4integration/config/AdePTConfigurationMessenger.cc
  src/g4integration/cuda/G4IntegrationRdcFacade.cu
  src/g4integration/geometry/AdePTGeometryBridge.cpp
  src/g4integration/physics_constructors/G4EmStandardPhysics_AdePT.cc
  src/g4integration/physics_constructors/G4EmStandardPhysics_HepEm.cc
  src/g4integration/returned_steps/AdePTGeant4Integration.cpp
  src/g4integration/returned_steps/HandoffValidator.cpp
  src/g4integration/tracking_managers/AdePTTrackingManager.cc
  src/g4integration/tracking_managers/G4HepEmTrackingManagerSpecialized.cc
)

add_library(Core INTERFACE)
target_include_directories(Core
  INTERFACE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/>
)
add_library(AdePT::Core ALIAS Core)

cuda_rdc_add_library(Transport ${_adept_library_type}
  ${ADEPT_CORE_SRCS}
)


cuda_rdc_target_include_directories(Transport
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/>
)

cuda_rdc_target_link_libraries(Transport
  PUBLIC
    Core
    VecGeom::vecgeom
    G4HepEm::g4HepEm
    G4HepEm::g4HepEmData
    G4HepEm::g4HepEmInit
    G4HepEm::g4HepEmRun
    ${ADEPT_DEVICE_RUNTIME}
)
if(ADEPT_USE_EXT_BFIELD)
  # link covfie if external magnetic field usage is enabled
  cuda_rdc_target_link_libraries(Transport
    PUBLIC
      covfie::core
      ${ADEPT_COVFIE_DEVICE}
  )
endif()

# must be defined when compiling the core sources.
target_compile_definitions(Transport
  PRIVATE ADEPT_STEPACTION_TYPE=${_ADEPT_STEPACTION_TYPE}
)
if(TARGET Transport_objects)
  target_compile_definitions(Transport_objects
    PRIVATE ADEPT_STEPACTION_TYPE=${_ADEPT_STEPACTION_TYPE}
  )
endif()

# Public build options seen by the installed headers. Most are boolean: when ON the macro is defined, when OFF
# it is not defined at all, and the headers test it with #ifdef. ADEPT_STEPACTION_TYPE (the selected stepping
# action, 0-3) and ADEPT_DEBUG_TRACK (the debug-track level) instead always carry a value, which the on/off
# scheme cannot express, so the generated header checks them with a value comparison and they are substituted
# into the @...@ placeholders of cmake/AdePTBuildFlags.hh.in directly.
# This one list drives both the exported compile definitions and the generated AdePT/AdePTBuildFlags.hh, so a
# new option cannot end up in only one of them; a configure-time check below additionally fails if an installed
# header tests an unregistered ADEPT_ macro.
set(ADEPT_PUBLIC_BOOL_OPTIONS
  ADEPT_USE_SURF
  ADEPT_ENABLE_WDT
  ADEPT_MIXED_PRECISION
  ADEPT_USE_SPLIT_KERNELS
  ADEPT_USE_EXT_BFIELD
  ADEPT_ENABLE_NSYS_PROFILING
  ADEPT_ENABLE_POWER_METER
)
set(ADEPT_PUBLIC_CONFIG_DEFINITIONS
  ADEPT_STEPACTION_TYPE=${_ADEPT_STEPACTION_TYPE}
  $<$<BOOL:${ADEPT_DEBUG_TRACK}>:ADEPT_DEBUG_TRACK=${ADEPT_DEBUG_TRACK}>
)
# Values for the placeholders of cmake/AdePTBuildFlags.hh.in
set(ADEPT_STEPACTION_TYPE_VALUE ${_ADEPT_STEPACTION_TYPE})
if(ADEPT_DEBUG_TRACK)
  set(ADEPT_DEBUG_TRACK_VALUE ${ADEPT_DEBUG_TRACK})
else()
  set(ADEPT_DEBUG_TRACK_VALUE 0)
endif()
# For every boolean option, export the compile definition and generate the matching block of the header:
# an installation built WITH the option defines the macro (a consumer defining it as well is consistent and
# harmless), while for an installation built WITHOUT it a consumer-defined macro becomes a compile error,
# because that consumer would otherwise see different header content, and even different struct layouts,
# than the installed library was built with.
set(ADEPT_OPTIONAL_FLAG_BLOCKS "")
foreach(_flag IN LISTS ADEPT_PUBLIC_BOOL_OPTIONS)
  list(APPEND ADEPT_PUBLIC_CONFIG_DEFINITIONS $<$<BOOL:${${_flag}}>:${_flag}>)
  if(${_flag})
    string(APPEND ADEPT_OPTIONAL_FLAG_BLOCKS "\n#ifndef ${_flag}\n#define ${_flag} 1\n#endif\n")
  else()
    string(APPEND ADEPT_OPTIONAL_FLAG_BLOCKS
      "\n#ifdef ${_flag}\n#error \"${_flag} is defined, but this AdePT installation was built without it\"\n#endif\n")
  endif()
endforeach()
target_compile_definitions(Transport
  PUBLIC
    ${ADEPT_PUBLIC_CONFIG_DEFINITIONS}
)

# Record the build options in a generated, installed header: the installed headers then describe the library
# they were built with, and consumers need no compile definitions (the definitions above are kept for consumers
# whose own sources test the macros before including any AdePT header). An option passed anyway must agree with
# the installation; a mismatch is a compile error in the generated header.
configure_file(cmake/AdePTBuildFlags.hh.in "${PROJECT_BINARY_DIR}/include/AdePT/AdePTBuildFlags.hh" @ONLY)
install(FILES "${PROJECT_BINARY_DIR}/include/AdePT/AdePTBuildFlags.hh"
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/AdePT)

# No installed header may test an ADEPT_ macro that is not registered above: new public build options must be
# added to ADEPT_PUBLIC_BOOL_OPTIONS (or handled explicitly), so they cannot be overlooked here. The scan
# covers the ADEPT_ prefix, so new options must use it.
set(_adept_known_flag_macros ${ADEPT_PUBLIC_BOOL_OPTIONS} ADEPT_STEPACTION_TYPE ADEPT_DEBUG_TRACK
    # defined by the headers themselves (compiler-context helpers and include guards):
    ADEPT_DEBUG ADEPT_DEVICE_COMPILE ADEPT_DEVICE_SOURCE ADEPT_DEVICE_DEBUG ADEPT_G4HEPEM_GAMMA_ICC_INCLUDED
    # experimental leftover in HostTrackDataMapper.hh: no build system defines it and the experiments do not
    # use it; it is pending removal rather than promotion to a build option:
    ADEPT_USE_ORIGINNAVSTATE)
file(GLOB_RECURSE _adept_public_headers
  "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hh"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp" "${CMAKE_CURRENT_SOURCE_DIR}/include/*.cuh"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/*.icc")
foreach(_header IN LISTS _adept_public_headers)
  file(STRINGS "${_header}" _adept_pp_lines REGEX "^[ \t]*#[ \t]*(el)?if")
  foreach(_line IN LISTS _adept_pp_lines)
    string(REGEX MATCHALL "ADEPT_[A-Z0-9_]+" _adept_macros "${_line}")
    foreach(_macro IN LISTS _adept_macros)
      if(NOT _macro IN_LIST _adept_known_flag_macros)
        message(FATAL_ERROR "Installed header ${_header} tests the unregistered macro ${_macro}. "
          "Register it in ADEPT_PUBLIC_BOOL_OPTIONS (or handle it explicitly) next to AdePTBuildFlags.hh.")
      endif()
    endforeach()
  endforeach()
endforeach()

# Use descriptive install names while keeping short CMake target names.
set_target_properties(Transport PROPERTIES OUTPUT_NAME adept_transport)
if(TARGET Transport_static)
  set_target_properties(Transport_static PROPERTIES OUTPUT_NAME adept_transport_static)
endif()
if(TARGET Transport_final)
  set_target_properties(Transport_final PROPERTIES OUTPUT_NAME adept_transport_final)
endif()

# This needs to be after the cuda_rdc_target_include_directories when
# using v10 of CudaRdcUtils.cmake
cuda_rdc_add_library(AdePT::Transport ALIAS Transport)

# Keep the experiment-facing library as a true RDC target so exported consumers
# can propagate the middle/final transport mapping across their own device-link.
cuda_rdc_add_library(G4Integration ${_adept_library_type}
  ${ADEPT_G4_INTEGRATION_SRCS}
)

cuda_rdc_target_include_directories(G4Integration
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/>
)
cuda_rdc_add_library(AdePT::G4Integration ALIAS G4Integration)

cuda_rdc_target_link_libraries(G4Integration
  PUBLIC
    Transport
    Core
    VecGeom::vecgeom
    $<$<BOOL:${VECGEOM_GDML_SUPPORT}>:VecGeom::vgdml>
    ${_adept_geant4_libraries}
    G4VG::g4vg
    $<$<BOOL:${ADEPT_ENABLE_POWER_METER}>:Power_meter::Power_meter>
)

set_target_properties(G4Integration PROPERTIES OUTPUT_NAME adept_g4integration)
if(TARGET G4Integration_static)
  set_target_properties(G4Integration_static PROPERTIES OUTPUT_NAME adept_g4integration_static)
endif()
if(TARGET G4Integration_final)
  set_target_properties(G4Integration_final PROPERTIES OUTPUT_NAME adept_g4integration_final)
endif()

if(ADEPT_BUILD_TESTING)
  add_subdirectory(test)
endif()
if(ADEPT_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

####################################################################################################

include(CMakePackageConfigHelpers)
string(TOLOWER "${ADEPT_COMPUTE_BACKEND}" ADEPT_G4HEPEM_BACKEND)
#Generate the configuration file from the template and save it to the build directory
configure_package_config_file(cmake/${PROJECT_NAME}Config.cmake.in
  "${PROJECT_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/${PROJECT_NAME}Config.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
  PATH_VARS CMAKE_INSTALL_INCLUDEDIR
)

# HIP: the .cu sources of all targets (libraries, tests, examples) are compiled by the HIP language
if(ADEPT_USE_HIP)
  function(adept_hip_sources dir)
    get_property(_targets DIRECTORY ${dir} PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_target ${_targets})
      get_target_property(_sources ${_target} SOURCES)
      get_target_property(_source_dir ${_target} SOURCE_DIR)
      if(NOT _sources)
        continue()
      endif()
      list(FILTER _sources INCLUDE REGEX "\\.cu$")
      foreach(_source ${_sources})
        if(NOT IS_ABSOLUTE ${_source})
          set(_source ${_source_dir}/${_source})
        endif()
        set_source_files_properties(${_source} DIRECTORY ${_source_dir} PROPERTIES LANGUAGE HIP)
      endforeach()
    endforeach()
    get_property(_subdirs DIRECTORY ${dir} PROPERTY SUBDIRECTORIES)
    foreach(_subdir ${_subdirs})
      adept_hip_sources(${_subdir})
    endforeach()
  endfunction()
  adept_hip_sources(${PROJECT_SOURCE_DIR})
endif()

# Install RDC targets one by one. With the current CudaRdcUtils helper,
# batching multiple targets in a single cuda_rdc_install(...) call can drop
# sibling *_static/*_final exports from the generated package config.
cuda_rdc_install(TARGETS Core
  EXPORT ${PROJECT_NAME}Targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

cuda_rdc_install(TARGETS Transport
  EXPORT ${PROJECT_NAME}Targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

cuda_rdc_install(TARGETS G4Integration
  EXPORT ${PROJECT_NAME}Targets
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

#Install the headers
install(DIRECTORY include/AdePT
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

#Install the configuration file
install(FILES "${PROJECT_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/AdePTConfig.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)

# Export the targets file
export(EXPORT ${PROJECT_NAME}Targets
  NAMESPACE ${PROJECT_NAME}::
  FILE "${PROJECT_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/${PROJECT_NAME}Targets.cmake"
)

#Install the targets file
install(EXPORT ${PROJECT_NAME}Targets
  NAMESPACE ${PROJECT_NAME}::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)
