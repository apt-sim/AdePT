# SPDX-FileCopyrightText: 2020 CERN
# SPDX-License-Identifier: Apache-2.0

#----------------------------------------------------------------------------#
# Helper Macros/Functions
#----------------------------------------------------------------------------#
function(build_header_only_tests)
  foreach(TEST IN LISTS ARGN)
    get_filename_component(TARGET_NAME ${TEST} NAME_WE)
    add_executable(${TARGET_NAME} ${TEST})
    target_include_directories(${TARGET_NAME} PRIVATE ${PROJECT_SOURCE_DIR}/include)
  endforeach()
endfunction()

function(build_linked_tests LINK_TARGET)
  foreach(TEST IN LISTS ARGN)
    get_filename_component(TARGET_NAME ${TEST} NAME_WE)
    add_executable(${TARGET_NAME} ${TEST})
    #set_target_properties(${TARGET_NAME} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    cuda_rdc_target_link_libraries(${TARGET_NAME} PRIVATE ${LINK_TARGET})
  endforeach()
endfunction()

include(GoogleTest)

function(build_gtest_tests LINK_TARGET)
  foreach(TEST IN LISTS ARGN)
    get_filename_component(TARGET_NAME ${TEST} NAME_WE)
    add_executable(${TARGET_NAME} ${TEST})
    cuda_rdc_target_link_libraries(${TARGET_NAME} PRIVATE ${LINK_TARGET} GTest::gtest_main)
    gtest_discover_tests(${TARGET_NAME}
      DISCOVERY_MODE PRE_TEST
      PROPERTIES LABELS "unit")
  endforeach()
endfunction()

function(build_header_only_gtest_tests)
  foreach(TEST IN LISTS ARGN)
    get_filename_component(TARGET_NAME ${TEST} NAME_WE)
    add_executable(${TARGET_NAME} ${TEST})
    target_include_directories(${TARGET_NAME} PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_link_libraries(${TARGET_NAME} PRIVATE GTest::gtest_main)
    gtest_discover_tests(${TARGET_NAME}
      DISCOVERY_MODE PRE_TEST
      PROPERTIES LABELS "unit")
  endforeach()
endfunction()

function(add_to_test)
  foreach(TEST IN LISTS ARGN)
    get_filename_component(TARGET_NAME ${TEST} NAME_WE)
    add_test(NAME ${TARGET_NAME} COMMAND ${TARGET_NAME})
  endforeach()
endfunction()

#----------------------------------------------------------------------------#
# Common Data
#----------------------------------------------------------------------------#
# Keep unit tests aligned with regression tests by using the in-repo geometry.
configure_file(${PROJECT_SOURCE_DIR}/examples/data/cms2018_sd.gdml ${PROJECT_BINARY_DIR}/cms2018_sd.gdml)

#----------------------------------------------------------------------------#
# Basic Unit Tests
#----------------------------------------------------------------------------#
set(ADEPT_HEADER_ONLY_UNIT_TESTS
  test_header_only_include.cpp  # Include smoke test for header-only AdePT utilities
  test_ranluxpp.cu             # Unit test for RANLUX++
)

set(ADEPT_HEADER_ONLY_GTESTS
  test_atomic.cu               # Unit tests for host/device atomic operations
  test_mparray.cu              # Unit tests for the multi-producer array
  test_queue.cu                # Unit tests for mpmc_bounded_queue
  test_slot_manager.cu         # Unit tests for SlotManager ownership and device behavior
  test_track_block.cu          # Unit tests for BlockData
  test_variable_size_obj_allocator.cu # Unit tests for CPU/CUDA variable-size allocators
)

set(ADEPT_TRANSPORT_UNIT_TESTS
  test_hostCircularBuffer.cpp  # Unit test for HostCircularBuffer
  # test_Bfield_step_debugger.cpp # experimental test to debug single stuck rays in AdePT
)

set(ADEPT_TRANSPORT_GTESTS
  test_bfield.cpp              # Deterministic B-field integration tests
  test_bfield_navigation.cpp   # B-field RK/navigation handoff tests
)

if(ADEPT_STEPPINGACTION STREQUAL "ATLAS")
  list(APPEND ADEPT_TRANSPORT_GTESTS
    test_atlas_truth_selection.cu
    test_atlas_kill_regions.cu   # Kills of Athena's kill-only fast simulation models
  )
endif()

set(ADEPT_TRANSPORT_UTILITIES
  compare_integration_precision.cpp # Diagnostic utility for generating float vs double trajectories
)

set(ADEPT_G4_INTEGRATION_UNIT_TESTS
)

set(ADEPT_G4_INTEGRATION_GTESTS
  test_hostTrackDataMapper.cpp # Unit test for hostTrackDataMapper
  test_geometry_bridge.cpp     # Unit test for AdePTGeometryBridge replica traversal
  test_returned_creator_process.cpp # Regression test for secondary creator-process decoding
  test_returned_step_number.cpp # Regression test for replayed parent step numbers
  test_returned_world_exit.cpp # Regression test for replayed world-exit touchables
  test_replayed_step_points.cpp # Regression test for replayed step-point mass and statistical weight
  test_replayed_user_information.cpp # Regression test for user information attached during replays without host data
  test_returned_track_boundary.cpp # Regression test for zero-step CPU/GPU boundary handovers
  test_handoff_validation.cpp # Unit test for the handoff validation (/adept/validateHandoff)
  test_return_step_options.cpp # Unit test for freezing GPU return-step options
  test_energy_loss_fluctuation.cpp # Regression test: AdePT physics keeps the Geant4 energy loss fluctuations
)

set(ADEPT_G4_INTEGRATION_UTILITIES)
if(Geant4_gdml_FOUND)
  list(APPEND ADEPT_G4_INTEGRATION_UTILITIES
    benchmark_navigation_history.cpp # Full-GDML reconstruction equivalence/performance benchmark
  )
endif()
if(Geant4_gdml_FOUND AND VECGEOM_GDML_SUPPORT)
  list(APPEND ADEPT_G4_INTEGRATION_GTESTS
    test_geometry_bridge_cms.cpp # Unit test comparing CMS GDML VGDML and G4VG placement trees
  )
else()
  message(STATUS "Disabling test_geometry_bridge_cms (needs Geant4 and VecGeom GDML support)")
endif()

if(ADEPT_USE_EXT_BFIELD)
  list(APPEND ADEPT_TRANSPORT_UNIT_TESTS
    test_general_magnetic_field.cu # Unit test for device-side Covfie field evaluation
  )
  list(APPEND ADEPT_G4_INTEGRATION_UNIT_TESTS
    test_covfie_field.cpp       # Unit test for Geant4-side Covfie field loading
  )
endif()

add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;>")

build_header_only_tests(${ADEPT_HEADER_ONLY_UNIT_TESTS})
build_header_only_gtest_tests(${ADEPT_HEADER_ONLY_GTESTS})
# Exercise container factory validation with debug assertions disabled in every build type.
target_compile_definitions(test_queue PRIVATE NDEBUG)
target_compile_definitions(test_track_block PRIVATE NDEBUG)
target_compile_definitions(test_variable_size_obj_allocator PRIVATE NDEBUG)
build_linked_tests(AdePT::Transport ${ADEPT_TRANSPORT_UNIT_TESTS} ${ADEPT_TRANSPORT_UTILITIES})
build_gtest_tests(AdePT::Transport ${ADEPT_TRANSPORT_GTESTS})
if(ADEPT_ENABLE_WDT)
  # Own the device globals instead of importing hidden symbols from Transport.
  add_executable(test_woodcock_helper test_woodcock_helper.cu test_woodcock_helper_geometry.cpp)
  cuda_rdc_target_link_libraries(test_woodcock_helper PRIVATE
    AdePT::Core VecGeom::vecgeom G4HepEm::g4HepEmData ${ADEPT_DEVICE_RUNTIME} GTest::gtest_main)
  if(ADEPT_USE_EXT_BFIELD)
    target_link_libraries(test_woodcock_helper PRIVATE covfie::core $<IF:$<BOOL:${ADEPT_USE_HIP}>,covfie::hip,covfie::cuda>)
  endif()
  set_target_properties(test_woodcock_helper PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  gtest_discover_tests(test_woodcock_helper
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "unit")
endif()
if(ADEPT_USE_SPLIT_KERNELS AND ADEPT_USE_CUDA)
  # Compile the real kernels with test-owned globals, without a second copy from Transport.
  add_executable(test_split_step_start_kill test_split_step_start_kill.cu)
  if(ADEPT_ENABLE_WDT)
    target_sources(test_split_step_start_kill PRIVATE test_woodcock_helper_geometry.cpp)
  endif()
  cuda_rdc_target_link_libraries(test_split_step_start_kill PRIVATE
    AdePT::Core VecGeom::vecgeom G4HepEm::g4HepEmRun G4HepEm::g4HepEmData ${ADEPT_DEVICE_RUNTIME} GTest::gtest_main)
  if(ADEPT_USE_EXT_BFIELD)
    target_link_libraries(test_split_step_start_kill PRIVATE covfie::core $<IF:$<BOOL:${ADEPT_USE_HIP}>,covfie::hip,covfie::cuda>)
  endif()
  add_test(NAME test_split_step_start_kill COMMAND test_split_step_start_kill)
  set_tests_properties(test_split_step_start_kill PROPERTIES LABELS "unit;validation")
endif()
if(ADEPT_USE_SPLIT_KERNELS AND ADEPT_USE_CUDA)
  add_executable(test_split_electron_msc test_split_electron_msc.cu)
  # Compile the production kernel with test-owned globals; no Transport symbol exports are required.
  cuda_rdc_target_link_libraries(test_split_electron_msc PRIVATE
    AdePT::Core VecGeom::vecgeom G4HepEm::g4HepEmRun G4HepEm::g4HepEmData ${ADEPT_DEVICE_RUNTIME} GTest::gtest_main)
  if(ADEPT_USE_EXT_BFIELD)
    target_link_libraries(test_split_electron_msc PRIVATE covfie::core $<IF:$<BOOL:${ADEPT_USE_HIP}>,covfie::hip,covfie::cuda>)
  endif()
  set_target_properties(test_split_electron_msc PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  gtest_discover_tests(test_split_electron_msc
    DISCOVERY_MODE PRE_TEST
    PROPERTIES LABELS "validation")
endif()
build_gtest_tests(AdePT::G4Integration ${ADEPT_G4_INTEGRATION_GTESTS})
build_linked_tests(AdePT::G4Integration ${ADEPT_G4_INTEGRATION_UTILITIES})
if(TARGET test_geometry_bridge_cms)
  target_compile_definitions(test_geometry_bridge_cms
    PRIVATE
      ADEPT_CMS2018_GDML="${PROJECT_BINARY_DIR}/cms2018_sd.gdml"
  )
endif()
build_linked_tests(AdePT::G4Integration ${ADEPT_G4_INTEGRATION_UNIT_TESTS})

if(ADEPT_USE_EXT_BFIELD)
  foreach(TARGET_NAME test_covfie_field test_general_magnetic_field)
    target_include_directories(${TARGET_NAME}
      PRIVATE
        ${PROJECT_SOURCE_DIR}/test/common
        ${PROJECT_SOURCE_DIR}/examples/common/include
    )
  endforeach()
endif()

set(ADEPT_UNIT_TESTS
  ${ADEPT_HEADER_ONLY_UNIT_TESTS}
  ${ADEPT_TRANSPORT_UNIT_TESTS}
  ${ADEPT_G4_INTEGRATION_UNIT_TESTS}
)

add_to_test(${ADEPT_UNIT_TESTS})

set(ADEPT_UNIT_TEST_NAMES
  test_header_only_include
  test_ranluxpp
  test_hostCircularBuffer
)
if(ADEPT_USE_EXT_BFIELD)
  list(APPEND ADEPT_UNIT_TEST_NAMES
    test_covfie_field
    test_general_magnetic_field
  )
endif()
set_tests_properties(${ADEPT_UNIT_TEST_NAMES} PROPERTIES LABELS "unit")
