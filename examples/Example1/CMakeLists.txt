# SPDX-FileCopyrightText: 2023 CERN
# SPDX-License-Identifier: Apache-2.0

SET(CMAKE_EXE_LINKER_FLAGS "-Wl,--disable-new-dtags")

if(NOT TARGET G4HepEm::g4HepEm)
  message(STATUS "Disabling example1 (needs G4HepEm)")
  return()
endif()

if(NOT Geant4_gdml_FOUND)
  message(STATUS "Disabling example1 (needs Geant4 with GDML support)")
  return()
endif()
if(NOT AdePT_HAS_G4VTRACKINGMANAGER)
  message(STATUS "Disabling example1 (needs G4VTrackingManger interface available starting with geant4-11-00)")
  return()
endif()

set(sources_g4
  ${PROJECT_SOURCE_DIR}/examples/common/src/ParticleGun.cc
  ${PROJECT_SOURCE_DIR}/examples/common/src/ParticleGunMessenger.cc
  ${PROJECT_SOURCE_DIR}/examples/common/src/FTFP_BERT_HepEm.cc
  ${PROJECT_SOURCE_DIR}/examples/common/src/FTFP_BERT_AdePT.cc
  src/ActionInitialisation.cc
  src/DetectorConstruction.cc
  src/DetectorMessenger.cc
  src/EventAction.cc
  src/EventActionMessenger.cc
  src/SteppingAction.cc
  src/SimpleHit.cc
  src/PrimaryGeneratorAction.cc
  src/RunAction.cc
  src/SensitiveDetector.cc
)

if(HepMC3_FOUND)
  set(sources_hepmc3
    ${PROJECT_SOURCE_DIR}/examples/common/src/HepMC3G4AsciiReader.cc
    ${PROJECT_SOURCE_DIR}/examples/common/src/HepMC3G4AsciiReaderMessenger.cc
    ${PROJECT_SOURCE_DIR}/examples/common/src/HepMC3G4Interface.cc
  )
endif()

# example1
add_executable(example1 example1.cpp ${sources_g4} ${sources_hepmc3})
target_include_directories(example1
  PRIVATE
    ${PROJECT_SOURCE_DIR}/examples/Example1/include
    ${PROJECT_SOURCE_DIR}/examples/Example1
    ${PROJECT_SOURCE_DIR}/examples/common/include
    ${HEPMC3_INCLUDE_DIR}
)
cuda_rdc_target_link_libraries(example1
  PRIVATE
    ${HEPMC3_LIBRARIES}
    ${HEPMC3_FIO_LIBRARIES}
    AdePT::G4Integration
)

# Install macros and geometry file
SET(GDML ${PROJECT_BINARY_DIR}/cms2018_sd.gdml)
configure_file("macros/example1.mac.in" "${PROJECT_BINARY_DIR}/example1.mac")
configure_file("macros/example1_ttbar.mac.in" "${PROJECT_BINARY_DIR}/example1_ttbar.mac")
configure_file("macros/example1_ttbar_LHCb.mac.in" "${PROJECT_BINARY_DIR}/example1_ttbar_LHCb.mac")
configure_file("macros/example1_ttbar_noadept.mac.in" "${PROJECT_BINARY_DIR}/example1_ttbar_noadept.mac")

# The handoff test needs a field: 3.8 T, uniform or, with ADEPT_USE_EXT_BFIELD, a constant covfie map. The map generator
# comes with the regression tests.
set(HANDOFF_FIELD_SETUP "")
if(NOT ADEPT_USE_EXT_BFIELD)
  set(HANDOFF_FIELD_SETUP "/detector/setField 0 0 3.8 tesla")
elseif(TARGET generate_constant_covfie_field)
  set(HANDOFF_FIELD_FILE "${PROJECT_BINARY_DIR}/constant_3.8T_bfield.cvf")
  add_custom_command(
    OUTPUT "${HANDOFF_FIELD_FILE}"
    COMMAND generate_constant_covfie_field "${HANDOFF_FIELD_FILE}" 0 0 3.8
    DEPENDS generate_constant_covfie_field
    VERBATIM
  )
  add_custom_target(example1_handoff_bfield_file DEPENDS "${HANDOFF_FIELD_FILE}")
  add_dependencies(example1 example1_handoff_bfield_file)
  set(HANDOFF_FIELD_SETUP "/detector/setCovfieBfieldFile ${HANDOFF_FIELD_FILE}\n/adept/setCovfieBfieldFile ${HANDOFF_FIELD_FILE}")
endif()
configure_file("macros/example1_handoff.mac.in" "${PROJECT_BINARY_DIR}/example1_handoff.mac")

# Tests

add_test(NAME example1-g4vg
  COMMAND $<TARGET_FILE:example1> -m ${PROJECT_BINARY_DIR}/example1.mac
)

# Handoff validation (/adept/validateHandoff) with only EcalRegion on the GPU, in a 3.8 T field.
if(HANDOFF_FIELD_SETUP)
  add_test(NAME example1-handoff
    COMMAND ${CMAKE_COMMAND} -DEXAMPLE1=$<TARGET_FILE:example1> -DMACRO=${PROJECT_BINARY_DIR}/example1_handoff.mac
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunHandoffTest.cmake
  )
  set_tests_properties(example1-handoff PROPERTIES LABELS validation)
endif()

# Validate supported and unsupported field commands without initializing transport.
add_test(NAME example1-field-ui
  COMMAND ${CMAKE_COMMAND} -DAPPLICATION=$<TARGET_FILE:example1> -DEXT_BFIELD=${ADEPT_USE_EXT_BFIELD}
          -P ${PROJECT_SOURCE_DIR}/test/regression/scripts/test_field_ui_commands.cmake
)
set_tests_properties(example1-field-ui PROPERTIES LABELS unit TIMEOUT 120)
