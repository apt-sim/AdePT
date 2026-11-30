// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <AdePT/AdePTBuildFlags.hh>

namespace adeptint {

/// @brief Auxiliary logical volume data. This stores in the same structure the material-cuts couple index,
/// the sensitive volume handler index and the flag if the region is active for AdePT.
struct VolAuxData {
  int fSensIndex{-1};   ///< index of handler for sensitive volumes (-1 means non-sensitive)
  int fMCIndex{0};      ///< material-cut couple index in G4HepEm
  int fGPUregionId{-1}; ///< GPU region index, corresponds to G4Region.instanceID if tracked on GPU, -1 otherwise
#if defined(ADEPT_STEPACTION_TYPE) && (ADEPT_STEPACTION_TYPE == 1)
  bool fCMSDeadRegion{false};       ///< CMS-only flag: tracks entering this volume are killed by the stepping action
  bool fCMSLowDensityRegion{false}; ///< CMS-only flag: no low-energy secondaries are created in this volume
  /// CMS-only flag: gamma Russian roulette only applies to tracks accepted by the host predicate (CMSSW ECAL rule)
  bool fCMSGammaRussianRouletteRestricted{false};
  double fCMSGammaRussianRouletteProbability{1.}; ///< CMS-only: survival probability of gammas born in this volume
#endif
#if defined(ADEPT_STEPACTION_TYPE) && (ADEPT_STEPACTION_TYPE == 3)
  bool fAtlasPhotonRussianRoulette{false}; ///< ATLAS-only flag: apply photon Russian Roulette to gammas born here
  bool fAtlasDeadRegion{false}; ///< ATLAS-only flag: tracks entering this volume are killed by the stepping action
  /// ATLAS-only flag: the stepping action applies the kill of Athena's DeadMaterialShower in this volume
  bool fAtlasDeadMaterialShower{false};
#endif
};

/// @brief Non-owning process-wide view of the auxiliary volume data on host and device.
struct VolAuxArray {
  int fNumVolumes{0};
  VolAuxData *fAuxData{nullptr};     ///< transport-owned array of auxiliary volume data on host
  VolAuxData *fAuxData_dev{nullptr}; ///< transport-owned allocation of auxiliary volume data on device

  static VolAuxArray &GetInstance()
  {
    static VolAuxArray theAuxArray;
    return theAuxArray;
  }
};

} // namespace adeptint
