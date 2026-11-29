// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <AdePT/transport/support/SystemOfUnits.h>

/// @brief Cuts of the ATLAS stepping action (ADEPT_STEPPINGACTION=ATLAS), copied to the GPU.
/// @details They mirror Athena's DeadMaterialShower fast simulation model (Athena property names in brackets) and are
/// set by Athena through AdePTConfiguration::SetATLASSteppingActionConfig. The defaults are the Athena defaults.
struct ATLASSteppingActionParams {
  /// In the DeadMaterialShower regions, e+- and gammas up to deadMaterialShowerHighEnergy are killed at |z| >= this
  /// [ZCutoff]
  double deadMaterialShowerZCutoff{5698. * copcore::units::mm};
  double deadMaterialShowerHighEnergy{1000. * copcore::units::GeV}; ///< [HighEnergy]
  /// In the DeadMaterialShower regions, e+- below this energy are killed at |z| < deadMaterialShowerZCutoff [LowEnergy]
  double deadMaterialShowerLowEnergy{0.};
};
