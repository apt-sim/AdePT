// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <AdePT/transport/config/ATLASSteppingActionParams.hh>

#include <string>
#include <vector>

/// @brief Configuration of the ATLAS stepping action (ADEPT_STEPPINGACTION=ATLAS), set by Athena.
/// @details Athena kills particles without an energy deposit in some regions with kill-only fast simulation models.
/// The ATLAS stepping action implements these models on the GPU, so that their regions can be transported on the GPU.
/// This configuration must mirror the Athena configuration of the models. The regions must exist in the geometry.
struct ATLASSteppingActionConfig {
  ATLASSteppingActionParams params;     ///< cuts copied to the GPU
  std::vector<std::string> deadRegions; ///< all tracks are killed in these regions (SimpleFastKiller)
  /// The DeadMaterialShower kill of ATLASSteppingActionParams applies in these regions
  std::vector<std::string> deadMaterialShowerRegions;
};
