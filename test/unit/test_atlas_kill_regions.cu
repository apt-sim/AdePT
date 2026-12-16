// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

#include <AdePT/transport/kernels/AdePTSteppingAction.cuh>
#include <AdePT/transport/support/SystemOfUnits.h>
#include <gtest/gtest.h>

#include "DeviceVisibleMemory.hh"

#include <array>
#include <algorithm>

namespace {
enum class Region { Other, DeadMaterialShower, Dead };

struct KillCase {
  bool charged;
  double eKin;
  double z;
  Region region;
  bool expectedAlive;
};

struct KillResult {
  bool alive;
  double eKin;
  double edep;
};

__global__ void ApplyFastSimulationKills(KillCase const *cases, KillResult *results, unsigned int count,
                                         ATLASSteppingActionParams params)
{
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  adeptint::VolAuxData auxData;
  auxData.fAtlasDeadMaterialShower = cases[i].region == Region::DeadMaterialShower;
  auxData.fAtlasDeadRegion         = cases[i].region == Region::Dead;
  const vecgeom::Vector3D<double> pos{120., -80., cases[i].z};
  bool alive  = true;
  double eKin = cases[i].eKin;
  double edep = 0.;
  if (cases[i].charged) {
    adept::SteppingAction::ATLASAction::ElectronAction(alive, eKin, edep, pos, 0., auxData, nullptr, params);
  } else {
    adept::SteppingAction::ATLASAction::GammaAction(alive, eKin, edep, pos, 0., auxData, nullptr, params);
  }
  results[i] = {alive, eKin, edep};
}
} // namespace

// The kills reproduce the triggers of Athena's DeadMaterialShower (behind the z cut up to HighEnergy, in front of it
// only e+- below LowEnergy) and SimpleFastKiller (everything), without an energy deposit.
TEST(ATLASKillRegions, FollowAthenaKillOnlyFastSimulationModels)
{
  using namespace copcore::units;
  constexpr bool e = true;
  constexpr bool g = false;
  // The default parameters are the Athena defaults: ZCutoff 5698 mm, HighEnergy 1 TeV, LowEnergy 0.
  const ATLASSteppingActionParams params;
  const std::array<KillCase, 12> cases{{
      // other regions: nothing is killed
      {e, 1. * GeV, 10000. * mm, Region::Other, true},
      {g, 1. * GeV, -10000. * mm, Region::Other, true},
      // SimpleFastKiller: every track at any position and energy
      {g, 1. * keV, 0., Region::Dead, false},
      {e, 10. * TeV, -20000. * mm, Region::Dead, false},
      // DeadMaterialShower: nothing is killed in front of the z cut
      {e, 1. * keV, 5697.9 * mm, Region::DeadMaterialShower, true},
      {g, 1. * keV, -5697.9 * mm, Region::DeadMaterialShower, true},
      // behind the z cut, on both sides, including both edges
      {e, 1. * GeV, 5698. * mm, Region::DeadMaterialShower, false},
      {e, 1. * GeV, -5698. * mm, Region::DeadMaterialShower, false},
      {g, 1. * TeV, 6000. * mm, Region::DeadMaterialShower, false},
      {g, 1.000001 * TeV, -6000. * mm, Region::DeadMaterialShower, true},
      {e, 1.000001 * TeV, 6000. * mm, Region::DeadMaterialShower, true},
      {g, 1. * keV, 20000. * mm, Region::DeadMaterialShower, false},
  }};

  KillCase *deviceCases = nullptr;
  KillResult *results   = nullptr;
  ASSERT_EQ(adept_test::MallocDeviceVisible(&deviceCases, sizeof(cases)), ADEPT_DEVICE_API_SYMBOL(Success));
  ASSERT_EQ(adept_test::MallocDeviceVisible(&results, cases.size() * sizeof(KillResult)),
            ADEPT_DEVICE_API_SYMBOL(Success));
  std::copy(cases.begin(), cases.end(), deviceCases);
  ApplyFastSimulationKills<<<1, 32>>>(deviceCases, results, cases.size(), params);
  ASSERT_EQ(ADEPT_DEVICE_API_SYMBOL(DeviceSynchronize)(), ADEPT_DEVICE_API_SYMBOL(Success));
  for (std::size_t i = 0; i < cases.size(); ++i) {
    EXPECT_EQ(results[i].alive, cases[i].expectedAlive) << "case " << i;
    EXPECT_EQ(results[i].eKin, cases[i].expectedAlive ? cases[i].eKin : 0.) << "case " << i;
    EXPECT_EQ(results[i].edep, 0.) << "case " << i << ": killed tracks must not deposit energy";
  }

  // LowEnergy > 0: in front of the z cut, e+- below LowEnergy are killed, gammas are not.
  ATLASSteppingActionParams lowEnergyParams;
  lowEnergyParams.deadMaterialShowerLowEnergy = 10. * MeV;
  const std::array<KillCase, 4> lowEnergyCases{{
      {e, 9.9 * MeV, 0., Region::DeadMaterialShower, false},
      {e, 10. * MeV, 0., Region::DeadMaterialShower, true},
      {g, 1. * MeV, 0., Region::DeadMaterialShower, true},
      {g, 1. * MeV, 5698. * mm, Region::DeadMaterialShower, false},
  }};
  std::copy(lowEnergyCases.begin(), lowEnergyCases.end(), deviceCases);
  ApplyFastSimulationKills<<<1, 32>>>(deviceCases, results, lowEnergyCases.size(), lowEnergyParams);
  ASSERT_EQ(ADEPT_DEVICE_API_SYMBOL(DeviceSynchronize)(), ADEPT_DEVICE_API_SYMBOL(Success));
  for (std::size_t i = 0; i < lowEnergyCases.size(); ++i) {
    EXPECT_EQ(results[i].alive, lowEnergyCases[i].expectedAlive) << "LowEnergy case " << i;
  }

  EXPECT_EQ(ADEPT_DEVICE_API_SYMBOL(Free)(results), ADEPT_DEVICE_API_SYMBOL(Success));
  EXPECT_EQ(ADEPT_DEVICE_API_SYMBOL(Free)(deviceCases), ADEPT_DEVICE_API_SYMBOL(Success));
}
