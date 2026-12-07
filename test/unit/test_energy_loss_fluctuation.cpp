// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

// Without /adept/SetEnergyLossFluctuation, the AdePT physics must keep the Geant4 energy loss fluctuation setting.

#include <AdePT/g4integration/AdePTTrackingManager.hh>
#include <AdePT/g4integration/G4EmStandardPhysics_AdePT.hh>

#include <G4HepEmConfig.hh>

#include <G4Box.hh>
#include <G4Electron.hh>
#include <G4EmParameters.hh>
#include <G4LogicalVolume.hh>
#include <G4NistManager.hh>
#include <G4PVPlacement.hh>
#include <G4RegionStore.hh>
#include <G4RunManager.hh>
#include <G4SystemOfUnits.hh>
#include <G4VModularPhysicsList.hh>
#include <G4VUserDetectorConstruction.hh>
#include <gtest/gtest.h>

namespace {

class WorldOnlyDetector : public G4VUserDetectorConstruction {
public:
  G4VPhysicalVolume *Construct() override
  {
    auto *vacuum       = G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic");
    auto *worldLogical = new G4LogicalVolume(new G4Box("world", 1 * m, 1 * m, 1 * m), vacuum, "world");
    return new G4PVPlacement(nullptr, {}, worldLogical, "world", nullptr, false, 0);
  }
};

class AdePTEmPhysicsList : public G4VModularPhysicsList {
public:
  AdePTEmPhysicsList() { RegisterPhysics(new G4EmStandardPhysics_AdePT()); }
};

} // namespace

TEST(G4EmStandardPhysicsAdePT, KeepsGeant4EnergyLossFluctuation)
{
  G4RunManager runManager;
  runManager.SetVerboseLevel(0);
  runManager.SetUserInitialization(new WorldOnlyDetector);
  runManager.SetUserInitialization(new AdePTEmPhysicsList);
  ASSERT_TRUE(G4EmParameters::Instance()->LossFluctuation()); // Geant4 default
  runManager.Initialize();

  auto *trackingManager = dynamic_cast<AdePTTrackingManager *>(G4Electron::Definition()->GetTrackingManager());
  ASSERT_NE(trackingManager, nullptr);
  auto *hepEmConfig = trackingManager->GetG4HepEmConfig();
  for (std::size_t region = 0; region < G4RegionStore::GetInstance()->size(); ++region) {
    EXPECT_TRUE(hepEmConfig->GetEnergyLossFluctuation(static_cast<int>(region)));
  }
}
