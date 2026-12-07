// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

#include <AdePT/g4integration/G4EmStandardPhysics_AdePT.hh>

#include <AdePT/g4integration/AdePTConfiguration.hh>
#include <AdePT/g4integration/AdePTTrackingManager.hh>

#include <G4HepEmConfig.hh>
#include "G4Electron.hh"
#include "G4Gamma.hh"
#include "G4Positron.hh"

G4EmStandardPhysics_AdePT::G4EmStandardPhysics_AdePT(G4int ver, const G4String &name)
    : G4EmStandardPhysics(ver, name), fAdePTConfiguration(new AdePTConfiguration())
{
}

G4EmStandardPhysics_AdePT::~G4EmStandardPhysics_AdePT()
{
  delete fAdePTConfiguration;
  // Keep Geant4-owned cleanup behavior for tracking manager deletion.
}

void G4EmStandardPhysics_AdePT::ConstructProcess()
{
  // First register the standard Geant4 EM processes for this constructor.
  G4EmStandardPhysics::ConstructProcess();

  // Register custom tracking manager for e-/e+ and gammas.
  fTrackingManager = new AdePTTrackingManager(fAdePTConfiguration, /*verbosity=*/0);

  auto g4hepemconfig = fTrackingManager->GetG4HepEmConfig();
  g4hepemconfig->SetMultipleStepsInMSCWithTransportation(
      fAdePTConfiguration->GetMultipleStepsInMSCWithTransportation());
  // If not set, keep the Geant4 setting
  if (const auto eLossFluct = fAdePTConfiguration->GetEnergyLossFluctuation()) {
    g4hepemconfig->SetEnergyLossFluctuation(*eLossFluct);
  }

  // Loop over all configured Woodcock regions and register them
  for (const auto &regionName : fAdePTConfiguration->GetWDTRegionNames()) {
    g4hepemconfig->SetWoodcockTrackingRegion(regionName);
  }
  // set Woodcock tracking energy limit
  g4hepemconfig->SetWDTEnergyLimit(fAdePTConfiguration->GetWDTKineticEnergyLimit());

  G4Electron::Definition()->SetTrackingManager(fTrackingManager);
  G4Positron::Definition()->SetTrackingManager(fTrackingManager);
  G4Gamma::Definition()->SetTrackingManager(fTrackingManager);
}
