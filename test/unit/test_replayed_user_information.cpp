// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

// Regression test: user information that a sensitive detector attaches to a replayed track without HostTrackData (as
// Gaussino's GaussinoTrackInformation::Get does) is deleted after the replayed step. The user information of a track
// with HostTrackData is not touched.

#include <AdePT/g4integration/geometry/AdePTGeometryBridge.hh>
#include <AdePT/g4integration/returned_steps/AdePTGeant4Integration.hh>
#include <AdePT/g4integration/returned_steps/HostTrackDataMapper.hh>
#include <AdePT/g4integration/tracking_managers/G4HepEmTrackingManagerSpecialized.hh>
#include <AdePT/transport/steps/GPUStep.hh>

#include <VecGeom/management/GeoManager.h>

#include <G4Box.hh>
#include <G4Electron.hh>
#include <G4Gamma.hh>
#include <G4GeometryManager.hh>
#include <G4LogicalVolume.hh>
#include <G4NistManager.hh>
#include <G4PVPlacement.hh>
#include <G4Positron.hh>
#include <G4Step.hh>
#include <G4SystemOfUnits.hh>
#include <G4Track.hh>
#include <G4TransportationManager.hh>
#include <G4VSensitiveDetector.hh>
#include <G4VUserTrackInformation.hh>

#include <span>

#include <gtest/gtest.h>

namespace {

struct UserInformationGeometryCleanup {
  G4LogicalVolume *logical = nullptr;

  ~UserInformationGeometryCleanup()
  {
    if (logical != nullptr) logical->SetSensitiveDetector(nullptr);
    G4GeometryManager::GetInstance()->OpenGeometry();
    vecgeom::GeoManager::Instance().Clear();
  }
};

/// User information that counts its live instances
class CountedInformation : public G4VUserTrackInformation {
public:
  static inline int live = 0;
  CountedInformation() { ++live; }
  ~CountedInformation() override { --live; }
};

/// As Gaussino's GaussinoTrackInformation::Get: attaches user information to every track that has none
class AttachingSensitiveDetector : public G4VSensitiveDetector {
public:
  AttachingSensitiveDetector() : G4VSensitiveDetector("replayed_user_information_sd") {}

  int attached = 0;

protected:
  G4bool ProcessHits(G4Step *step, G4TouchableHistory *) override
  {
    G4Track *track = step->GetTrack();
    if (track->GetUserInformation() == nullptr) {
      track->SetUserInformation(new CountedInformation);
      ++attached;
    }
    return true;
  }
};

GPUStep MakeStep(uint64_t trackID, bool hasHostData, unsigned short stepCounter, bool lastStep,
                 vecgeom::NavigationState const &navigation)
{
  GPUStep step;
  step.fTrackID                         = trackID;
  step.fParentID                        = 1;
  step.fParticleType                    = ParticleType::Electron;
  step.fStepLimProcessId                = kAdePTTransportationProcess;
  step.fStepCounter                     = stepCounter;
  step.fLastStepOfTrack                 = lastStep;
  step.fHasHostData                     = hasHostData;
  step.fStepLength                      = 1.0 * mm;
  step.fTotalEnergyDeposit              = 0.1 * MeV;
  step.fPreStepPoint.fNavigationState   = navigation;
  step.fPreStepPoint.fPosition          = {0.0, 0.0, 0.0};
  step.fPreStepPoint.fMomentumDirection = {0.0, 0.0, 1.0};
  step.fPreStepPoint.fEKin              = 10.0 * MeV;
  step.fPostStepPoint                   = step.fPreStepPoint;
  step.fPostStepPoint.fPosition         = {0.0, 0.0, 1.0 * mm};
  step.fPostStepPoint.fEKin             = 9.9 * MeV;
  return step;
}

} // namespace

TEST(AdePTGeant4Integration, UserInformationAttachedDuringReplayIsDeleted)
{
  UserInformationGeometryCleanup cleanup;
  G4GeometryManager::GetInstance()->OpenGeometry();
  vecgeom::GeoManager::Instance().Clear();
  G4Electron::Definition();
  G4Positron::Definition();
  G4Gamma::Definition();

  auto *material = G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR");
  ASSERT_NE(material, nullptr);
  auto *solid     = new G4Box("user_information_world_solid", 10.0 * mm, 10.0 * mm, 10.0 * mm);
  auto *logical   = new G4LogicalVolume(solid, material, "user_information_world_lv");
  auto *world     = new G4PVPlacement(nullptr, G4ThreeVector(), logical, "user_information_world", nullptr, false, 0);
  cleanup.logical = logical;
  AttachingSensitiveDetector detector;
  logical->SetSensitiveDetector(&detector);

  G4TransportationManager::GetTransportationManager()->SetWorldForTracking(world);
  G4GeometryManager::GetInstance()->CloseGeometry(true);
  AdePTGeometryBridge::CreateVecGeomWorld(world);
  auto const *vgWorld = vecgeom::GeoManager::Instance().GetWorld();
  ASSERT_NE(vgWorld, nullptr);
  vecgeom::NavigationState navigation;
  navigation.Push(vgWorld);
  navigation.SetBoundaryState(false);

  G4HepEmTrackingManagerSpecialized hepEm;
  AdePTGeant4Integration integration;
  integration.SetHepEmTrackingManager(&hepEm);
  auto &mapper = integration.GetHostTrackDataMapper();
  mapper.beginEvent(0);

  auto replay = [&](GPUStep const &step) {
    integration.ProcessGPUStep(std::span<const GPUStep>(&step, 1), false, false, step.fHasHostData);
  };

  {
    SCOPED_TRACE("without HostTrackData: deleted after each replayed step");
    detector.attached          = 0;
    constexpr uint64_t trackID = 5;
    replay(MakeStep(trackID, false, 1, false, navigation));
    EXPECT_EQ(CountedInformation::live, 0);
    replay(MakeStep(trackID, false, 2, true, navigation));
    EXPECT_EQ(CountedInformation::live, 0);
    EXPECT_EQ(detector.attached, 2);
  }

  {
    SCOPED_TRACE("HostTrackData with user information: kept for the next step, deleted when the track ends");
    detector.attached                    = 0;
    constexpr uint64_t trackID           = 6;
    auto *information                    = new CountedInformation;
    mapper.create(trackID).userTrackInfo = information;
    replay(MakeStep(trackID, true, 1, false, navigation));
    EXPECT_EQ(detector.attached, 0);
    ASSERT_TRUE(mapper.contains(trackID));
    EXPECT_EQ(mapper.get(trackID).userTrackInfo, information);
    EXPECT_EQ(CountedInformation::live, 1);
    replay(MakeStep(trackID, true, 2, true, navigation));
    EXPECT_EQ(CountedInformation::live, 0);
  }
}
