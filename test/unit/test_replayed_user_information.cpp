// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

// Regression test: user information that a sensitive detector attaches to a replayed track (as Gaussino's
// GaussinoTrackInformation::Get does) gets the owner it has in Geant4. Without HostTrackData, it is deleted after the
// replayed step. With HostTrackData, it is kept for the track's next steps and deleted when the track ends, or it goes
// with the track when the track is handed back to Geant4. User information the HostTrackData already has is kept.

#include <AdePT/g4integration/geometry/AdePTGeometryBridge.hh>
#include <AdePT/g4integration/returned_steps/AdePTGeant4Integration.hh>
#include <AdePT/g4integration/returned_steps/HostTrackDataMapper.hh>
#include <AdePT/g4integration/tracking_managers/G4HepEmTrackingManagerSpecialized.hh>
#include <AdePT/transport/steps/GPUStep.hh>

#include <VecGeom/management/GeoManager.h>

#include <G4Box.hh>
#include <G4Electron.hh>
#include <G4EventManager.hh>
#include <G4Gamma.hh>
#include <G4GeometryManager.hh>
#include <G4LogicalVolume.hh>
#include <G4NistManager.hh>
#include <G4PVPlacement.hh>
#include <G4Positron.hh>
#include <G4StackManager.hh>
#include <G4Step.hh>
#include <G4SystemOfUnits.hh>
#include <G4Track.hh>
#include <G4TransportationManager.hh>
#include <G4VSensitiveDetector.hh>
#include <G4VUserTrackInformation.hh>

#include <memory>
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

  {
    SCOPED_TRACE("HostTrackData without user information: the attached one is kept for the next steps, deleted when "
                 "the track ends");
    detector.attached          = 0;
    constexpr uint64_t trackID = 7;
    mapper.create(trackID);
    replay(MakeStep(trackID, true, 1, false, navigation));
    ASSERT_TRUE(mapper.contains(trackID));
    auto *const attached = mapper.get(trackID).userTrackInfo;
    EXPECT_NE(attached, nullptr);
    EXPECT_EQ(CountedInformation::live, 1);
    replay(MakeStep(trackID, true, 2, false, navigation));
    EXPECT_EQ(mapper.get(trackID).userTrackInfo, attached);
    replay(MakeStep(trackID, true, 3, true, navigation));
    // The sensitive detector saw the information on the later steps, so it attached only once
    EXPECT_EQ(detector.attached, 1);
    EXPECT_EQ(CountedInformation::live, 0);
  }

  {
    SCOPED_TRACE("HostTrackData without user information, handed back to Geant4: the returned track takes the "
                 "attached one");
    ASSERT_EQ(G4EventManager::GetEventManager(), nullptr);
    G4EventManager eventManager;
    detector.attached          = 0;
    constexpr uint64_t trackID = 8;
    mapper.create(trackID);
    auto step                = MakeStep(trackID, true, 1, false, navigation);
    step.fStepLimProcessId   = kAdePTFinishOnCPUProcess;
    step.fStepLength         = 0.0;
    step.fTotalEnergyDeposit = 0.0;
    step.fPostStepPoint      = step.fPreStepPoint;
    replay(step);
    EXPECT_EQ(detector.attached, 1);
    EXPECT_FALSE(mapper.contains(trackID));

    G4VTrajectory *trajectory = nullptr;
    std::unique_ptr<G4Track> returned(eventManager.GetStackManager()->PopNextTrack(&trajectory));
    ASSERT_NE(returned, nullptr);
    EXPECT_NE(returned->GetUserInformation(), nullptr);
    EXPECT_EQ(CountedInformation::live, 1);
    // As in Geant4, the track deletes its user information
    returned.reset();
    EXPECT_EQ(CountedInformation::live, 0);
  }
}
