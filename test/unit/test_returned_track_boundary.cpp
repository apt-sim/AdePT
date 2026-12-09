// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

#include <AdePT/g4integration/AdePTTrackingManager.hh>
#include <AdePT/g4integration/geometry/AdePTGeometryBridge.hh>
#include <AdePT/g4integration/returned_steps/AdePTGeant4Integration.hh>
#include <AdePT/g4integration/tracking_managers/G4HepEmTrackingManagerSpecialized.hh>
#include <AdePT/transport/steps/GPUStep.hh>

#include <VecGeom/management/GeoManager.h>

#include <G4Box.hh>
#include <G4DynamicParticle.hh>
#include <G4Electron.hh>
#include <G4EventManager.hh>
#include <G4Gamma.hh>
#include <G4GeometryTolerance.hh>
#include <G4LogicalVolume.hh>
#include <G4NavigationHistory.hh>
#include <G4NistManager.hh>
#include <G4PVPlacement.hh>
#include <G4Positron.hh>
#include <G4ProductionCutsTable.hh>
#include <G4Region.hh>
#include <G4RunManager.hh>
#include <G4StackManager.hh>
#include <G4Step.hh>
#include <G4SystemOfUnits.hh>
#include <G4TouchableHistory.hh>
#include <G4Track.hh>
#include <G4TrackingManager.hh>
#include <G4UserSteppingAction.hh>
#include <G4UserTrackingAction.hh>
#include <G4VSensitiveDetector.hh>
#include <G4VUserDetectorConstruction.hh>
#include <G4VUserPhysicsList.hh>

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace {

class HandoverDetector : public G4VUserDetectorConstruction {
public:
  G4VPhysicalVolume *Construct() override
  {
    auto *vacuum = G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic");
    auto *worldLogical =
        new G4LogicalVolume(new G4Box("handover_world", 10 * mm, 10 * mm, 10 * mm), vacuum, "handover_world");
    world            = new G4PVPlacement(nullptr, {}, worldLogical, "handover_world", nullptr, false, 0);
    auto *cpuLogical = new G4LogicalVolume(new G4Box("handover_cpu", 1 * mm, 1 * mm, 1 * mm), vacuum, "handover_cpu");
    cpu              = new G4PVPlacement(nullptr, {}, cpuLogical, "handover_cpu", worldLogical, false, 0);
    auto *cpuRegion  = new G4Region("handover_cpu_region");
    cpuRegion->AddRootLogicalVolume(cpuLogical);
    return world;
  }

  G4VPhysicalVolume *world = nullptr;
  G4VPhysicalVolume *cpu   = nullptr;
};

class HandoverPhysics : public G4VUserPhysicsList {
public:
  void ConstructParticle() override
  {
    G4Electron::Definition();
    G4Positron::Definition();
    G4Gamma::Definition();
  }

  void ConstructProcess() override { AddTransportation(); }

  void SetCuts() override
  {
    SetCutValue(1 * mm, "gamma");
    SetCutValue(1 * mm, "e-");
    SetCutValue(1 * mm, "e+");
  }
};

class HandoverSteppingAction : public G4UserSteppingAction {
public:
  void UserSteppingAction(G4Step const *) override { ++steps; }

  int steps = 0;
};

class TrajectoryRequestingTrackingAction : public G4UserTrackingAction {
public:
  void PreUserTrackingAction(G4Track const *) override { fpTrackingManager->SetStoreTrajectory(1); }
};

/// Records the track and parent ID of every replayed step.
class IdRecordingDetector : public G4VSensitiveDetector {
public:
  IdRecordingDetector() : G4VSensitiveDetector("replay_id_sd") {}

  std::vector<std::pair<int, int>> ids; // (track ID, parent ID) per step

protected:
  G4bool ProcessHits(G4Step *step, G4TouchableHistory *) override
  {
    ids.emplace_back(step->GetTrack()->GetTrackID(), step->GetTrack()->GetParentID());
    return true;
  }
};

/// Removes a test sensitive detector from the shared geometry, also when an assertion fails.
struct SensitiveDetectorGuard {
  G4LogicalVolume *volume;
  ~SensitiveDetectorGuard() { volume->SetSensitiveDetector(nullptr); }
};

// GPU-born track IDs are random 64-bit numbers; IDs at or below INT_MAX are Geant4 IDs of tracks from the CPU.
constexpr uint64_t kGPUBorn = UINT64_C(0xc000000000000001);

struct ReturnPath {
  ParticleType particle;
  bool direct;
};

constexpr ReturnPath returnPaths[] = {{ParticleType::Electron, false},
                                      {ParticleType::Positron, false},
                                      {ParticleType::Gamma, false},
                                      {ParticleType::Gamma, true}};

class ReturnedTrackBoundary : public testing::Test {
protected:
  static void SetUpTestSuite()
  {
    // HepEm's master data is shared: initialize one manager for all test cases.
    runManager = std::make_unique<G4RunManager>();
    runManager->SetVerboseLevel(0);
    detector = new HandoverDetector;
    runManager->SetUserInitialization(detector);
    runManager->SetUserInitialization(new HandoverPhysics);
    steppingAction = new HandoverSteppingAction;
    runManager->SetUserAction(steppingAction);
    runManager->Initialize();
    G4ProductionCutsTable::GetProductionCutsTable()->UpdateCoupleTable(detector->world);
    AdePTGeometryBridge::CreateVecGeomWorld(detector->world);

    hepEm = std::make_unique<G4HepEmTrackingManagerSpecialized>();
    hepEm->SetVerbose(0);
    hepEm->ResetFinishEventOnCPUSize(1);
    hepEm->SetGPURegions({detector->world->GetLogicalVolume()->GetRegion()});
    for (auto *particle : std::initializer_list<G4ParticleDefinition *>{
             G4Electron::Definition(), G4Positron::Definition(), G4Gamma::Definition()}) {
      hepEm->PreparePhysicsTable(*particle);
      hepEm->BuildPhysicsTable(*particle);
    }
  }

  static void TearDownTestSuite()
  {
    hepEm.reset();
    vecgeom::GeoManager::Instance().Clear();
    runManager.reset();
    detector       = nullptr;
    steppingAction = nullptr;
  }

  void SetUp() override
  {
    hepEm->SetFinishEventOnCPU(0, -1);
    steppingAction->steps = 0;
    integration.SetHepEmTrackingManager(hepEm.get());
    integration.GetHostTrackDataMapper().beginEvent(0);
  }

  std::unique_ptr<G4Track> ReturnFromGPU(ReturnPath path, bool boundary, G4ThreeVector const &position,
                                         bool useHostData = true, short process = kAdePTOutOfGPURegionProcess,
                                         uint64_t trackID = 0, uint64_t parentID = 0)
  {
    auto const *world = vecgeom::GeoManager::Instance().GetWorld();
    vecgeom::NavigationState before;
    before.Push(world);
    before.SetBoundaryState(false);
    auto after = before;
    after.Push(world->GetLogicalVolume()->GetDaughters()[0]);
    after.SetBoundaryState(boundary);

    GPUStep step;
    step.fTrackID                         = trackID != 0 ? trackID : nextTrackID++;
    step.fParentID                        = parentID;
    step.fParticleType                    = path.particle;
    step.fStepLimProcessId                = process;
    step.fStepCounter                     = 7;
    step.fHasHostData                     = useHostData;
    step.fStepLength                      = 1 * mm;
    step.fPreStepPoint.fNavigationState   = before;
    step.fPreStepPoint.fPosition          = {2 * mm, 0., 0.};
    step.fPreStepPoint.fMomentumDirection = {1., 0., 0.};
    step.fPreStepPoint.fEKin              = 10 * MeV;
    step.fPostStepPoint                   = step.fPreStepPoint;
    step.fPostStepPoint.fNavigationState  = after;
    step.fPostStepPoint.fPosition         = {position.x(), position.y(), position.z()};
    if (process == kAdePTFinishOnCPUProcess) {
      step.fStepLength    = 0.;
      step.fPostStepPoint = step.fPreStepPoint;
    }
    if (useHostData) integration.GetHostTrackDataMapper().create(step.fTrackID);

    // Exercise both production GPU-return paths and Geant4's real stack. The
    // returned track must obtain its state from this record, not test metadata.
    if (path.direct) {
      integration.ReturnDeferredTrack(std::span<const GPUStep>(&step, 1), useHostData);
    } else {
      integration.ProcessGPUStep(std::span<const GPUStep>(&step, 1), false, false, useHostData);
    }
    G4VTrajectory *trajectory = nullptr;
    std::unique_ptr<G4Track> track(G4EventManager::GetEventManager()->GetStackManager()->PopNextTrack(&trajectory));
    EXPECT_EQ(trajectory, nullptr);
    return track;
  }

  static std::unique_ptr<G4Track> MakeInitialTrack(G4ParticleDefinition *particle)
  {
    auto *dynamic = new G4DynamicParticle(particle, G4ThreeVector(1, 0, 0), 10 * MeV);
    auto track    = std::make_unique<G4Track>(dynamic, 0., G4ThreeVector(2 * mm, 0., 0.));
    track->SetTrackID(1);
    G4NavigationHistory history;
    history.SetFirstEntry(detector->world);
    G4TouchableHandle touchable(new G4TouchableHistory(history));
    track->SetTouchableHandle(touchable);
    track->SetNextTouchableHandle(touchable);
    return track;
  }

  AdePTGeant4Integration integration;
  uint64_t nextTrackID = 1;
  inline static std::unique_ptr<G4RunManager> runManager;
  inline static std::unique_ptr<G4HepEmTrackingManagerSpecialized> hepEm;
  inline static HandoverDetector *detector             = nullptr;
  inline static HandoverSteppingAction *steppingAction = nullptr;
};

TEST_F(ReturnedTrackBoundary, ReturnedTrackMakesCPUProgressBeforeReoffload)
{
  const auto tolerance = G4GeometryTolerance::GetInstance()->GetSurfaceTolerance();
  // The GPU supplied a CPU destination touchable, but Geant4 locates this
  // coordinate back in GPU world. Returning immediately repeats the handover
  // forever. The CPU must complete a real step before allowing another offload.
  const G4ThreeVector position(1 * mm + 100 * tolerance, 0, 0);
  for (auto path : returnPaths) {
    for (bool boundary : {false, true}) {
      for (bool useHostData : {false, true}) {
        SCOPED_TRACE(testing::Message() << "particle=" << static_cast<int>(path.particle) << " direct=" << path.direct
                                        << " boundary=" << boundary << " hostData=" << useHostData);
        steppingAction->steps = 0;
        auto track            = ReturnFromGPU(path, boundary, position, useHostData);
        ASSERT_NE(track, nullptr);
        ASSERT_EQ(track->GetStep(), nullptr);
        ASSERT_EQ(track->GetNextVolume(), detector->cpu);
        const auto initialStep = track->GetCurrentStepNumber();

        hepEm->HandOverOneTrack(track.get());

        EXPECT_GT(track->GetCurrentStepNumber(), initialStep);
        EXPECT_GT(steppingAction->steps, 0);
        // There are no further GPU/CPU surfaces in the outgoing direction, so
        // the real CPU step exits the vacuum world rather than reoffloading.
        EXPECT_EQ(track->GetTrackStatus(), fStopAndKill);
        ASSERT_NE(track->GetStep(), nullptr);
        EXPECT_EQ(track->GetStep()->GetPostStepPoint()->GetStepStatus(), fWorldBoundary);
      }
    }
  }
}

TEST_F(ReturnedTrackBoundary, InitialGPUOffloadKeepsInteriorNonboundary)
{
  for (auto *particle : std::initializer_list<G4ParticleDefinition *>{
           G4Electron::Definition(), G4Positron::Definition(), G4Gamma::Definition()}) {
    SCOPED_TRACE(particle->GetParticleName());
    auto track = MakeInitialTrack(particle);
    EXPECT_EQ(track->GetCurrentStepNumber(), 0);

    hepEm->HandOverOneTrack(track.get());

    EXPECT_EQ(track->GetTrackStatus(), fAlive);
    EXPECT_EQ(track->GetCurrentStepNumber(), 0);
    ASSERT_NE(track->GetStep(), nullptr);
    EXPECT_EQ(track->GetStep()->GetPostStepPoint()->GetStepStatus(), fUndefined);
  }
}

TEST_F(ReturnedTrackBoundary, CPUStepSuppliesTheNewBoundaryStatus)
{
  auto track = ReturnFromGPU({ParticleType::Gamma, false}, false, {});
  ASSERT_NE(track, nullptr);
  const auto initialStep = track->GetCurrentStepNumber();

  hepEm->HandOverOneTrack(track.get());

  EXPECT_EQ(track->GetTrackStatus(), fAlive);
  EXPECT_GT(track->GetCurrentStepNumber(), initialStep);
  EXPECT_EQ(track->GetNextVolume(), detector->world);
  ASSERT_GT(steppingAction->steps, 0);
  ASSERT_NE(track->GetStep(), nullptr);
  EXPECT_EQ(track->GetStep()->GetPostStepPoint()->GetStepStatus(), fGeomBoundary);
}

TEST_F(ReturnedTrackBoundary, InteriorFinishOnCPUCompletesNormally)
{
  for (auto path : returnPaths) {
    path.direct = true;
    SCOPED_TRACE(testing::Message() << "particle=" << static_cast<int>(path.particle) << " direct=" << path.direct);
    auto track = ReturnFromGPU(path, false, {}, true, kAdePTFinishOnCPUProcess);
    ASSERT_NE(track, nullptr);
    EXPECT_EQ(track->GetTrackStatus(), fStopButAlive);
    ASSERT_EQ(track->GetStep(), nullptr);
    const auto initialStep = track->GetCurrentStepNumber();

    // AdePTTrackingManager::ProcessTrack resets this handover sentinel before
    // asking HepEm to complete an event on the CPU.
    track->SetTrackStatus(fAlive);
    hepEm->SetFinishEventOnCPU(0, 0);
    hepEm->HandOverOneTrack(track.get());

    EXPECT_EQ(track->GetTrackStatus(), fStopAndKill);
    EXPECT_GT(track->GetCurrentStepNumber(), initialStep);
    ASSERT_NE(track->GetStep(), nullptr);
    EXPECT_EQ(track->GetStep()->GetPostStepPoint()->GetStepStatus(), fWorldBoundary);
  }
}

TEST_F(ReturnedTrackBoundary, TrajectoryStorageAbortsTheAdePTHandover)
{
  // Trajectory storage is not supported with AdePT. The death-test statement runs in a forked child, so the flag it
  // sets does not leak into the other tests.
  auto track = MakeInitialTrack(G4Electron::Definition());
  EXPECT_DEATH(
      {
        G4EventManager::GetEventManager()->GetTrackingManager()->SetStoreTrajectory(1);
        AdePTTrackingManager trackingManager(nullptr);
        trackingManager.HandOverOneTrack(track.release());
      },
      "TrajectoryStorageNotSupported.*AdePTTrackingManager::HandOverOneTrack");
}

TEST_F(ReturnedTrackBoundary, TrajectoryStorageAbortsTheGPUSecondaryTracking)
{
#ifdef NDEBUG
  GTEST_SKIP() << "The trajectory check for GPU-born secondaries runs only in debug builds.";
#endif
  // The PreUserTrackingAction of a GPU-born secondary must not enable trajectory storage either.
  GPUStep parent;
  parent.fTrackID          = nextTrackID++;
  parent.fParticleType     = ParticleType::Electron;
  parent.fStepLimProcessId = 1; // bremsstrahlung
  parent.fStepCounter      = 1;
  parent.fHasHostData      = true;
  parent.fNumSecondaries   = 1;
  parent.fStepLength       = 1 * mm;
  parent.fPreStepPoint.fNavigationState.Push(vecgeom::GeoManager::Instance().GetWorld());
  parent.fPreStepPoint.fPosition          = {2 * mm, 0., 0.};
  parent.fPreStepPoint.fMomentumDirection = {1., 0., 0.};
  parent.fPreStepPoint.fEKin              = 10 * MeV;
  parent.fPostStepPoint                   = parent.fPreStepPoint;
  GPUStep secondary                       = parent;
  secondary.fTrackID                      = nextTrackID++;
  secondary.fParentID                     = parent.fTrackID;
  secondary.fParticleType                 = ParticleType::Gamma;
  secondary.fNumSecondaries               = 0;
  const std::vector<GPUStep> steps{parent, secondary};
  integration.GetHostTrackDataMapper().create(parent.fTrackID);

  EXPECT_DEATH(
      {
        G4EventManager::GetEventManager()->SetUserAction(new TrajectoryRequestingTrackingAction);
        integration.ProcessGPUStep(std::span<const GPUStep>(steps), false, true, true);
      },
      "TrajectoryStorageNotSupported.*AdePTGeant4Integration::ProcessGPUStep");
}

TEST_F(ReturnedTrackBoundary, ReplaysWithoutHostDataKeepTracksApart)
{
  // Sensitive detectors that merge steps by track ID (tracker and muon detectors) must see different IDs for different
  // GPU tracks without HostTrackData, and the same IDs for all steps of one track, also when their steps interleave.
  IdRecordingDetector sd;
  auto *worldLogical = detector->world->GetLogicalVolume();
  worldLogical->SetSensitiveDetector(&sd);
  SensitiveDetectorGuard guard{worldLogical};

  vecgeom::NavigationState world;
  world.Push(vecgeom::GeoManager::Instance().GetWorld());
  world.SetBoundaryState(false);
  constexpr uint64_t fromCPU = 5; // a track from the CPU: its GPU ID is its Geant4 ID

  const std::pair<uint64_t, uint64_t> trackAndParent[] = {
      {kGPUBorn, fromCPU}, {kGPUBorn + 1, kGPUBorn}, {kGPUBorn, fromCPU}, {kGPUBorn + 1, kGPUBorn}};
  unsigned short stepCounter = 1;
  for (auto [trackID, parentID] : trackAndParent) {
    GPUStep step;
    step.fTrackID                         = trackID;
    step.fParentID                        = parentID;
    step.fParticleType                    = ParticleType::Electron;
    step.fStepLimProcessId                = kAdePTTransportationProcess;
    step.fStepCounter                     = stepCounter++;
    step.fStepLength                      = 1 * mm;
    step.fPreStepPoint.fNavigationState   = world;
    step.fPreStepPoint.fPosition          = {2 * mm, 0., 0.};
    step.fPreStepPoint.fMomentumDirection = {1., 0., 0.};
    step.fPreStepPoint.fEKin              = 10 * MeV;
    step.fPostStepPoint                   = step.fPreStepPoint;
    step.fPostStepPoint.fPosition         = {3 * mm, 0., 0.};
    integration.ProcessGPUStep(std::span<const GPUStep>(&step, 1), false, false, /*useHostData=*/false);
  }

  ASSERT_EQ(sd.ids.size(), 4u);
  const int first  = sd.ids[0].first;
  const int second = sd.ids[1].first;
  EXPECT_GT(first, 0);
  EXPECT_GT(second, 0);
  EXPECT_NE(first, second);
  EXPECT_NE(first, static_cast<int>(fromCPU));
  EXPECT_EQ(sd.ids[2].first, first);
  EXPECT_EQ(sd.ids[3].first, second);
  // Parent IDs: the Geant4 ID of the track from the CPU, and the ID that the GPU-born parent has in its own steps
  EXPECT_EQ(sd.ids[0].second, static_cast<int>(fromCPU));
  EXPECT_EQ(sd.ids[1].second, first);
  EXPECT_EQ(sd.ids[2].second, static_cast<int>(fromCPU));
  EXPECT_EQ(sd.ids[3].second, first);
}

TEST_F(ReturnedTrackBoundary, TrackWithoutHostDataReturnsWithItsIds)
{
  // A GPU track without HostTrackData continues on the CPU with its own ID and its parent's, and gets its GPU ID back
  // when it is offloaded again: the GPU ID seeds its random numbers.
  auto &mapper     = integration.GetHostTrackDataMapper();
  uint64_t trackID = kGPUBorn;
  for (auto path : returnPaths) {
    SCOPED_TRACE(testing::Message() << "particle=" << static_cast<int>(path.particle) << " direct=" << path.direct);
    const uint64_t parentID = trackID + 1;
    auto track = ReturnFromGPU(path, false, {}, /*useHostData=*/false, kAdePTOutOfGPURegionProcess, trackID, parentID);
    ASSERT_NE(track, nullptr);
    EXPECT_GT(track->GetTrackID(), 0);
    EXPECT_GT(track->GetParentID(), 0);
    EXPECT_NE(track->GetTrackID(), track->GetParentID());
    // The same IDs as the mapper gives the track, and its parent if it is seen later
    EXPECT_EQ(track->GetTrackID(), mapper.getG4Ids(trackID, parentID).g4id);
    EXPECT_EQ(track->GetParentID(), mapper.getG4Ids(parentID, 0u).g4id);
    uint64_t gpuID{};
    EXPECT_TRUE(mapper.getGPUId(track->GetTrackID(), gpuID));
    EXPECT_EQ(gpuID, trackID);
    trackID += 2;
  }
}

/// User information made by the factory below, counting its live instances
class FactoryInformation : public G4VUserTrackInformation {
public:
  static inline int live = 0;
  explicit FactoryInformation(int trackID) : trackID{trackID} { ++live; }
  ~FactoryInformation() override { --live; }
  const int trackID; ///< Geant4 ID of the track when the factory was called
};

G4VUserTrackInformation *MakeFactoryInformation(G4Track const &track)
{
  return new FactoryInformation(track.GetTrackID());
}

TEST_F(ReturnedTrackBoundary, TrackWithoutHostDataGetsTheFactoryInformation)
{
  // A track handed to Geant4 without HostTrackData gets the user information of the experiment's factory, and owns it.
  // A track with HostTrackData keeps its own (none here), and without a factory a track has none.
  integration.SetUserTrackInformationFactory(&MakeFactoryInformation);
  uint64_t trackID = kGPUBorn;
  for (auto path : returnPaths) {
    SCOPED_TRACE(testing::Message() << "particle=" << static_cast<int>(path.particle) << " direct=" << path.direct);
    auto track =
        ReturnFromGPU(path, false, {}, /*useHostData=*/false, kAdePTOutOfGPURegionProcess, trackID, trackID + 1);
    ASSERT_NE(track, nullptr);
    auto const *information = dynamic_cast<FactoryInformation const *>(track->GetUserInformation());
    ASSERT_NE(information, nullptr);
    EXPECT_EQ(information->trackID, track->GetTrackID()); // the factory sees the track with its Geant4 ID
    EXPECT_EQ(FactoryInformation::live, 1);
    track.reset(); // Geant4 deletes the user information with the track
    EXPECT_EQ(FactoryInformation::live, 0);

    SCOPED_TRACE("with HostTrackData");
    track = ReturnFromGPU(path, false, {}, /*useHostData=*/true);
    ASSERT_NE(track, nullptr);
    EXPECT_EQ(track->GetUserInformation(), nullptr);
    EXPECT_EQ(FactoryInformation::live, 0);
    trackID += 2;
  }

  SCOPED_TRACE("without a factory");
  integration.SetUserTrackInformationFactory(nullptr);
  auto track = ReturnFromGPU(returnPaths[0], false, {}, /*useHostData=*/false, kAdePTOutOfGPURegionProcess, trackID,
                             trackID + 1);
  ASSERT_NE(track, nullptr);
  EXPECT_EQ(track->GetUserInformation(), nullptr);
  EXPECT_EQ(FactoryInformation::live, 0);
}

} // namespace
