// SPDX-FileCopyrightText: 2024 CERN
// SPDX-License-Identifier: Apache-2.0

#include <AdePT/g4integration/returned_steps/AdePTGeant4Integration.hh>
#include <AdePT/g4integration/geometry/AdePTGeometryBridge.hh>
#include <AdePT/g4integration/returned_steps/HandoffValidator.hh>

#include <VecGeom/navigation/NavigationState.h>

#include <G4ios.hh>
#include <G4PhysicalConstants.hh>
#include <G4SystemOfUnits.hh>
#include <G4TransportationManager.hh>
#include <G4VSensitiveDetector.hh>
#include <G4UniformMagField.hh>
#include <G4FieldManager.hh>
#include <G4TouchableHandle.hh>
#include <G4TrackingManager.hh>
#include <G4StepStatus.hh>
#include <G4ReplicaNavigation.hh>
#include <G4VPVParameterisation.hh>

#include <G4HepEmNoProcess.hh>
#include <G4HepEmConfig.hh>
#include <G4HepEmParameters.hh>

#include "G4Electron.hh"
#include "G4Positron.hh"
#include "G4Gamma.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cassert>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace AdePTGeant4Integration_detail {
/// This struct holds temporary Geant4 objects needed to replay GPU steps on the host.
/// These are allocated as members or using placement new to go around G4's pool allocators,
/// which cause a destruction order fiasco when the pools are destroyed before the objects,
/// and then the objects' destructors are called.
/// This also keeps all these objects much closer in memory.
struct StepReconstructionObjects {

  static constexpr int kMaxSecElectrons     = 1;
  static constexpr int kMaxSecPositrons     = 1;
  static constexpr int kMaxSecGammas        = 3;
  static constexpr int kMaxTotalSecondaries = kMaxSecElectrons + kMaxSecPositrons + kMaxSecGammas;
  static constexpr int kMaxSecondaries      = 3;

  G4NavigationHistory fPreG4NavigationHistory;
  G4NavigationHistory fPostG4NavigationHistory;

  // Create local storage for placement new of step points:
  std::aligned_storage<sizeof(G4StepPoint), alignof(G4StepPoint)>::type stepPointStorage[2];
  std::aligned_storage<sizeof(G4Step), alignof(G4Step)>::type stepStorage;
  std::aligned_storage<sizeof(G4TouchableHistory), alignof(G4TouchableHistory)>::type toucheableHistoryStorage[2];
  std::aligned_storage<sizeof(G4TouchableHandle), alignof(G4TouchableHandle)>::type toucheableHandleStorage[2];
  // Cannot run G4Step's and TouchableHandle's destructors, since their internal reference-counted handles
  // are in memory pools. Therefore, we construct them as pointer to local memory.
  G4Step *fG4Step = nullptr;

  G4TouchableHandle *fPreG4TouchableHistoryHandle  = nullptr;
  G4TouchableHandle *fPostG4TouchableHistoryHandle = nullptr;

  // We need the dynamic particle associated to the track to have the correct particle definition, however this can
  // only be set at construction time. Similarly, we can only set the dynamic particle for a track when creating it
  // For this reason we create one track per particle type for the parent track and up to kMaxTotalSecondaries tracks
  // for the secondary tracks that could be processed for each parent step, to be reused We set position to nullptr and
  // kinetic energy to 0 for the dynamic particle since they need to be updated per step. The same goes for the G4Track
  // global time and position.
  std::aligned_storage<sizeof(G4DynamicParticle), alignof(G4DynamicParticle)>::type dynParticleStorage[3];
  std::aligned_storage<sizeof(G4DynamicParticle), alignof(G4DynamicParticle)>::type secDynStorage[kMaxTotalSecondaries];
  std::aligned_storage<sizeof(G4Track), alignof(G4Track)>::type trackStorage[3];
  std::aligned_storage<sizeof(G4Track), alignof(G4Track)>::type secTrackStorage[kMaxTotalSecondaries];

  G4Track *fElectronTrack = nullptr;
  G4Track *fPositronTrack = nullptr;
  G4Track *fGammaTrack    = nullptr;

  G4DynamicParticle *secDyn[kMaxTotalSecondaries] = {nullptr};
  G4Track *secTrk[kMaxTotalSecondaries]           = {nullptr};

  std::aligned_storage<sizeof(G4TrackVector), alignof(G4TrackVector)>::type secondaryStorage;
  G4TrackVector *fSecondaryVector = nullptr;

  // Indices for each type inside the flat pool
  int secEBase = 0;            // size 1
  int secPBase = secEBase + 1; // size 1
  int secGBase = secPBase + 1; // size 3

  int secEUsed = 0;
  int secPUsed = 0;
  int secGUsed = 0;

  void ResetSecondaryTracks()
  {
    secEUsed = 0;
    secPUsed = 0;
    secGUsed = 0;
  }

  StepReconstructionObjects()
  {

    // Cache particle definitions once
    auto *particleTable = G4ParticleTable::GetParticleTable();
    auto *electronDef   = particleTable->FindParticle("e-");
    auto *positronDef   = particleTable->FindParticle("e+");
    auto *gammaDef      = particleTable->FindParticle("gamma");

    // Assign step points in local storage and take ownership of the StepPoints
    fG4Step = new (&stepStorage) G4Step;
    fG4Step->SetPreStepPoint(::new (&stepPointStorage[0]) G4StepPoint());
    fG4Step->SetPostStepPoint(::new (&stepPointStorage[1]) G4StepPoint());

    fSecondaryVector = ::new (&secondaryStorage) G4TrackVector;
    fSecondaryVector->reserve(kMaxSecondaries);
    fG4Step->SetSecondary(fSecondaryVector);

    // Touchable handles
    fPreG4TouchableHistoryHandle =
        ::new (&toucheableHandleStorage[0]) G4TouchableHandle{::new (&toucheableHistoryStorage[0]) G4TouchableHistory};
    fPostG4TouchableHistoryHandle =
        ::new (&toucheableHandleStorage[1]) G4TouchableHandle{::new (&toucheableHistoryStorage[1]) G4TouchableHistory};

    // Tracks
    fElectronTrack = ::new (&trackStorage[0])
        G4Track{::new (&dynParticleStorage[0]) G4DynamicParticle{electronDef, G4ThreeVector(0, 0, 0), 0}, 0,
                G4ThreeVector(0, 0, 0)};
    fPositronTrack = ::new (&trackStorage[1])
        G4Track{::new (&dynParticleStorage[1]) G4DynamicParticle{positronDef, G4ThreeVector(0, 0, 0), 0}, 0,
                G4ThreeVector(0, 0, 0)};
    fGammaTrack = ::new (&trackStorage[2])
        G4Track{::new (&dynParticleStorage[2]) G4DynamicParticle{gammaDef, G4ThreeVector(0, 0, 0), 0}, 0,
                G4ThreeVector(0, 0, 0)};

    // Secondary electron track(s)
    for (int i = 0; i < kMaxSecElectrons; ++i) {
      const int slot = secEBase + i;
      secDyn[slot]   = ::new (&secDynStorage[slot]) G4DynamicParticle{electronDef, G4ThreeVector(0, 0, 0), 0.0};
      secTrk[slot]   = ::new (&secTrackStorage[slot]) G4Track{secDyn[slot], 0.0, G4ThreeVector(0, 0, 0)};
    }

    // Secondary positron track(s)
    for (int i = 0; i < kMaxSecPositrons; ++i) {
      const int slot = secPBase + i;
      secDyn[slot]   = ::new (&secDynStorage[slot]) G4DynamicParticle{positronDef, G4ThreeVector(0, 0, 0), 0.0};
      secTrk[slot]   = ::new (&secTrackStorage[slot]) G4Track{secDyn[slot], 0.0, G4ThreeVector(0, 0, 0)};
    }

    // Secondary gamma track(s)
    for (int i = 0; i < kMaxSecGammas; ++i) {
      const int slot = secGBase + i;
      secDyn[slot]   = ::new (&secDynStorage[slot]) G4DynamicParticle{gammaDef, G4ThreeVector(0, 0, 0), 0.0};
      secTrk[slot]   = ::new (&secTrackStorage[slot]) G4Track{secDyn[slot], 0.0, G4ThreeVector(0, 0, 0)};
    }
  }

  // Note: no destructor needed since we're intentionally *not* calling dtors on the placement-new'ed objects
};

void Deleter::operator()(StepReconstructionObjects *ptr)
{
  delete ptr;
}

} // namespace AdePTGeant4Integration_detail

namespace {

constexpr double kG4HandoffPush = 100. * vecgeom::kTolerance;

G4VPhysicalVolume *MutableG4Volume(AdePTGeometryBridge::MappedVolumeInstance const &instance)
{
  return const_cast<G4VPhysicalVolume *>(instance.g4Volume);
}

void StampG4VolumeInstance(AdePTGeometryBridge::MappedVolumeInstance const &instance)
{
  switch (instance.type) {
  case kReplica: {
    G4ReplicaNavigation nav;
    auto *volume = MutableG4Volume(instance);
    nav.ComputeTransformation(instance.copyNo, volume);
    volume->SetCopyNo(instance.copyNo);
    break;
  }
  case kParameterised: {
    auto *volume           = MutableG4Volume(instance);
    auto *parameterisation = volume->GetParameterisation();
    if (parameterisation == nullptr) {
      throw std::runtime_error("Parameterized Geant4 volume has no parameterisation");
    }
    parameterisation->ComputeTransformation(instance.copyNo, volume);
    volume->SetCopyNo(instance.copyNo);
    break;
  }
  default:
    break;
  }
}

bool MatchesHistoryLevel(G4NavigationHistory const &history, G4int level,
                         AdePTGeometryBridge::MappedVolumeInstance const &instance)
{
  if (history.GetVolume(level) != instance.g4Volume) return false;
  if (level == 0) return true;

  return history.GetVolumeType(level) == instance.type && history.GetReplicaNo(level) == instance.copyNo;
}

// VecGeom represents the zero-based navigation level as an unsigned char. With the world at
// level zero, a valid navigation state therefore contains at most 256 path entries.
constexpr std::size_t kMaxPathSize = 256;
using MappedPath                   = std::array<AdePTGeometryBridge::MappedVolumeInstance const *, kMaxPathSize>;

/// @brief Maps the path of a VecGeom navigation state to Geant4 volume instances and returns the path size.
/// @details NavigationState::At(level) walks up from the top level on every call, so filling the path with it
/// costs O(depth^2) navigation-table reads. Walking up once from the top level costs O(depth).
std::size_t FillMappedPath(vecgeom::NavigationState navState, MappedPath &mappedPath)
{
  const auto pathSize = static_cast<std::size_t>(navState.GetLevel()) + 1;
  assert(pathSize <= mappedPath.size());
  for (auto level = pathSize; level-- > 0;) {
    auto const *placedVolume = navState.Top();
    assert(placedVolume != nullptr);
    mappedPath[level] = &AdePTGeometryBridge::LookupMappedVolumeInstance(placedVolume);
    navState.Pop();
  }
  return pathSize;
}

void UpdateG4NavigationHistory(std::span<AdePTGeometryBridge::MappedVolumeInstance const *const> mappedPath,
                               G4NavigationHistory &g4NavigationHistory)
{
  // Get the current depth of the history (corresponding to the previous reconstructed touchable)
  auto g4HistoryDepth = g4NavigationHistory.GetDepth();

  std::size_t level = 0;
  for (; level < mappedPath.size(); ++level) {
    auto const &newInstance = *mappedPath[level];
    assert(newInstance.g4Volume != nullptr);

    // While we are in levels shallower than the history depth, it may be that we already
    // have the correct volume instance in the history. Replica and parameterised placements
    // can share one Geant4 physical-volume pointer, so the volume type and copy number are
    // part of the instance identity.
    if (g4HistoryDepth && level <= g4HistoryDepth) {
      // If they match we do not need to update the history at this level. Still stamp
      // mutable Geant4 replica/parameterised volumes for code that queries the PV directly.
      if (MatchesHistoryLevel(g4NavigationHistory, static_cast<G4int>(level), newInstance)) {
        if (level) StampG4VolumeInstance(newInstance);
        continue;
      }

      // Once we find two non-matching volume instances, update the history from this level on.
      if (level) {
        g4NavigationHistory.BackLevel(static_cast<G4int>(g4HistoryDepth - level + 1));
        StampG4VolumeInstance(newInstance);
        g4NavigationHistory.NewLevel(MutableG4Volume(newInstance), newInstance.type, newInstance.copyNo);
      } else {
        g4NavigationHistory.BackLevel(static_cast<G4int>(g4HistoryDepth));
        g4NavigationHistory.SetFirstEntry(MutableG4Volume(newInstance));
      }
      g4HistoryDepth = level;
    } else {
      // If the navigation state is deeper than the current history, add its new levels.
      if (level) {
        StampG4VolumeInstance(newInstance);
        g4NavigationHistory.NewLevel(MutableG4Volume(newInstance), newInstance.type, newInstance.copyNo);
        ++g4HistoryDepth;
      } else {
        g4NavigationHistory.SetFirstEntry(MutableG4Volume(newInstance));
      }
    }
  }

  // Remove extra levels when the new state is shallower than the previous history.
  if (g4HistoryDepth >= level) {
    g4NavigationHistory.BackLevel(static_cast<G4int>(g4HistoryDepth - level + 1));
  }
}

G4ParticleDefinition *GetParticleDefinition(ParticleType particleType)
{
  switch (particleType) {
  case ParticleType::Electron:
    return G4Electron::Definition();
  case ParticleType::Positron:
    return G4Positron::Definition();
  case ParticleType::Gamma:
    return G4Gamma::Definition();
  default:
    std::cerr << "Error: unknown particle type " << static_cast<int>(particleType) << "\n";
    std::abort();
  }
}

G4double VelocityFromKineticEnergy(const G4ParticleDefinition &particle, G4double kineticEnergy)
{
  if (kineticEnergy <= 0.) return 0.;

  const G4double mass = particle.GetPDGMass();
  if (mass <= 0.) return CLHEP::c_light;

  return CLHEP::c_light * std::sqrt(kineticEnergy * (kineticEnergy + 2. * mass)) / (kineticEnergy + mass);
}

void SetCurrentStepNumber(G4Track &track, G4int stepNumber)
{
  const G4int delta = stepNumber - track.GetCurrentStepNumber();
#ifdef ADEPT_HAS_G4TRACK_NSTEP_INCREMENT
  track.IncrementCurrentStepNumber(delta);
#else
  // Without the counted overload, this helper is used only for newly constructed tracks.
  for (G4int i = 0; i < delta; ++i) {
    track.IncrementCurrentStepNumber();
  }
#endif
}

void MergeNuclearReplayIntoVisibleStep(const G4Track &scratchTrack, const G4Step &scratchStep, G4Step &visibleStep,
                                       bool isLeptonNuclearStep)
{
  G4Track *visibleTrack             = visibleStep.GetTrack();
  G4StepPoint *visiblePostStepPoint = visibleStep.GetPostStepPoint();
  const G4StepPoint *scratchPost    = scratchStep.GetPostStepPoint();

  visibleTrack->SetTrackStatus(scratchTrack.GetTrackStatus());
  visibleTrack->SetKineticEnergy(scratchTrack.GetKineticEnergy());
  visiblePostStepPoint->SetKineticEnergy(scratchPost->GetKineticEnergy());
  visiblePostStepPoint->SetVelocity(scratchPost->GetVelocity());
  visiblePostStepPoint->SetStepStatus(scratchPost->GetStepStatus());

  if (isLeptonNuclearStep) {
    visibleTrack->SetMomentumDirection(scratchTrack.GetMomentumDirection());
    visibleTrack->SetVelocity(scratchTrack.GetVelocity());
    visiblePostStepPoint->SetMomentumDirection(scratchPost->GetMomentumDirection());
  }
}

} // namespace

AdePTGeant4Integration::~AdePTGeant4Integration() {}

void AdePTGeant4Integration_detail::HandoffValidatorDeleter::operator()(HandoffValidator *ptr)
{
  delete ptr;
}

void AdePTGeant4Integration::EnableHandoffValidation()
{
  fHandoffValidator.reset(new HandoffValidator());
}

void AdePTGeant4Integration::RejectTrajectoryStorage(const char *origin)
{
  if (G4EventManager::GetEventManager()->GetTrackingManager()->GetStoreTrajectory() == 0) return;
  G4Exception(origin, "TrajectoryStorageNotSupported", FatalException,
              "Trajectories are not supported with AdePT. Disable /tracking/storeTrajectory and "
              "/vis/scene/add/trajectories, and do not call SetStoreTrajectory() in user tracking actions. See "
              "https://adept-project.readthedocs.io/en/latest/user/gpu_tracking.html");
}

void AdePTGeant4Integration::ValidateHandoff(GPUStep const &parentStep, G4Track const &track)
{
  auto const &endState = parentStep.fPostStepPoint.fNavigationState;
  if (parentStep.fStepLimProcessId != kAdePTOutOfGPURegionProcess || !endState.IsOnBoundary() || endState.IsOutside())
    return;
  auto const &end = parentStep.fPostStepPoint.fPosition;
  fHandoffValidator->Check(MakeTouchableFromNavState(parentStep.fPreStepPoint.fNavigationState),
                           track.GetTouchableHandle(), G4ThreeVector(end.x(), end.y(), end.z()), track.GetPosition(),
                           track.GetMomentumDirection());
}

void AdePTGeant4Integration::QueueDeferredStep(std::span<const GPUStep> gpuSteps, DeferredStepType type)
{
  if (gpuSteps.empty()) return;

  DeferredStep deferred;
  deferred.firstGPUStep = fDeferredGPUSteps.size();
  deferred.numGPUSteps  = gpuSteps.size();
  deferred.type         = type;
  fDeferredGPUSteps.insert(fDeferredGPUSteps.end(), gpuSteps.begin(), gpuSteps.end());
  fDeferredSteps.push_back(deferred);
}

AdePTGeant4Integration::DeferredStepStore AdePTGeant4Integration::TakeDeferredSteps()
{
  DeferredStepStore deferred;
  deferred.gpuSteps.swap(fDeferredGPUSteps);
  deferred.steps.swap(fDeferredSteps);
  return deferred;
}

void AdePTGeant4Integration::ReturnDeferredTrack(std::span<const GPUStep> gpuSteps, bool const useHostData)
{
  assert(gpuSteps.size() == 1);

  const GPUStep &parentStep = gpuSteps.front();
  assert(parentStep.fParticleType == ParticleType::Gamma || parentStep.fStepLimProcessId == kAdePTFinishOnCPUProcess);
  assert(parentStep.fStepLimProcessId == kAdePTOutOfGPURegionProcess ||
         parentStep.fStepLimProcessId == kAdePTFinishOnCPUProcess);
  assert(parentStep.fTotalEnergyDeposit == 0.);
  // Without HostTrackData, the returned track carries only its identity (see ProcessGPUStep).
  HostTrackData dummy;
  if (!useHostData) {
    const auto ids   = fHostTrackDataMapper->getG4Ids(parentStep.fTrackID, parentStep.fParentID);
    dummy.g4id       = ids.g4id;
    dummy.g4parentid = ids.g4parentid;
  }
  HostTrackData &parentTData = useHostData ? fHostTrackDataMapper->get(parentStep.fTrackID) : dummy;

  auto *returnedParentTrack = MakeReturnedTrackFromStep(
      parentStep, parentTData, /*setStopButAlive=*/parentStep.fStepLimProcessId == kAdePTFinishOnCPUProcess);
  if (fHandoffValidator) ValidateHandoff(parentStep, *returnedParentTrack);
  if (!useHostData) AttachUserTrackInformation(*returnedParentTrack);
  PushReturnedTrack(returnedParentTrack);
  fHostTrackDataMapper->retireToCPU(parentStep.fTrackID);
}

void AdePTGeant4Integration::AttachUserTrackInformation(G4Track &track) const
{
  if (fUserTrackInformationFactory == nullptr || track.GetUserInformation() != nullptr) return;
  track.SetUserInformation(fUserTrackInformationFactory(track));
}

void AdePTGeant4Integration::PushReturnedTrack(G4Track *track)
{
  auto *stackManager      = G4EventManager::GetEventManager()->GetStackManager();
  const auto urgentBefore = stackManager->GetNUrgentTrack();
  stackManager->PushOneTrack(track);
  if (stackManager->GetNUrgentTrack() > urgentBefore) ++fNumUrgentReturnedTracks;
}

G4Track *AdePTGeant4Integration::MakeTrackForCPUStacking(const G4Track &track, G4int nSteps) const
{
  auto *dynamic =
      new G4DynamicParticle(track.GetParticleDefinition(), track.GetMomentumDirection(), track.GetKineticEnergy());
  dynamic->SetPrimaryParticle(track.GetDynamicParticle()->GetPrimaryParticle());

  auto *clone = new G4Track(dynamic, track.GetGlobalTime(), track.GetPosition());
  SetCurrentStepNumber(*clone, std::max(1, nSteps));
  clone->SetTrackID(track.GetTrackID());
  clone->SetParentID(track.GetParentID());
  clone->SetLocalTime(track.GetLocalTime());
  clone->SetProperTime(track.GetProperTime());
  clone->SetWeight(track.GetWeight());
  clone->SetCreatorProcess(track.GetCreatorProcess());
  clone->SetStepLength(track.GetStepLength());
  clone->SetMomentumDirection(track.GetMomentumDirection());
  clone->SetVertexPosition(track.GetVertexPosition());
  clone->SetVertexMomentumDirection(track.GetVertexMomentumDirection());
  clone->SetVertexKineticEnergy(track.GetVertexKineticEnergy());
  clone->SetLogicalVolumeAtVertex(const_cast<G4LogicalVolume *>(track.GetLogicalVolumeAtVertex()));
  clone->SetTouchableHandle(track.GetTouchableHandle());
  clone->SetNextTouchableHandle(track.GetNextTouchableHandle());
#ifdef ADEPT_USE_ORIGINNAVSTATE
  clone->SetOriginTouchableHandle(track.GetOriginTouchableHandle());
#endif
  clone->SetUserInformation(track.GetUserInformation());
  clone->SetTrackStatus(G4TrackStatus::fAlive);
  return clone;
}

G4Track *AdePTGeant4Integration::MakeReturnedTrackFromStep(GPUStep const &parentStep, const HostTrackData &hostTData,
                                                           bool setStopButAlive) const
{
  G4ThreeVector direction(parentStep.fPostStepPoint.fMomentumDirection.x(),
                          parentStep.fPostStepPoint.fMomentumDirection.y(),
                          parentStep.fPostStepPoint.fMomentumDirection.z());
  G4ThreeVector position(parentStep.fPostStepPoint.fPosition.x(), parentStep.fPostStepPoint.fPosition.y(),
                         parentStep.fPostStepPoint.fPosition.z());
  // VecGeom has decided that the track left the GPU region and is now in the CPU region. The coordinate can
  // still be exactly on the shared boundary, though. Geant4 did not make that boundary crossing itself, so its
  // navigator has no last-exited-daughter state to stop the next geometry step from immediately finding the GPU
  // daughter again. If that happens, AdePT offloads the track back to the GPU without any real progress and the track
  // can bounce. This tiny handoff-only push moves the point just far enough along the outgoing direction for CPU
  // tracking to resume on the CPU side of the boundary.
  if (parentStep.fStepLimProcessId == kAdePTOutOfGPURegionProcess &&
      parentStep.fPostStepPoint.fNavigationState.IsOnBoundary()) {
    position += kG4HandoffPush * direction;
  }

  auto *dynamic = new G4DynamicParticle(GetParticleDefinition(parentStep.fParticleType), direction,
                                        parentStep.fPostStepPoint.fEKin);
  dynamic->SetPrimaryParticle(hostTData.primary);

  auto *track = new G4Track(dynamic, parentStep.fGlobalTime, position);
  SetCurrentStepNumber(*track, std::max<G4int>(1, parentStep.fStepCounter));
  track->SetTrackID(hostTData.g4id);
  track->SetParentID(hostTData.g4parentid);
  track->SetLocalTime(parentStep.fLocalTime);
  track->SetProperTime(parentStep.fProperTime);
  track->SetWeight(parentStep.fTrackWeight);
  track->SetCreatorProcess(hostTData.creatorProcess);
  track->SetVertexPosition(hostTData.vertexPosition);
  track->SetVertexMomentumDirection(hostTData.vertexMomentumDirection);
  track->SetVertexKineticEnergy(hostTData.vertexKineticEnergy);
  track->SetLogicalVolumeAtVertex(hostTData.logicalVolumeAtVertex);
  if (!parentStep.fPostStepPoint.fNavigationState.IsOutside()) {
    auto touchable = MakeTouchableFromNavState(parentStep.fPostStepPoint.fNavigationState);
    track->SetTouchableHandle(touchable);
    track->SetNextTouchableHandle(touchable);
  }
#ifdef ADEPT_USE_ORIGINNAVSTATE
  // A track without HostTrackData (gpuId 0 in the stand-in) has an ID, but no origin navigation state
  if (hostTData.gpuId != 0) {
    track->SetOriginTouchableHandle(MakeTouchableFromNavState(hostTData.originNavState));
  }
#endif
  track->SetUserInformation(hostTData.userTrackInfo);
  if (setStopButAlive) track->SetTrackStatus(fStopButAlive);
  return track;
}

G4Track *AdePTGeant4Integration::ConstructSecondaryTrackInPlace(GPUStep const *secStep) const
{
  auto &so = *fStepReconstructionObjects;

  const ParticleType ptype = secStep->fParticleType;

  if (ptype == ParticleType::Electron) {
    if (so.secEUsed >= so.kMaxSecElectrons) std::abort();
    return so.secTrk[so.secEBase + so.secEUsed++];
  }

  if (ptype == ParticleType::Positron) {
    if (so.secPUsed >= so.kMaxSecPositrons) std::abort();
    return so.secTrk[so.secPBase + so.secPUsed++];
  }

  if (ptype == ParticleType::Gamma) {
    if (so.secGUsed >= so.kMaxSecGammas) std::abort();
    return so.secTrk[so.secGBase + so.secGUsed++];
  }

  std::abort();
}

void AdePTGeant4Integration::ProcessGPUStep(std::span<const GPUStep> gpuSteps, bool const callUserSteppingAction,
                                            bool const callUserTrackingAction, bool const useHostData)
{

  if (!fStepReconstructionObjects) {
    fStepReconstructionObjects.reset(new AdePTGeant4Integration_detail::StepReconstructionObjects());
  }

  // Reset secondary tracks, as their dynamic properties change from returned step to step
  fStepReconstructionObjects->ResetSecondaryTracks();
  // Clear the persistent secondary vector
  fStepReconstructionObjects->fSecondaryVector->clear();

  // first step in the span is the parent step
  const GPUStep &parentStep = gpuSteps[0];

  assert(gpuSteps.size() == static_cast<decltype(gpuSteps.size())>(1 + parentStep.fNumSecondaries));

  // Reconstruct G4NavigationHistory and G4Step, then call the SD code for the returned step
  vecgeom::NavigationState const &preNavState = parentStep.fPreStepPoint.fNavigationState;
  // Reconstruct Pre-Step point G4NavigationHistory
  vecgeom::NavigationState const &postNavState = parentStep.fPostStepPoint.fNavigationState;
  if (!postNavState.IsOutside()) {
    FillG4NavigationHistories(preNavState, postNavState, fStepReconstructionObjects->fPreG4NavigationHistory,
                              fStepReconstructionObjects->fPostG4NavigationHistory);
  } else {
    FillG4NavigationHistory(preNavState, fStepReconstructionObjects->fPreG4NavigationHistory);
  }
  (*fStepReconstructionObjects->fPreG4TouchableHistoryHandle)
      ->UpdateYourself(fStepReconstructionObjects->fPreG4NavigationHistory.GetTopVolume(),
                       &fStepReconstructionObjects->fPreG4NavigationHistory);
  // Reconstruct Post-Step point G4NavigationHistory
  if (!postNavState.IsOutside()) {
    (*fStepReconstructionObjects->fPostG4TouchableHistoryHandle)
        ->UpdateYourself(fStepReconstructionObjects->fPostG4NavigationHistory.GetTopVolume(),
                         &fStepReconstructionObjects->fPostG4NavigationHistory);
  } else {
    // UpdateYourself(nullptr, ...) clears only the first entry, so discard any cached daughter levels first.
    fStepReconstructionObjects->fPostG4NavigationHistory.Reset();
    (*fStepReconstructionObjects->fPostG4TouchableHistoryHandle)
        ->UpdateYourself(nullptr, &fStepReconstructionObjects->fPostG4NavigationHistory);
  }

  // Get step status
  // NOTE: Currently, we only check for the geometrical boundary, other statuses are set as unknown for now
  G4StepStatus preStepStatus{G4StepStatus::fUndefined};
  G4StepStatus postStepStatus{G4StepStatus::fUndefined};
  if (preNavState.IsOnBoundary()) {
    preStepStatus = G4StepStatus::fGeomBoundary;
  }
  if (postNavState.IsOnBoundary()) {
    postStepStatus = G4StepStatus::fGeomBoundary;
  }
  // if the track has left the world, set to
  if (postNavState.IsOutside()) {
    postStepStatus = G4StepStatus::fWorldBoundary;
  }

  // When host data is used, the HostTrackData Mapper entry must already exist:
  // - for particles created on CPU, it was created in the AdePTTrackingManager when offloading to GPU,
  // - for particles created on GPU, it was created in InitSecondaryHostTrackDataFromParent below

  const bool isGammaNuclearStep = parentStep.fParticleType == ParticleType::Gamma && parentStep.fStepLimProcessId == 3;
  const bool isLeptonNuclearStep =
      (parentStep.fParticleType == ParticleType::Electron || parentStep.fParticleType == ParticleType::Positron) &&
      parentStep.fStepLimProcessId == 3;
  const bool isOutOfGPURegionStep = parentStep.fStepLimProcessId == kAdePTOutOfGPURegionProcess;
  const bool isFinishOnCPUStep    = parentStep.fStepLimProcessId == kAdePTFinishOnCPUProcess;
  const bool isNuclearStep        = isGammaNuclearStep || isLeptonNuclearStep;
  const bool isDeferredStep       = isNuclearStep || isOutOfGPURegionStep || isFinishOnCPUStep;
  // Deferred steps must not create GPU secondaries: the return to CPU happens
  // before interactions or at boundaries, and nuclear secondaries are created
  // later by PerformNuclear on the host.
  assert(!isDeferredStep || parentStep.fNumSecondaries == 0);

  bool returnParentTrackToG4   = false;
  G4Track *returnedParentTrack = nullptr;

  HostTrackData dummy; // default constructed dummy if no advanced information is available
  // Without HostTrackData, the step is replayed with the track's own Geant4 ID and its parent's, which stay the same
  // for the whole event (HostTrackDataMapper::getG4Ids), so that sensitive detectors and user actions keep the steps
  // of different tracks apart. They also identify the track if it is handed back to the CPU.
  if (!useHostData) {
    const auto ids   = fHostTrackDataMapper->getG4Ids(parentStep.fTrackID, parentStep.fParentID);
    dummy.g4id       = ids.g4id;
    dummy.g4parentid = ids.g4parentid;
  }

  const bool callUserActions = (callUserTrackingAction || callUserSteppingAction);

  // The caller guarantees the mapper entry exists when useHostData is true.
  HostTrackData &parentTData = useHostData ? fHostTrackDataMapper->get(parentStep.fTrackID) : dummy;
  // The user information the replayed track starts with (FillG4Track), kept as a copy, as the reference parentTData is
  // invalidated when the secondaries' HostTrackData is created.
  G4VUserTrackInformation *const replayedUserInfo = parentTData.userTrackInfo;

  // Fill the G4Step, fill the G4Track, and intertwine them
  switch (parentStep.fParticleType) {
  case ParticleType::Electron:
    fStepReconstructionObjects->fG4Step->SetTrack(fStepReconstructionObjects->fElectronTrack);
    break;
  case ParticleType::Positron:
    fStepReconstructionObjects->fG4Step->SetTrack(fStepReconstructionObjects->fPositronTrack);
    break;
  case ParticleType::Gamma:
    fStepReconstructionObjects->fG4Step->SetTrack(fStepReconstructionObjects->fGammaTrack);
    break;
  default:
    std::cerr << "Error: unknown particle type " << static_cast<int>(parentStep.fParticleType) << "\n";
    std::abort();
  }

#ifdef ADEPT_HAS_G4TRACK_NSTEP_INCREMENT
  SetCurrentStepNumber(*fStepReconstructionObjects->fG4Step->GetTrack(), parentStep.fStepCounter);
#endif
  FillG4Step(&parentStep, fStepReconstructionObjects->fG4Step,
             *fStepReconstructionObjects->fPreG4TouchableHistoryHandle,
             *fStepReconstructionObjects->fPostG4TouchableHistoryHandle, preStepStatus, postStepStatus,
             callUserTrackingAction, callUserSteppingAction);
  FillG4Track(&parentStep, fStepReconstructionObjects->fG4Step->GetTrack(), parentTData,
              *fStepReconstructionObjects->fPreG4TouchableHistoryHandle,
              *fStepReconstructionObjects->fPostG4TouchableHistoryHandle);
  fStepReconstructionObjects->fG4Step->GetTrack()->SetStep(fStepReconstructionObjects->fG4Step);

  // Create and attach secondaries.
  // User tracking callbacks for the secondaries are delayed until after the
  // parent step callbacks to match Geant4 ordering
  {
    // Attention!!! The reference parentTData to the hostTrackDataMapper will be invalidated by inserting a new element
    // via create()! Therefore, the g4id that is needed as a parent ID for the secondaries must be saved before!
    const auto parentID = parentTData.g4id;

    // the steps after the first one in the span are the initializing steps for the secondaries
    std::span<const GPUStep> secondaries = gpuSteps.subspan(1);
    // Loop over secondaries, create and fill info, and attach to secondary vector of the GPUStep
    for (const GPUStep &secStep : secondaries) {

      // 1. Create HostTrackData
      HostTrackData &secTData = fHostTrackDataMapper->create(secStep.fTrackID);

      // 2. Initialize from parent
      InitSecondaryHostTrackDataFromParent(&secStep, secTData, parentID, parentStep.fParticleType,
                                           *fStepReconstructionObjects->fPreG4TouchableHistoryHandle);

      // 3. Construct G4Track in place
      G4Track *secTrack = ConstructSecondaryTrackInPlace(&secStep);

      // 4. Fill data for secondary track
      FillG4Track(&secStep, secTrack, secTData, *fStepReconstructionObjects->fPreG4TouchableHistoryHandle,
                  *fStepReconstructionObjects->fPostG4TouchableHistoryHandle);

      // 5. Attach secondaries to G4Step: the fSecondaryVector is the persistent
      // storage for the G4Step->SecondaryVector.
      fStepReconstructionObjects->fSecondaryVector->push_back(secTrack);
    }
  }

  // Handling of Steps that hit a nuclear reaction:
  // before calling the SD code and the user actions, the nuclear reactions must be invoked, as those
  // create new secondaries
  if (isNuclearStep) {
    // Two different objects are needed here:
    // - the visible G4 step, which must keep the transported GPU step data
    // - a temporary G4 track/step, used only to call the Geant4 nuclear process
    // After the nuclear call, only the produced secondaries and the updated
    // parent final state are copied back.
    if (fHepEmTrackingManager == nullptr) {
      throw std::runtime_error("Specialized HepEmTrackingManager no longer valid in integration!");
    }

    G4VProcess *nuclearProcess = nullptr;
    int particleID             = 2;
    if (isGammaNuclearStep) {
      nuclearProcess = fHepEmTrackingManager->GetGammaNuclearProcess();
      particleID     = 2;
    } else {
      particleID     = parentStep.fParticleType == ParticleType::Electron ? 0 : 1;
      nuclearProcess = particleID == 0 ? fHepEmTrackingManager->GetElectronNuclearProcess()
                                       : fHepEmTrackingManager->GetPositronNuclearProcess();
    }

    if (nuclearProcess != nullptr) {
      returnParentTrackToG4 = isLeptonNuclearStep;

      G4ThreeVector const position(parentStep.fPostStepPoint.fPosition.x(), parentStep.fPostStepPoint.fPosition.y(),
                                   parentStep.fPostStepPoint.fPosition.z());
      G4ThreeVector const direction(parentStep.fPostStepPoint.fMomentumDirection.x(),
                                    parentStep.fPostStepPoint.fMomentumDirection.y(),
                                    parentStep.fPostStepPoint.fMomentumDirection.z());

      auto *dynamic = new G4DynamicParticle(fStepReconstructionObjects->fG4Step->GetTrack()->GetParticleDefinition(),
                                            direction, parentStep.fPostStepPoint.fEKin);

      auto *nuclearReactionTrack = new G4Track(dynamic, parentStep.fGlobalTime, position);
      SetCurrentStepNumber(*nuclearReactionTrack, std::max<G4int>(1, parentStep.fStepCounter));
      nuclearReactionTrack->SetLocalTime(parentStep.fLocalTime);
      nuclearReactionTrack->SetProperTime(parentStep.fProperTime);
      nuclearReactionTrack->SetWeight(parentStep.fTrackWeight);
      G4TouchableHandle postTouchable;
      // Also without HostTrackData: the nuclear secondaries take this ID as their parent ID
      nuclearReactionTrack->SetTrackID(parentTData.g4id);
      nuclearReactionTrack->SetParentID(parentTData.g4parentid);
      if (useHostData) {
        nuclearReactionTrack->SetCreatorProcess(parentTData.creatorProcess);
        nuclearReactionTrack->SetUserInformation(parentTData.userTrackInfo);
        nuclearReactionTrack->SetVertexPosition(parentTData.vertexPosition);
        nuclearReactionTrack->SetVertexMomentumDirection(parentTData.vertexMomentumDirection);
        nuclearReactionTrack->SetVertexKineticEnergy(parentTData.vertexKineticEnergy);
        nuclearReactionTrack->SetLogicalVolumeAtVertex(parentTData.logicalVolumeAtVertex);
        const_cast<G4DynamicParticle *>(nuclearReactionTrack->GetDynamicParticle())
            ->SetPrimaryParticle(parentTData.primary);
#ifdef ADEPT_USE_ORIGINNAVSTATE
        nuclearReactionTrack->SetOriginTouchableHandle(MakeTouchableFromNavState(parentTData.originNavState));
#endif
      }
      if (const auto postVolume = (*fStepReconstructionObjects->fPostG4TouchableHistoryHandle)->GetVolume();
          postVolume != nullptr) {
        postTouchable = MakeTouchableFromNavState(parentStep.fPostStepPoint.fNavigationState);
        nuclearReactionTrack->SetTouchableHandle(postTouchable);
        nuclearReactionTrack->SetNextTouchableHandle(postTouchable);
      }

      auto nuclearStepOwner = std::make_unique<G4Step>();
      auto *nuclearStep     = nuclearStepOwner.get();
      nuclearStep->NewSecondaryVector();
      nuclearStep->InitializeStep(nuclearReactionTrack);
      nuclearStep->SetTrack(nuclearReactionTrack);
      nuclearReactionTrack->SetStep(nuclearStep);

      // Use per-region ApplyCuts as in G4HepEmTrackingManager to cut secondaries from PerformNuclear
      const int regionIndex =
          nuclearReactionTrack->GetTouchable()->GetVolume()->GetLogicalVolume()->GetRegion()->GetInstanceID();
      const bool isApplyCuts =
          fHepEmTrackingManager->GetConfig()->GetG4HepEmParameters()->fParametersPerRegion[regionIndex].fIsApplyCuts;
      const double cutSecondaryEdep =
          fHepEmTrackingManager->PerformNuclear(nuclearReactionTrack, nuclearStep, particleID, isApplyCuts);
      if (cutSecondaryEdep > 0.0) {
        fStepReconstructionObjects->fG4Step->AddTotalEnergyDeposit(cutSecondaryEdep);
      }

      if (auto *newSecondaries = nuclearStep->GetfSecondary(); newSecondaries != nullptr) {
        for (auto *secondary : *newSecondaries) {
          fStepReconstructionObjects->fSecondaryVector->push_back(secondary);
        }
      }

      // The visible step remains the transported GPU step. Only the nuclear
      // final state is merged back from the scratch replay object.
      MergeNuclearReplayIntoVisibleStep(*nuclearReactionTrack, *nuclearStep, *fStepReconstructionObjects->fG4Step,
                                        isLeptonNuclearStep);

      if (isLeptonNuclearStep) {
        // lepton nuclear: track survives and must be handed back to G4, without the scratch step deleted below
        nuclearReactionTrack->SetStep(nullptr);
        returnedParentTrack = nuclearReactionTrack;
      } else {
        // gamma nuclear: track stops with the interaction, thus delete UserTrackData and track
        nuclearReactionTrack->SetUserInformation(nullptr);
        delete nuclearReactionTrack;
      }
    } else {
      // No nuclear processes attached
      // Fallback only for the case without an attached Geant4 nuclear process:
      // there is then no temporary nuclear-replay track that can be continued
      // on the CPU, so we create a separate heap-owned track for the stack.
      returnedParentTrack   = MakeTrackForCPUStacking(*fStepReconstructionObjects->fG4Step->GetTrack(),
                                                      static_cast<G4int>(parentStep.fStepCounter));
      returnParentTrackToG4 = true;
    }
  } else if (isOutOfGPURegionStep || isFinishOnCPUStep) {
    returnedParentTrack   = MakeReturnedTrackFromStep(parentStep, parentTData, /*setStopButAlive=*/isFinishOnCPUStep);
    returnParentTrackToG4 = true;
    if (fHandoffValidator) ValidateHandoff(parentStep, *returnedParentTrack);
  }

  // Now, the G4Step is fully initialized and also contains the secondaries created in that step.

  // Call the sensitive detector if it is defined and this is not the initializing step.
  // As in G4, this is called before the SteppingAction
  G4VSensitiveDetector *aSensitiveDetector =
      fStepReconstructionObjects->fPreG4NavigationHistory
          .GetVolume(fStepReconstructionObjects->fPreG4NavigationHistory.GetDepth())
          ->GetLogicalVolume()
          ->GetSensitiveDetector();

  if (aSensitiveDetector != nullptr && parentStep.fStepCounter != 0) {
    aSensitiveDetector->Hit(fStepReconstructionObjects->fG4Step);
  }

  bool killedByUserSteppingAction = false;
  if (callUserSteppingAction) {
    auto *evtMgr             = G4EventManager::GetEventManager();
    auto *userSteppingAction = evtMgr->GetUserSteppingAction();
    if (userSteppingAction) {
#ifndef NDEBUG
      // Debug-only consistency check, compiled out in release builds: the GPU-born secondaries are already
      // transported on the GPU. The user stepping action may update their metadata, e.g. their user information,
      // but must not remove, replace, reorder, kill or reweight them: the stepping action on the GPU has to take
      // those decisions before the secondaries are created (ClassifySecondary). Note that a stepping action that
      // deletes a removed secondary corrupts the replay storage before this check.
      auto const &secondaries            = *fStepReconstructionObjects->fSecondaryVector;
      const unsigned int nGPUSecondaries = parentStep.fNumSecondaries;
      assert(nGPUSecondaries <=
             static_cast<unsigned int>(AdePTGeant4Integration_detail::StepReconstructionObjects::kMaxSecondaries));
      std::array<G4Track const *, AdePTGeant4Integration_detail::StepReconstructionObjects::kMaxSecondaries>
          gpuSecondaries{};
      std::copy_n(secondaries.begin(), nGPUSecondaries, gpuSecondaries.begin());
#endif

      const auto parentStatus = fStepReconstructionObjects->fG4Step->GetTrack()->GetTrackStatus();
      userSteppingAction->UserSteppingAction(fStepReconstructionObjects->fG4Step);
      killedByUserSteppingAction = parentStatus != fStopAndKill &&
                                   fStepReconstructionObjects->fG4Step->GetTrack()->GetTrackStatus() == fStopAndKill;

#ifndef NDEBUG
      bool unchanged = nGPUSecondaries == 0 || secondaries.size() == nGPUSecondaries;
      for (unsigned int i = 0; unchanged && i < nGPUSecondaries; ++i) {
        unchanged = secondaries[i] == gpuSecondaries[i] && secondaries[i]->GetTrackStatus() == fAlive &&
                    secondaries[i]->GetWeight() == gpuSteps[1 + i].fTrackWeight;
      }
      if (!unchanged) {
        throw std::runtime_error("AdePT: the user stepping action removed, replaced, killed or reweighted a GPU-born "
                                 "secondary of GPU track " +
                                 std::to_string(parentStep.fTrackID) +
                                 ", which is already transported on the GPU. The stepping action on the GPU must "
                                 "reject such secondaries before creating them (ClassifySecondary).");
      }
#endif
    }
  }

  // As in Geant4, a track that the user stepping action kills ends in this step, also if it is handed over to the CPU
  const bool killedOnHandOver = returnParentTrackToG4 && killedByUserSteppingAction;
  if (killedOnHandOver) {
    returnedParentTrack->SetUserInformation(nullptr); // owned by the HostTrackData, which is removed below
    delete returnedParentTrack;
    returnedParentTrack   = nullptr;
    returnParentTrackToG4 = false;
  }

  // call UserTrackingAction if required
  if ((parentStep.fLastStepOfTrack || killedOnHandOver) && !returnParentTrackToG4 && (callUserTrackingAction)) {
    auto *evtMgr             = G4EventManager::GetEventManager();
    auto *userTrackingAction = evtMgr->GetUserTrackingAction();
    if (userTrackingAction) userTrackingAction->PostUserTrackingAction(fStepReconstructionObjects->fG4Step->GetTrack());
  }

  // GPU-born secondaries only get the PreUserTracking callback after the parent
  // step has been fully processed. Hadronic secondaries created by the host-side
  // nuclear process stay on the CPU and will receive their normal Geant4
  // tracking callbacks later.
  if (callUserActions) {
    auto *evtMgr                         = G4EventManager::GetEventManager();
    auto *userTrackingAction             = callUserTrackingAction ? evtMgr->GetUserTrackingAction() : nullptr;
    std::span<const GPUStep> secondaries = gpuSteps.subspan(1);
    for (size_t i = 0; i < secondaries.size(); ++i) {
      auto *secondary = (*fStepReconstructionObjects->fSecondaryVector)[i];
      if (secondary == nullptr) continue;

      if (userTrackingAction) userTrackingAction->PreUserTrackingAction(secondary);
#ifndef NDEBUG
      // Trajectories are incompatible with parallel transport. Checked only in debug builds, as this runs for every
      // GPU-born secondary.
      RejectTrajectoryStorage("AdePTGeant4Integration::ProcessGPUStep");
#endif
      auto &secTData = fHostTrackDataMapper->get(secondaries[i].fTrackID);
      if (secTData.userTrackInfo == nullptr && secondary->GetUserInformation() != nullptr) {
        secTData.userTrackInfo = secondary->GetUserInformation();
      }
    }
  }

  // A sensitive detector or a user action may attach user information to the replayed track during this replay, or
  // replace it. The replayed G4Track is reused for the next returned step, which overwrites the pointer, so the
  // information gets the owner it would have in Geant4, where the track owns its user information:
  // - Without HostTrackData, nothing keeps it for the track's next replay, so it is deleted.
  // - With HostTrackData, a track handed back to Geant4 takes it. That track was created before the sensitive detector
  //   and the user actions were called, so it still carries the information this replay started with.
  // - Otherwise, the HostTrackData keeps it for the track's next replays and deletes it when the track ends.
  // As in Geant4, the code that replaces user information is responsible for the replaced object.
  G4Track *replayedTrack = fStepReconstructionObjects->fG4Step->GetTrack();
  if (auto *const info = replayedTrack->GetUserInformation(); info != replayedUserInfo) {
    if (!useHostData) {
      delete info;
    } else if (returnParentTrackToG4) {
      returnedParentTrack->SetUserInformation(info);
    } else {
      fHostTrackDataMapper->get(parentStep.fTrackID).userTrackInfo = info;
    }
    replayedTrack->SetUserInformation(nullptr);
  }

  if (isDeferredStep) {
    // For nuclear steps, only secondaries created on the host exist.
    // The fSecondaryVector must be pushed after the user actions, as those
    // can kill tracks with Russian Roulette and change their weights.
    // This way, the final secondaries can be propagated exactly
    // as they are in the regular Geant4 stepping.
    if (isNuclearStep && !fStepReconstructionObjects->fSecondaryVector->empty()) {
      if (!useHostData) {
        for (auto *secondary : *fStepReconstructionObjects->fSecondaryVector)
          AttachUserTrackInformation(*secondary);
      }
      G4EventManager::GetEventManager()->StackTracks(fStepReconstructionObjects->fSecondaryVector);
    }

    if (returnParentTrackToG4) {
      if (!useHostData) AttachUserTrackInformation(*returnedParentTrack);
      PushReturnedTrack(returnedParentTrack);
    }
  }

  // If this was the last step of a track, the hostTrackData of that track can be safely deleted.
  // Note: This deletes the AdePT-owned UserTrackInfo data
  if (isDeferredStep) {
    auto *parentTrack = fStepReconstructionObjects->fG4Step->GetTrack();
    parentTrack->SetUserInformation(nullptr);
    if (returnParentTrackToG4) {
      fHostTrackDataMapper->retireToCPU(parentStep.fTrackID);
    } else {
      fHostTrackDataMapper->removeTrack(parentStep.fTrackID);
    }
  } else if (parentStep.fLastStepOfTrack) {
    fStepReconstructionObjects->fG4Step->GetTrack()->SetUserInformation(nullptr);
    fHostTrackDataMapper->removeTrack(parentStep.fTrackID);
  }
}

void AdePTGeant4Integration::FillG4NavigationHistory(const vecgeom::NavigationState &aNavState,
                                                     G4NavigationHistory &aG4NavigationHistory) const
{
  MappedPath mappedPath;
  const auto pathSize = FillMappedPath(aNavState, mappedPath);
  UpdateG4NavigationHistory(std::span(mappedPath.data(), pathSize), aG4NavigationHistory);
}

void AdePTGeant4Integration::FillG4NavigationHistories(const vecgeom::NavigationState &preNavState,
                                                       const vecgeom::NavigationState &postNavState,
                                                       G4NavigationHistory &preG4NavigationHistory,
                                                       G4NavigationHistory &postG4NavigationHistory) const
{
  MappedPath preMappedPath;
  MappedPath postMappedPath;
  const auto prePathSize  = FillMappedPath(preNavState, preMappedPath);
  const auto postPathSize = FillMappedPath(postNavState, postMappedPath);

  // Keep pre-then-post mutation order identical to the original pair of calls.
  UpdateG4NavigationHistory(std::span(preMappedPath.data(), prePathSize), preG4NavigationHistory);
  // Most steps end in the volume they started in. Copying the pre-step history is then cheaper than updating the
  // post-step history from the previous step's, and gives the same history and stamped volume state.
  if (postPathSize == prePathSize &&
      std::equal(preMappedPath.begin(), preMappedPath.begin() + prePathSize, postMappedPath.begin())) {
    postG4NavigationHistory = preG4NavigationHistory;
  } else {
    UpdateG4NavigationHistory(std::span(postMappedPath.data(), postPathSize), postG4NavigationHistory);
  }
}

G4TouchableHandle AdePTGeant4Integration::MakeTouchableFromNavState(vecgeom::NavigationState const &navState) const
{
  // Reconstruct the origin touchable history from a VecGeom NavigationState
  // - We can't update the track's navigation history in place as it is a const member
  // - For the same reason, we need to fill a navigation history and then create a touchable history from it
  G4NavigationHistory navigationHistory;
  FillG4NavigationHistory(navState, navigationHistory);

  // G4TouchableHistory constructor does a shallow copy of the navigation history
  // There is no way to transfer ownership of this pointer to the G4TouchableHistory, as the other available method,
  // UpdateYourself() does a shallow copy as well.
  // The temporary history itself does not need pool-managed lifetime. Keeping it
  // on the stack avoids one G4NavigationHistory pool allocation per touchable.
  auto touchableHistory = std::make_unique<G4TouchableHistory>(navigationHistory);

  // Give ownership of the touchable history to a newly created touchable handle, which will now manage its lifetime
  return G4TouchableHandle(touchableHistory.release());
}

void AdePTGeant4Integration::InitSecondaryHostTrackDataFromParent(GPUStep const *secStep, HostTrackData &secTData,
                                                                  int g4ParentID, ParticleType parentType,
                                                                  G4TouchableHandle &preTouchable) const
{
#ifdef DEBUG
  if (secStep->fStepCounter != 0) {
    std::cerr << "\033[1;31mERROR: secondary init called with stepCounter != 0\033[0m\n";
    std::abort();
  }
  if (secStep->fParentID == 0) {
    std::cerr << "\033[1;31mERROR: secondary init called with parentID == 0\033[0m\n";
    std::abort();
  }
  if (secStep->fStepCounter == 0 && fHostTrackDataMapper->contains(secStep->fTrackID)) {
    std::cerr << "\033[1;31mERROR: TRACK ALREADY HAS AN ENTRY (trackID = " << secStep->fTrackID
              << ", parentID = " << secStep->fParentID << ") "
              << " stepLimProcessId " << secStep->fStepLimProcessId << " pdg charge "
              << static_cast<int>(secStep->fParticleType) << " stepCounter " << secStep->fStepCounter << "\033[0m"
              << std::endl;
    std::abort();
  }
#endif

  secTData.g4parentid = g4ParentID;

#ifdef ADEPT_USE_ORIGINNAVSTATE
  secTData.originNavState = secStep->fPostStepPoint.fNavigationState;
#endif
  secTData.logicalVolumeAtVertex = preTouchable->GetVolume()->GetLogicalVolume();
  secTData.vertexPosition = G4ThreeVector(secStep->fPostStepPoint.fPosition.x(), secStep->fPostStepPoint.fPosition.y(),
                                          secStep->fPostStepPoint.fPosition.z());
  secTData.vertexMomentumDirection =
      G4ThreeVector(secStep->fPostStepPoint.fMomentumDirection.x(), secStep->fPostStepPoint.fMomentumDirection.y(),
                    secStep->fPostStepPoint.fMomentumDirection.z());
  secTData.vertexKineticEnergy = secStep->fPostStepPoint.fEKin;

  // For an initializing step, fStepLimProcessId stores the creator-process index, which points
  // to the correct process in the parent particle type process vector.
  const int stepId = secStep->fStepLimProcessId;
  assert(stepId >= 0);
  if (parentType == ParticleType::Electron || parentType == ParticleType::Positron) {
    secTData.creatorProcess = fHepEmTrackingManager->GetElectronNoProcessVector()[stepId];
  } else if (parentType == ParticleType::Gamma) {
    secTData.creatorProcess = fHepEmTrackingManager->GetGammaNoProcessVector()[stepId];
  }
}

void AdePTGeant4Integration::FillG4Track(GPUStep const *aGPUStep, G4Track *aTrack, const HostTrackData &hostTData,
                                         G4TouchableHandle &aPreG4TouchableHandle,
                                         G4TouchableHandle &aPostG4TouchableHandle) const
{

  const G4ThreeVector aPostStepPointMomentumDirection(aGPUStep->fPostStepPoint.fMomentumDirection.x(),
                                                      aGPUStep->fPostStepPoint.fMomentumDirection.y(),
                                                      aGPUStep->fPostStepPoint.fMomentumDirection.z());
  const G4ThreeVector aPostStepPointPosition(aGPUStep->fPostStepPoint.fPosition.x(),
                                             aGPUStep->fPostStepPoint.fPosition.y(),
                                             aGPUStep->fPostStepPoint.fPosition.z());

  // must const-cast as GetDynamicParticle only returns const
  aTrack->SetCreatorProcess(hostTData.creatorProcess);
  auto *dyn = const_cast<G4DynamicParticle *>(aTrack->GetDynamicParticle());
  dyn->SetPrimaryParticle(hostTData.primary);

  aTrack->SetTrackID(hostTData.g4id);           // Real data
  aTrack->SetParentID(hostTData.g4parentid);    // ID of the initial particle that entered AdePT
  aTrack->SetPosition(aPostStepPointPosition);  // Real data
  aTrack->SetGlobalTime(aGPUStep->fGlobalTime); // Real data
  aTrack->SetLocalTime(aGPUStep->fLocalTime);   // Real data
  aTrack->SetProperTime(aGPUStep->fProperTime); // Real data
  if (const auto preVolume = aPreG4TouchableHandle->GetVolume();
      preVolume != nullptr) {                          // protect against nullptr if NavState is outside
    aTrack->SetTouchableHandle(aPreG4TouchableHandle); // Real data
  }
  aTrack->SetNextTouchableHandle(aPostG4TouchableHandle); // Real data, including a null volume at world exit
  // aTrack->SetOriginTouchableHandle(nullptr);                                               // Missing data
  aTrack->SetKineticEnergy(aGPUStep->fPostStepPoint.fEKin);      // Real data
  aTrack->SetMomentumDirection(aPostStepPointMomentumDirection); // Real data
  aTrack->SetVelocity(VelocityFromKineticEnergy(*aTrack->GetParticleDefinition(),
                                                aGPUStep->fPostStepPoint.fEKin)); // Real data
  // aTrack->SetPolarization(); // Missing Data data
  aTrack->SetTrackStatus(aGPUStep->fLastStepOfTrack ? G4TrackStatus::fStopAndKill : G4TrackStatus::fAlive); // Real data
  // aTrack->SetBelowThresholdFlag(false);                                                    // Missing data
  // aTrack->SetGoodForTrackingFlag(false);                                                   // Missing data
  aTrack->SetStepLength(aGPUStep->fStepLength);                          // Real data
  aTrack->SetVertexPosition(hostTData.vertexPosition);                   // Real data
  aTrack->SetVertexMomentumDirection(hostTData.vertexMomentumDirection); // Real data
  aTrack->SetVertexKineticEnergy(hostTData.vertexKineticEnergy);         // Real data
  aTrack->SetLogicalVolumeAtVertex(hostTData.logicalVolumeAtVertex);     // Real data
  // aTrack->SetCreatorModelID(0);                                                            // Missing data
  // aTrack->SetParentResonanceDef(nullptr);                                                  // Missing data
  // aTrack->SetParentResonanceID(0);                                                         // Missing data
  aTrack->SetWeight(aGPUStep->fTrackWeight);
  // if it exists, add UserTrackInfo
  aTrack->SetUserInformation(hostTData.userTrackInfo); // Real data
  // aTrack->SetAuxiliaryTrackInformation(0, nullptr);                                        // Missing data
}

void AdePTGeant4Integration::FillG4Step(GPUStep const *aGPUStep, G4Step *aG4Step,
                                        G4TouchableHandle &aPreG4TouchableHandle,
                                        G4TouchableHandle &aPostG4TouchableHandle, G4StepStatus aPreStepStatus,
                                        G4StepStatus aPostStepStatus, bool callUserTrackingAction,
                                        bool callUserSteppingAction) const
{
  const G4ThreeVector aPostStepPointMomentumDirection(aGPUStep->fPostStepPoint.fMomentumDirection.x(),
                                                      aGPUStep->fPostStepPoint.fMomentumDirection.y(),
                                                      aGPUStep->fPostStepPoint.fMomentumDirection.z());
  const G4ThreeVector aPostStepPointPosition(aGPUStep->fPostStepPoint.fPosition.x(),
                                             aGPUStep->fPostStepPoint.fPosition.y(),
                                             aGPUStep->fPostStepPoint.fPosition.z());

  // G4Step
  aG4Step->SetStepLength(aGPUStep->fStepLength);                 // Real data
  aG4Step->SetTotalEnergyDeposit(aGPUStep->fTotalEnergyDeposit); // Real data
  // aG4Step->SetNonIonizingEnergyDeposit(0);                      // Missing data
  // aG4Step->SetControlFlag(G4SteppingControl::NormalCondition);  // Missing data
  // aG4Step->SetFirstStepFlag();                                  // Missing data
  // aG4Step->SetLastStepFlag();                                   // Missing data
  // GPU transport does not provide first/last-step state per volume.
  // aG4Step->SetPointerToVectorOfAuxiliaryPoints(nullptr);        // Missing data

  // G4Track
  G4Track *aTrack = aG4Step->GetTrack();

  // set the step-defining process for non-initializing steps
  G4VProcess *stepDefiningProcess = nullptr;
  if (aGPUStep->fStepCounter != 0) {
    // not an initial step, therefore setting the step defining process:
    const int stepId         = aGPUStep->fStepLimProcessId;
    const ParticleType ptype = aGPUStep->fParticleType;

    if (ptype == ParticleType::Electron || ptype == ParticleType::Positron) {
      if (stepId == kAdePTTransportationProcess || stepId == kAdePTOutOfGPURegionProcess ||
          stepId == kAdePTFinishOnCPUProcess)
        stepDefiningProcess = fHepEmTrackingManager->GetTransportNoProcess(); // set to transportation
      else if (stepId == -2)
        stepDefiningProcess = fHepEmTrackingManager->GetElectronNoProcessVector()[3]; // MSC
      else if (stepId == -1)
        stepDefiningProcess = fHepEmTrackingManager->GetElectronNoProcessVector()[0]; // dE/dx due to ionization
      else if (stepId == 3) {
        if (ptype == ParticleType::Electron)
          stepDefiningProcess = fHepEmTrackingManager->GetElectronNoProcessVector()[4]; // e- nuclear
        if (ptype == ParticleType::Positron)
          stepDefiningProcess = fHepEmTrackingManager->GetElectronNoProcessVector()[5]; // e+ nuclear
      } else {
        stepDefiningProcess = fHepEmTrackingManager->GetElectronNoProcessVector()[stepId]; // discrete interactions
      }
    } else if (ptype == ParticleType::Gamma) {
      stepDefiningProcess = (stepId == kAdePTTransportationProcess || stepId == kAdePTOutOfGPURegionProcess ||
                             stepId == kAdePTFinishOnCPUProcess)
                                ? fHepEmTrackingManager->GetTransportNoProcess()            // transportation
                                : fHepEmTrackingManager->GetGammaNoProcessVector()[stepId]; // discrete interactions
    }
  }

  // Pre-Step Point
  G4StepPoint *aPreStepPoint = aG4Step->GetPreStepPoint();
  aPreStepPoint->SetPosition(G4ThreeVector(aGPUStep->fPreStepPoint.fPosition.x(), aGPUStep->fPreStepPoint.fPosition.y(),
                                           aGPUStep->fPreStepPoint.fPosition.z())); // Real data
  // aPreStepPoint->SetLocalTime(0);                                                                // Missing data
  aPreStepPoint->SetGlobalTime(aGPUStep->fPreGlobalTime); // Real data
  // aPreStepPoint->SetProperTime(0);                                                               // Missing data
  aPreStepPoint->SetMomentumDirection(G4ThreeVector(aGPUStep->fPreStepPoint.fMomentumDirection.x(),
                                                    aGPUStep->fPreStepPoint.fMomentumDirection.y(),
                                                    aGPUStep->fPreStepPoint.fMomentumDirection.z())); // Real data
  aPreStepPoint->SetKineticEnergy(aGPUStep->fPreStepPoint.fEKin);                                     // Real data
  aPreStepPoint->SetVelocity(VelocityFromKineticEnergy(*aTrack->GetParticleDefinition(),
                                                       aGPUStep->fPreStepPoint.fEKin));              // Real data
  aPreStepPoint->SetTouchableHandle(aPreG4TouchableHandle);                                          // Real data
  aPreStepPoint->SetMaterial(aPreG4TouchableHandle->GetVolume()->GetLogicalVolume()->GetMaterial()); // Real data
  aPreStepPoint->SetMaterialCutsCouple(aPreG4TouchableHandle->GetVolume()->GetLogicalVolume()->GetMaterialCutsCouple());
  // aPreStepPoint->SetSensitiveDetector(nullptr);                                                  // Missing data
  // aPreStepPoint->SetSafety(0);                                                                   // Missing data
  // aPreStepPoint->SetPolarization(); // Missing data
  aPreStepPoint->SetStepStatus(aPreStepStatus); // Missing data
  // aPreStepPoint->SetProcessDefinedStep(nullptr);                                                 // Missing data
  aPreStepPoint->SetMass(aTrack->GetParticleDefinition()->GetPDGMass());     // Real data
  aPreStepPoint->SetCharge(aTrack->GetParticleDefinition()->GetPDGCharge()); // Real data
  // aPreStepPoint->SetMagneticMoment(0);                                                           // Missing data
  aPreStepPoint->SetWeight(aGPUStep->fTrackWeight); // Real data

  // Post-Step Point
  G4StepPoint *aPostStepPoint = aG4Step->GetPostStepPoint();
  aPostStepPoint->SetPosition(aPostStepPointPosition);                   // Real data
  aPostStepPoint->SetLocalTime(aGPUStep->fLocalTime);                    // Real data
  aPostStepPoint->SetGlobalTime(aGPUStep->fGlobalTime);                  // Real data
  aPostStepPoint->SetProperTime(aGPUStep->fProperTime);                  // Real data
  aPostStepPoint->SetMomentumDirection(aPostStepPointMomentumDirection); // Real data
  aPostStepPoint->SetKineticEnergy(aGPUStep->fPostStepPoint.fEKin);      // Real data
  aPostStepPoint->SetVelocity(VelocityFromKineticEnergy(*aTrack->GetParticleDefinition(),
                                                        aGPUStep->fPostStepPoint.fEKin)); // Real data
  aPostStepPoint->SetTouchableHandle(aPostG4TouchableHandle); // Real data, including a null volume at world exit
  const auto *postVolume = aPostG4TouchableHandle->GetVolume();
  aPostStepPoint->SetMaterial(postVolume ? postVolume->GetLogicalVolume()->GetMaterial() : nullptr);
  aPostStepPoint->SetMaterialCutsCouple(postVolume ? postVolume->GetLogicalVolume()->GetMaterialCutsCouple() : nullptr);
  // aPostStepPoint->SetSensitiveDetector(nullptr);                                                   // Missing data
  // aPostStepPoint->SetSafety(0);                                                                    // Missing data
  // aPostStepPoint->SetPolarization(); // Missing data
  aPostStepPoint->SetStepStatus(aPostStepStatus);                             // Missing data
  aPostStepPoint->SetProcessDefinedStep(stepDefiningProcess);                 // Real data
  aPostStepPoint->SetMass(aTrack->GetParticleDefinition()->GetPDGMass());     // Real data
  aPostStepPoint->SetCharge(aTrack->GetParticleDefinition()->GetPDGCharge()); // Real data
  // aPostStepPoint->SetMagneticMoment(0);                                                            // Missing data
  aPostStepPoint->SetWeight(aGPUStep->fTrackWeight); // Real data
}

std::vector<float> AdePTGeant4Integration::GetUniformField() const
{
  std::vector<float> Bfield({0., 0., 0.});

  G4MagneticField *field =
      (G4MagneticField *)G4TransportationManager::GetTransportationManager()->GetFieldManager()->GetDetectorField();

  if (field) {
    G4double origin[3] = {0., 0., 0.};
    G4double temp[3]   = {0., 0., 0.};
    field->GetFieldValue(origin, temp);
    Bfield = {static_cast<float>(temp[0]), static_cast<float>(temp[1]), static_cast<float>(temp[2])};
  }

  return Bfield;
}
