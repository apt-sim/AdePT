// SPDX-FileCopyrightText: 2022 CERN
// SPDX-License-Identifier: Apache-2.0

///   The AdePT-Geant4 integration layer
///   - Initialization and checking of VecGeom geometry
///   - G4Step reconstruction from GPU steps
///   - Processing of reconstructed steps using the Geant4 sensitive detector

#pragma once

#include <AdePT/transport/steps/GPUStep.hh>
#include <AdePT/g4integration/AdePTConfiguration.hh>
#include <AdePT/g4integration/tracking_managers/G4HepEmTrackingManagerSpecialized.hh>
#include <AdePT/g4integration/returned_steps/HostTrackDataMapper.hh>

#include <G4EventManager.hh>
#include <G4Event.hh>
#include <G4Track.hh>

#include <span>
#include <vector>

class HandoffValidator;

namespace AdePTGeant4Integration_detail {
struct StepReconstructionObjects;
struct Deleter {
  void operator()(StepReconstructionObjects *ptr);
};
struct HandoffValidatorDeleter {
  void operator()(HandoffValidator *ptr);
};
} // namespace AdePTGeant4Integration_detail

class AdePTGeant4Integration {
public:
  enum class DeferredStepType : unsigned char { ReplayStep, ReturnTrack };

  /// @brief Stored work for a returned step that is replayed later on the host.
  /// @details
  /// The host collects returned GPU-step blocks during transport and replays
  /// them later in one fixed order, so the Geant4-side work stays
  /// reproducible from run to run.
  struct DeferredStep {
    std::size_t firstGPUStep{0};
    std::size_t numGPUSteps{0};
    DeferredStepType type{DeferredStepType::ReplayStep};
  };

  /// @brief Owns the deferred returned-step data drained from the integration.
  struct DeferredStepStore {
    std::vector<GPUStep> gpuSteps{};
    std::vector<DeferredStep> steps{};
  };

  explicit AdePTGeant4Integration() : fHostTrackDataMapper(std::make_unique<HostTrackDataMapper>()) {}
  ~AdePTGeant4Integration();

  AdePTGeant4Integration(const AdePTGeant4Integration &)            = delete;
  AdePTGeant4Integration &operator=(const AdePTGeant4Integration &) = delete;

  AdePTGeant4Integration(AdePTGeant4Integration &&)            = default;
  AdePTGeant4Integration &operator=(AdePTGeant4Integration &&) = default;

  /// @brief Reconstructs GPU steps on host and calls the user-defined sensitive detector code
  void ProcessGPUStep(std::span<const GPUStep> gpuSteps, bool const callUserSteppingAction = false,
                      bool const callUserTrackingAction = false, bool const useHostData = false);

  /// @brief Return a deferred parent track to Geant4 without rebuilding the visible G4 step.
  /// @details
  /// This is used for returned gamma handoff steps with one parent step,
  /// no secondaries, and zero deposited energy. In that case there is no GPU
  /// step to process on the host, so only the parent G4Track is rebuilt from the
  /// post-step state and pushed back to the Geant4 stack.
  /// Finish-on-CPU handoffs also use this path for all particle types, regardless
  /// of callback or return-all-step settings.
  void ReturnDeferredTrack(std::span<const GPUStep> gpuSteps, bool const useHostData = false);

  /// @brief Returns the Z value of the user-defined uniform magnetic field
  /// @details This function can only be called when the user-defined field is a G4UniformMagField
  std::vector<float> GetUniformField() const;

  int GetEventID() const { return G4EventManager::GetEventManager()->GetConstCurrentEvent()->GetEventID(); }

  int GetThreadID() const { return G4Threading::G4GetThreadId(); }

  HostTrackDataMapper &GetHostTrackDataMapper() { return *fHostTrackDataMapper; }

  /// @brief Defer a returned step for later sorted replay on the host.
  /// @details Not used with /adept/directHandoff, which processes these steps as soon as they arrive.
  void QueueDeferredStep(std::span<const GPUStep> gpuSteps, DeferredStepType type = DeferredStepType::ReplayStep);

  /// @brief Transfer ownership of the currently queued deferred steps.
  /// @details
  /// This drains the integration-local deferred-step storage without copying it.
  DeferredStepStore TakeDeferredSteps();

  /// @brief Number of returned parent tracks (e-, e+, gamma) that this worker has put on the urgent Geant4 stack.
  /// @details
  /// Used by /adept/directHandoff: a returned track on the urgent stack guarantees that Geant4 hands a track to the
  /// AdePT tracking manager in its next pass, and therefore calls `FlushEvent` again before the event ends.
  /// Secondaries of nuclear interactions performed on the host are not counted: they can all be hadrons, which are
  /// not tracked by AdePT.
  unsigned long long GetNumUrgentReturnedTracks() const { return fNumUrgentReturnedTracks; }

  void SetHepEmTrackingManager(G4HepEmTrackingManagerSpecialized *hepEmTrackingManager)
  {
    fHepEmTrackingManager = hepEmTrackingManager;
  }

  /// @brief Check every track returned because it left the GPU regions (/adept/validateHandoff).
  void EnableHandoffValidation();

  /// @brief The handoff validator, or nullptr when the check is off.
  HandoffValidator *GetHandoffValidator() const { return fHandoffValidator.get(); }

  /// @brief Set the experiment's factory of user track information for tracks without HostTrackData that are handed
  /// to Geant4 (AdePTConfiguration::SetUserTrackInformationFactory), nullptr for none.
  void SetUserTrackInformationFactory(AdePTConfiguration::UserTrackInformationFactory factory)
  {
    fUserTrackInformationFactory = factory;
  }

  /// @brief Abort with a G4Exception if trajectory storage is enabled.
  /// @details
  /// Trajectories are fundamentally incompatible with parallel particle transport: G4TrackingManager holds a single
  /// trajectory per thread, which cannot follow tracks transported in parallel on the GPU. AdePT calls this when it
  /// receives a track and before it offloads a track. Debug builds also call it after the PreUserTrackingAction of
  /// each GPU-born secondary.
  /// @param origin the function reported in the G4Exception
  static void RejectTrajectoryStorage(const char *origin);

private:
  /// @brief Push a returned parent track (e-, e+ or gamma) to the Geant4 stack and count it if it is urgent.
  /// @details The stacking action may kill the track or classify it as waiting; only an urgent track is counted, see
  /// GetNumUrgentReturnedTracks.
  void PushReturnedTrack(G4Track *track);

  /// @brief Check the handoff of a returned track, if it left the GPU regions on a boundary.
  void ValidateHandoff(GPUStep const &parentStep, G4Track const &track);

  /// @brief Give a track without HostTrackData that is handed to Geant4 the user track information made by the
  /// experiment's factory (SetUserTrackInformationFactory). The track owns it. Does nothing without a factory or if the
  /// track already has user information.
  void AttachUserTrackInformation(G4Track &track) const;

  /// @brief Reconstruct G4TouchableHistory from a VecGeom Navigation index
  void FillG4NavigationHistory(const vecgeom::NavigationState &aNavState,
                               G4NavigationHistory &aG4NavigationHistory) const;

  /// @brief Reconstruct the pre- and post-step histories.
  /// @details Replica and parameterised placements are stamped in pre-then-post order to preserve the
  /// observable Geant4 physical-volume state of the original two-call implementation.
  void FillG4NavigationHistories(const vecgeom::NavigationState &preNavState,
                                 const vecgeom::NavigationState &postNavState,
                                 G4NavigationHistory &preG4NavigationHistory,
                                 G4NavigationHistory &postG4NavigationHistory) const;

  G4TouchableHandle MakeTouchableFromNavState(vecgeom::NavigationState const &navState) const;

  /// @brief Construct the temporary secondary track that is attached to the secondary vector of the parent step
  G4Track *ConstructSecondaryTrackInPlace(GPUStep const *secStep) const;

  void InitSecondaryHostTrackDataFromParent(GPUStep const *secStep, HostTrackData &secTData, int g4ParentID,
                                            ParticleType parentType, G4TouchableHandle &preTouchable) const;

  void FillG4Track(GPUStep const *aGPUStep, G4Track *aG4Track, const HostTrackData &hostTData,
                   G4TouchableHandle &aPreG4TouchableHandle, G4TouchableHandle &aPostG4TouchableHandle) const;

  void FillG4Step(GPUStep const *aGPUStep, G4Step *aG4Step, G4TouchableHandle &aPreG4TouchableHandle,
                  G4TouchableHandle &aPostG4TouchableHandle, G4StepStatus aPreStepStatus, G4StepStatus aPostStepStatus,
                  bool callUserTrackingAction, bool callUserSteppingAction) const;

  /// @brief Create a heap-owned track that can be pushed onto the Geant4 stack.
  /// @details
  /// This is only used as a fallback for gamma/lepton nuclear when no Geant4
  /// nuclear process is attached. In that case there is no temporary nuclear
  /// replay track to continue on the CPU, and the visible reconstructed track
  /// cannot be handed to the stack manager because it is reused integration
  /// storage.
  G4Track *MakeTrackForCPUStacking(const G4Track &track, G4int nSteps) const;

  /// @brief Recreate a track to from a returned parent step to be continued on CPU.
  /// @details
  /// Out-of-GPU-region and finish-on-CPU steps used to hand Geant4 a returned
  /// track built from the post-step state. The visible reconstructed step keeps
  /// the transported GPU-step data, but the continued CPU track must still
  /// match that old current-state handoff.
  G4Track *MakeReturnedTrackFromStep(GPUStep const &parentStep, const HostTrackData &hostTData,
                                     bool setStopButAlive) const;

  // pointer to specialized G4HepEmTrackingManager. Owned by AdePTTrackingManager,
  // this is just a reference to handle gamma-/lepton-nuclear reactions
  G4HepEmTrackingManagerSpecialized *fHepEmTrackingManager{nullptr};

  // helper class to provide the CPU-only data for the returning GPU tracks
  std::unique_ptr<HostTrackDataMapper> fHostTrackDataMapper;

  std::unique_ptr<AdePTGeant4Integration_detail::StepReconstructionObjects, AdePTGeant4Integration_detail::Deleter>
      fStepReconstructionObjects{nullptr};

  std::vector<GPUStep> fDeferredGPUSteps;
  std::vector<DeferredStep> fDeferredSteps;
  unsigned long long fNumUrgentReturnedTracks{0}; ///< see GetNumUrgentReturnedTracks

  std::unique_ptr<HandoffValidator, AdePTGeant4Integration_detail::HandoffValidatorDeleter> fHandoffValidator;

  /// @brief The experiment's factory of user track information, see SetUserTrackInformationFactory
  AdePTConfiguration::UserTrackInformationFactory fUserTrackInformationFactory{nullptr};
};
