// SPDX-FileCopyrightText: 2023 CERN
// SPDX-License-Identifier: Apache-2.0

#include <AdePT/AdePTBuildFlags.hh>
#include <AdePT/g4integration/AdePTTrackingManager.hh>
#include <AdePT/transport/config/AdePTTransportConfig.hh>
#include <AdePT/g4integration/geometry/AdePTGeometryBridge.hh>
#include <AdePT/g4integration/tracking_managers/AdePTThreadId.hh>

#include "G4Threading.hh"
#include "G4Track.hh"
#include "G4EventManager.hh"
#include "G4Event.hh"
#include "G4RunManager.hh"
#include "G4MTRunManager.hh"
#include "G4TransportationManager.hh"
#include "G4FieldManager.hh"
#include "G4EmParameters.hh"

#include "G4Electron.hh"
#include "G4Gamma.hh"
#include "G4Positron.hh"

#include <VecGeom/management/GeoManager.h>

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#ifdef ADEPT_ENABLE_POWER_METER
#include <power_meter.hh>
#endif

namespace {
using AdePTTransport = AdePTTrackingManager::AdePTTransport;

// Store only a weak reference here so the transport lifetime is still owned by
// the thread-local AdePTTrackingManager instances. A static owning shared_ptr
// would keep the transport alive until very late process teardown.
std::weak_ptr<AdePTTransport> &SharedAdePTTransportStorage()
{
  static std::weak_ptr<AdePTTransport> transport;
  return transport;
}

AdePTTransportConfig MakeAdePTTransportConfig(const AdePTConfiguration &configuration)
{
  AdePTTransportConfig transportConfig;
  transportConfig.adeptSeed        = configuration.GetAdePTSeed();
  const auto numThreads            = configuration.GetNumThreads();
  transportConfig.numThreads       = numThreads > 0 ? static_cast<unsigned int>(numThreads) : 0u;
  transportConfig.trackCapacity    = static_cast<unsigned int>(1024 * 1024 * configuration.GetMillionsOfTrackSlots());
  transportConfig.stepCapacity     = static_cast<unsigned int>(1024 * 1024 * configuration.GetMillionsOfHitSlots());
  transportConfig.debugLevel       = configuration.GetVerbosity();
  transportConfig.deviceStackLimit = configuration.GetDeviceStackLimit();
  transportConfig.deviceHeapLimit  = configuration.GetDeviceHeapLimit();
  transportConfig.lastNParticlesOnCPU          = configuration.GetLastNParticlesOnCPU();
  transportConfig.maxWDTIter                   = configuration.GetMaxWDTIter();
  transportConfig.kernelOptions.returnAllSteps = configuration.GetReturnAllSteps();
  // Returning every GPU step also requires the synthetic first-step records for GPU-born secondaries.
  transportConfig.kernelOptions.returnLastStep =
      configuration.GetReturnFirstAndLastStep() || configuration.GetReturnAllSteps();
  transportConfig.kernelOptions.maxChargedLooperCount = configuration.GetMaxChargedLooperCount();
  transportConfig.bfieldFile                          = configuration.GetCovfieBfieldFile();
  transportConfig.cpuCapacityFactor                   = configuration.GetCPUCapacityFactor();
  transportConfig.cpuCopyFraction                     = configuration.GetHitBufferFlushThreshold();
  transportConfig.stepBufferSafetyFactor              = configuration.GetHitBufferSafetyFactor();
#if defined(ADEPT_STEPACTION_TYPE) && (ADEPT_STEPACTION_TYPE == 1)
  // In CMS builds the selected parameter type is CMSSteppingActionParams, see SteppingActionParams.hh.
  transportConfig.steppingActionParams = configuration.GetCMSSteppingActionConfig().params;
#elif defined(ADEPT_STEPACTION_TYPE) && (ADEPT_STEPACTION_TYPE == 3)
  // In ATLAS builds the selected parameter type is ATLASSteppingActionParams, see SteppingActionParams.hh.
  transportConfig.steppingActionParams = configuration.GetATLASSteppingActionConfig().params;
#endif
  return transportConfig;
}

bool CallUserSteppingAction(const AdePTConfiguration &configuration)
{
  return configuration.GetCallUserSteppingAction();
}

bool CallUserTrackingAction(const AdePTConfiguration &configuration)
{
  return configuration.GetCallUserTrackingAction();
}

bool IsCopySpecificVolume(EVolume type)
{
  return type == kReplica || type == kParameterised;
}

bool MatchesG4HistoryLevel(vecgeom::VPlacedVolume const *vecgeomDaughter, G4VPhysicalVolume const *g4Volume,
                           EVolume g4VolumeType, G4int g4CopyNo)
{
  const auto instance = AdePTGeometryBridge::GetMappedVolumeInstance(vecgeomDaughter);
  if (instance.g4Volume != g4Volume) return false;

  if (IsCopySpecificVolume(instance.type) || IsCopySpecificVolume(g4VolumeType)) {
    return instance.type == g4VolumeType && instance.copyNo == g4CopyNo;
  }

  return true;
}

std::shared_ptr<AdePTTransport> GetSharedAdePTTransport(
    const AdePTTransportConfig &transportConfig, std::unique_ptr<adept::transport::AdePTG4HepEmState> adeptG4HepEmState,
    std::unique_ptr<adeptint::VolAuxData[]> auxData, const adeptint::WDTHostPacked &wdtPacked,
    const std::vector<float> &uniformFieldValues)
{
  auto &transport = SharedAdePTTransportStorage();
  // weak_ptr::lock() promotes the stored weak reference to a shared_ptr if the
  // shared transport is still alive. This is not a mutex lock.
  if (auto existing = transport.lock()) {
    return existing;
  }

  // Create the shared AdePT transport engine on the first worker thread. At
  // this point all required host-side inputs have already been prepared, so the
  // transport constructor can perform the one-time device initialization.
  auto created = std::make_shared<AdePTTransport>(transportConfig, std::move(adeptG4HepEmState), std::move(auxData),
                                                  wdtPacked, uniformFieldValues);
  transport    = created;
  return created;
}

std::shared_ptr<AdePTTransport> GetSharedAdePTTransport()
{
  // weak_ptr::lock() promotes the weak reference held in static storage. The
  // actual ownership remains with the AdePTTrackingManager instances.
  auto transport = SharedAdePTTransportStorage().lock();
  if (!transport) {
    throw std::runtime_error("Shared AdePT transport is not available.");
  }
  return transport;
}

// Whether a step that hands its track back to Geant4 can skip the Geant4 step reconstruction: no G4Step is rebuilt and
// no SD or user action is called; the G4Track is made from the step end point and pushed to the stack
// (AdePTGeant4Integration::ReturnDeferredTrack, DeferredStepType::ReturnTrack).
bool CanSkipStepReconstruction(const GPUStep &step, unsigned int blockSize, bool doUserSteppingAction,
                               bool returnAllSteps)
{
  // A finish-on-CPU record is a zero-length handoff without energy deposit (RecordFinishOnCPU), not a step of the
  // track, so there is nothing to pass to SD or user stepping actions even when they are called.
  if (step.fStepLimProcessId == kAdePTFinishOnCPUProcess) {
    return blockSize == 1 && step.fTotalEnergyDeposit == 0.;
  }

  if (doUserSteppingAction || returnAllSteps) return false;
  if (step.fParticleType != ParticleType::Gamma) return false;
  if (step.fStepLimProcessId != kAdePTOutOfGPURegionProcess && step.fStepLimProcessId != kAdePTFinishOnCPUProcess) {
    return false;
  }
  // Skipping the Geant4 step reconstruction hands back only the track, so it requires a
  // secondary-free, zero-deposit GPUStep.
  if (blockSize != 1) return false;
  if (step.fTotalEnergyDeposit != 0.) return false;
  return true;
}

} // namespace

//....oooOO0OOooo........oooOO0OOooo........oooOO0OOooo........oooOO0OOooo......

AdePTTrackingManager::AdePTTrackingManager(AdePTConfiguration *config, int verbosity)
    : fHepEmTrackingManager(std::make_unique<G4HepEmTrackingManagerSpecialized>()), fAdePTConfiguration(config),
      fVerbosity(verbosity)
{
  fGeant4Integration.SetHepEmTrackingManager(fHepEmTrackingManager.get());
}

//....oooOO0OOooo........oooOO0OOooo........oooOO0OOooo........oooOO0OOooo......

AdePTTrackingManager::~AdePTTrackingManager()
{
#ifdef ADEPT_ENABLE_POWER_METER
  // NOTE: Prior to Geant4 11.3 the destructor for the specialized tracking managers was not
  // called. In this case the loop will not be stopped and we will get an error at the end of
  // the run. This should not cause a memory leak however as terminate will be called on the thread
  if (fPowerMeterRunning) power_meter::stop_monitoring_loop();
#endif
}

void AdePTTrackingManager::InitializeSharedAdePTTransport()
{
#ifdef ADEPT_USE_EXT_BFIELD
  std::cout << "Reading in covfie file for magnetic field: " << fAdePTConfiguration->GetCovfieBfieldFile() << std::endl;
  if (fAdePTConfiguration->GetCovfieBfieldFile() == "") {
    // The GPU field comes only from the covfie file: without it, GPU tracks would ignore the Geant4 field
    if (G4TransportationManager::GetTransportationManager()->GetFieldManager()->GetDetectorField() != nullptr) {
      G4Exception("AdePTTrackingManager::InitializeSharedAdePTTransport", "AdePTField", FatalException,
                  "Geant4 has a magnetic field but the GPU has none: this build (ADEPT_USE_EXT_BFIELD=ON) needs "
                  "/adept/setCovfieBfieldFile");
    }
    std::cout << "No magnetic field file provided!" << std::endl;
  }
#endif
  fAdePTConfiguration->LockTransportInitializationOptions();

  const auto uniformFieldValues = fGeant4Integration.GetUniformField();
  auto adeptG4HepEmState = std::make_unique<adept::transport::AdePTG4HepEmState>(fHepEmTrackingManager->GetConfig());

  // Check VecGeom geometry matches Geant4 before deriving any geometry metadata for transport.
  AdePTGeometryBridge::CheckGeometry(adeptG4HepEmState->GetData());

  // Initialize auxiliary per-LV data and collect the raw WDT metadata on the Geant4 side.
  auto auxData = std::make_unique<adeptint::VolAuxData[]>(vecgeom::GeoManager::Instance().GetRegisteredVolumesCount());
  adeptint::WDTHostRaw wdtRaw;
  AdePTGeometryBridge::InitVolAuxData(auxData.get(), adeptG4HepEmState->GetData(), fHepEmTrackingManager.get(),
                                      fGPURegions, fAdePTConfiguration->GetCMSSteppingActionConfig(),
                                      fAdePTConfiguration->GetATLASSteppingActionConfig(), wdtRaw);
  adeptint::WDTHostPacked wdtPacked = AdePTGeometryBridge::PackWDT(wdtRaw);
  auto transportConfig              = MakeAdePTTransportConfig(*fAdePTConfiguration);

  fAdeptTransport = GetSharedAdePTTransport(transportConfig, std::move(adeptG4HepEmState), std::move(auxData),
                                            wdtPacked, uniformFieldValues);
}

void AdePTTrackingManager::InitializeGPURegions()
{
  if (fGPURegionsInitialized) return;

  const auto &gpuRegionNames = *fAdePTConfiguration->GetGPURegionNames();
  const auto &cpuRegionNames = *fAdePTConfiguration->GetCPURegionNames();
  if (!fAdePTConfiguration->GetTrackInAllRegions()) {
    // Only regions added with addGPURegion are handled by AdePT.
    for (const std::string &regionName : gpuRegionNames) {
      G4Region *region = G4RegionStore::GetInstance()->GetRegion(regionName);
      if (!region) {
        G4Exception("AdePTTrackingManager", "Invalid parameter", FatalErrorInArgument,
                    ("Region given to /adept/addGPURegion: " + regionName + " not found\n").c_str());
      }

      for (const std::string &cpuRegionName : cpuRegionNames) {
        if (regionName == cpuRegionName) {
          G4Exception("AdePTTrackingManager", "Conflicting region assignment", FatalErrorInArgument,
                      ("Region '" + regionName + "' is defined in both /adept/addGPURegion and /adept/removeGPURegion")
                          .c_str());
        }
      }

      G4cout << "AdePTTrackingManager: Marking " << regionName << " as a GPU Region" << G4endl;
      fGPURegions.insert(region);
    }
  } else {
    // Start with all regions, then remove the exclusions below.
    for (G4Region *region : *G4RegionStore::GetInstance()) {
      if (region) fGPURegions.insert(region);
    }

    for (const std::string &cpuRegionName : cpuRegionNames) {
      G4Region *region = G4RegionStore::GetInstance()->GetRegion(cpuRegionName);
      if (!region) {
        G4Exception("AdePTTrackingManager", "Invalid parameter", FatalErrorInArgument,
                    ("Region given to /adept/removeGPURegion: " + cpuRegionName + " not found\n").c_str());
      }

      G4cout << "AdePTTrackingManager: Removing " << cpuRegionName << " from GPU Regions" << G4endl;
      fGPURegions.erase(region);
    }
  }

  fHepEmTrackingManager->SetGPURegions(fGPURegions);
  fGPURegionsInitialized = true;
}

void AdePTTrackingManager::InitializeAdePT()
{
  auto tid = G4Threading::G4GetThreadId();

  // Master thread must not initialize AdePT as the number of G4 worker threads may not yet be known in applications.
  // Also sensitive detectors are attached per worker thread and may be missed on the master.
  // In sequential mode, the tid is -2 in most builds, but some sequential Geant4 builds return MASTER_ID (-1).
  // G4MTRunManager::GetMasterRunManager() cannot be used to detect an MT master: applications like CMSSW
  // drive a G4MTRunManagerKernel directly without ever creating a G4MTRunManager. IsMultithreadedApplication()
  // is set by the G4MTRunManagerKernel constructor and therefore covers both cases.
  if (tid == G4Threading::MASTER_ID && G4Threading::IsMultithreadedApplication()) return;

  // a condition variable and a mutex is used for the initialization:
  // The first G4 worker that reaches the initialization, needs to initialize AdePT.
  // At the same time, all other G4 workers must wait for the common initialization to be finished, before they are
  // allowed to continue
  static std::once_flag onceFlag;
  static std::mutex initMutex;
  static std::condition_variable initCV;
  static bool commonInitDone = false;

  // Global initialization: only done once by the first worker thread. This
  // first worker closes the geometry, prepares the shared host-side inputs,
  // and creates the shared transport, which performs the one-time device init.
  std::call_once(onceFlag, [&]() {
    // No exception may leave this lambda. If one does, std::call_once leaves onceFlag unset and the next worker runs
    // the whole initialization again, and the second G4VG conversion crashes. Geant4 worker tasks may also discard the
    // exception without printing it. A failure here, e.g. a GPU allocation that does not fit, is a fatal configuration
    // error, so report it and abort. This must not go through G4Exception: some frameworks (e.g. CMSSW) install an
    // exception handler that throws for fatal G4Exceptions.
    try {
      // get number of threads from config, if available
      if (fNumThreads <= 0) {
        auto nThreads = fAdePTConfiguration->GetNumThreads();
        if (nThreads > 0) fNumThreads = nThreads;
      }

      // otherwise, try to get the threads frm the G4RunManager
      if (fNumThreads <= 0) {
        if (G4MTRunManager::GetMasterRunManager()) {
          fNumThreads = G4MTRunManager::GetMasterRunManager()->GetNumberOfThreads();
        } else {
          throw std::runtime_error(
              "Number of G4 workers is neither passed via the AdeptConfig nor is the G4MasterRunManager available");
        }
      }

      std::cout << " NUM OF THREADS ACCORDING TO G4: " << fNumThreads << std::endl;
      fAdePTConfiguration->SetNumThreads(fNumThreads);

      // Build the GPU region set before creating the volume metadata.
      InitializeGPURegions();

      // Load the VecGeom world using G4VG if we don't have a GDML file, VGDML otherwise
      if (fAdePTConfiguration->GetVecGeomGDML().empty()) {
        auto *tman  = G4TransportationManager::GetTransportationManager();
        auto *world = tman->GetNavigatorForTracking()->GetWorldVolume();
        std::cout << "Loading geometry via G4VG\n";
        AdePTGeometryBridge::CreateVecGeomWorld(world);
      } else {
#ifdef VECGEOM_GDML_SUPPORT
        std::cout << "Loading geometry via VGDML\n";
        AdePTGeometryBridge::CreateVecGeomWorld(fAdePTConfiguration->GetVecGeomGDML());
#endif
      }

      InitializeSharedAdePTTransport();

      // common init done, can notify other workers to proceed their initialization
      {
        std::lock_guard<std::mutex> lock(initMutex);
        commonInitDone = true;
      }
      initCV.notify_all();
    } catch (const std::exception &e) {
      std::cerr << "\nAdePTTrackingManager: AdePT initialization failed: " << e.what() << "\nAborting." << std::endl;
      std::abort();
    } catch (...) {
      std::cerr << "\nAdePTTrackingManager: AdePT initialization failed with an unknown exception.\nAborting."
                << std::endl;
      std::abort();
    }
  });

  // All other G4 worker threads must wait for common init to complete
  {
    std::unique_lock<std::mutex> lock(initMutex);
    initCV.wait(lock, [&] { return commonInitDone; });
  }

  // Set the fNumThreads in case it was retrieved from G4RunManager
  // Now the fNumThreads is known and all workers can initialize
  fAdePTConfiguration->SetNumThreads(fNumThreads);

  // The shared AdePT transport was already created and device-initialized by
  // the first worker. The remaining workers only retrieve the shared pointer.
  fAdeptTransport = GetSharedAdePTTransport();

  // Populate this worker's set from the configured region names.
  InitializeGPURegions();
  fHepEmTrackingManager->ResetFinishEventOnCPUSize(fNumThreads);

  fSpeedOfLight = fAdePTConfiguration->GetSpeedOfLight();

  // Any region configuration: a run without CPU regions reports that no handoff was checked.
  if (fAdePTConfiguration->GetValidateHandoff()) fGeant4Integration.EnableHandoffValidation();
  fGeant4Integration.SetUserTrackInformationFactory(fAdePTConfiguration->GetUserTrackInformationFactory());

  // Unless every track returns its first and last step, tracks without HostTrackData exist. Their replays need the
  // Geant4 IDs of parents whose HostTrackData may already be removed.
  fGeant4Integration.GetHostTrackDataMapper().setTracksWithoutHostData(
      !(fAdePTConfiguration->GetReturnFirstAndLastStep() || fAdePTConfiguration->GetReturnAllSteps()));

  fAdePTInitialized = true;

#ifdef ADEPT_ENABLE_POWER_METER
  // Start measuring power consumption from here
  static std::once_flag onceFlagPower;
  std::call_once(onceFlagPower, [&]() {
    fPowerMeterRunning = true;
    try {
      // Start measuring consumption from this point
      power_meter::launch_monitoring_loop(1000);
    } catch (const std::exception &ex) {
      fPowerMeterRunning = false;
      std::cerr << "\033[31m" << ex.what() << "\033[0m" << std::endl;
      printf("\033[31m ERROR: Power meter could not be initialized, consumption will not be recorded for this run "
             "\033[0m\n");
    }
  });
#endif
}

//....oooOO0OOooo........oooOO0OOooo........oooOO0OOooo........oooOO0OOooo......

void AdePTTrackingManager::BuildPhysicsTable(const G4ParticleDefinition &part)
{

  // Build PhysicsTable for G4HepEm
  // Note: the G4HepEm physics table must be build first, such that the Woodcock tracking helper
  // is initialized when AdePT gets its data from there
  fHepEmTrackingManager->BuildPhysicsTable(part);

  if (!fAdePTInitialized) {
    InitializeAdePT();
  }

  // For tracking on GPU by AdePT
}

//....oooOO0OOooo........oooOO0OOooo........oooOO0OOooo........oooOO0OOooo......

void AdePTTrackingManager::PreparePhysicsTable(const G4ParticleDefinition &part)
{
  // Prepare PhysicsTable for G4HepEm
  fHepEmTrackingManager->PreparePhysicsTable(part);

  // For tracking on GPU by AdePT
}

//....oooOO0OOooo........oooOO0OOooo........oooOO0OOooo........oooOO0OOooo......

void AdePTTrackingManager::HandOverOneTrack(G4Track *aTrack)
{
  // Reject trajectory storage before G4HepEm can pick up a trajectory left over from another track.
  AdePTGeant4Integration::RejectTrajectoryStorage("AdePTTrackingManager::HandOverOneTrack");

  if (fGPURegions.empty()) {
    // if no GPU regions, hand over directly to G4HepEmTrackingManager
    fHepEmTrackingManager->HandOverOneTrack(aTrack);
    if (aTrack->GetTrackStatus() != fStopAndKill) {
      throw std::logic_error(
          "Error: Although there is no GPU region, the G4HepEmTrackingManager did not finish tracking.");
    }
    delete aTrack;
    return;
  }
  ProcessTrack(aTrack);
}

void AdePTTrackingManager::FlushEvent()
{
  if (fVerbosity > 1)
    G4cout << "No more particles on the stack, triggering shower to flush the AdePT buffer." << G4endl;

  auto threadId = adept_integration::GetThreadId();
  auto eventId  = G4EventManager::GetEventManager()->GetConstCurrentEvent()->GetEventID();

  if (fAdePTConfiguration->GetDirectHandoff()) {
    FlushEventWithDirectHandoff(threadId, eventId);
    return;
  }

  // AdePTTrackingManager requests the flush while AdePTTransport still
  // owns the underlying state machine and buffer lifetime.
  fAdeptTransport->RequestFlush(threadId);
  fTracksOffloadedSinceFlushRequest = false;
  while (!fAdeptTransport->AreReturnedStepsFlushed(threadId)) {
    fAdeptTransport->WaitForFlushProgress();
    ProcessReturnedGPUSteps(threadId, eventId);
  }

  // Transport stops at StepsFlushed once the last returned step batches are
  // available on the host. Drain once more here so the final batches are not
  // skipped just because the worker observed that host-visible terminal state.
  ProcessReturnedGPUSteps(threadId, eventId);

  auto deferredSteps                = fGeant4Integration.TakeDeferredSteps();
  const bool callUserSteppingAction = CallUserSteppingAction(*fAdePTConfiguration);
  const bool callUserTrackingAction = CallUserTrackingAction(*fAdePTConfiguration);
  const bool returnAllSteps         = fAdePTConfiguration->GetReturnAllSteps();
  const bool globalHostData         = fAdePTConfiguration->GetReturnFirstAndLastStep() || returnAllSteps;

  std::sort(deferredSteps.steps.begin(), deferredSteps.steps.end(),
            [&deferredSteps](const AdePTGeant4Integration::DeferredStep &lhs,
                             const AdePTGeant4Integration::DeferredStep &rhs) {
              return deferredSteps.gpuSteps[lhs.firstGPUStep] < deferredSteps.gpuSteps[rhs.firstGPUStep];
            });

  for (const auto &deferredStep : deferredSteps.steps) {
    std::span<const GPUStep> gpuSteps(deferredSteps.gpuSteps.data() + deferredStep.firstGPUStep,
                                      deferredStep.numGPUSteps);
    const bool useHostData          = globalHostData || gpuSteps.front().fHasHostData;
    const bool doUserSteppingAction = callUserSteppingAction && useHostData;
    const bool doUserTrackingAction = callUserTrackingAction && useHostData;
    if (deferredStep.type == AdePTGeant4Integration::DeferredStepType::ReturnTrack) {
      fGeant4Integration.ReturnDeferredTrack(gpuSteps, useHostData);
    } else {
      fGeant4Integration.ProcessGPUStep(gpuSteps, doUserSteppingAction, doUserTrackingAction, useHostData);
    }
  }
  fAdeptTransport->MarkHostFlushed(threadId);
}

void AdePTTrackingManager::FlushEventWithDirectHandoff(int threadId, int eventId)
{
  static std::once_flag onceFlagDirectHandoff;
  std::call_once(onceFlagDirectHandoff, [] {
    G4cout << "AdePT: /adept/directHandoff is on: tracks returned by the GPU are handed back to Geant4 as they arrive. "
              "Results are not reproducible from run to run."
           << G4endl;
  });

  // Go back to Geant4 as soon as a returned e-/e+/gamma is on the urgent stack. Geant4 hands it to this tracking
  // manager in its next pass and therefore calls FlushEvent again, so the event cannot end while the GPU still holds
  // some of its tracks. Other returned tracks (secondaries of nuclear interactions done on the host) do not guarantee
  // that, so they wait on the stack until a returned e-/e+/gamma arrives or the flush completes.
  const auto urgentReturnedBefore = fGeant4Integration.GetNumUrgentReturnedTracks();
  const auto returnToGeant4       = [&] {
    if (fGeant4Integration.GetNumUrgentReturnedTracks() == urgentReturnedBefore) return false;
    if (fAdePTConfiguration->GetVerbosity() >= 2) {
      G4cout << "AdePTTrackingManager: returning to Geant4 with tracks handed back during the flush of event "
             << eventId << G4endl;
    }
    return true;
  };

  ProcessReturnedGPUSteps(threadId, eventId);
  if (returnToGeant4()) return;

  // A flush requested by an earlier call in this event stays valid while this worker has not offloaded new tracks
  // since. Offloading a track resets the event state to NewTracksFromG4 (AdePTTransport::AddTrack), so the flush has to
  // be requested again.
  if (fTracksOffloadedSinceFlushRequest) {
    fAdeptTransport->RequestFlush(threadId);
    fTracksOffloadedSinceFlushRequest = false;
  }
  while (!fAdeptTransport->AreReturnedStepsFlushed(threadId)) {
    fAdeptTransport->WaitForFlushProgress();
    ProcessReturnedGPUSteps(threadId, eventId);
    if (returnToGeant4()) return;
  }

  // Final drain, as in the reproducible mode: tracks returned here are tracked by Geant4 after this call, and if they
  // offload new tracks, Geant4 calls FlushEvent again.
  ProcessReturnedGPUSteps(threadId, eventId);
  fAdeptTransport->MarkHostFlushed(threadId);
}

void AdePTTrackingManager::ProcessReturnedGPUSteps(int threadId, int eventId)
{
  const bool callUserSteppingAction = CallUserSteppingAction(*fAdePTConfiguration);
  const bool callUserTrackingAction = CallUserTrackingAction(*fAdePTConfiguration);
  const bool returnAllSteps         = fAdePTConfiguration->GetReturnAllSteps();
  const bool globalHostData         = fAdePTConfiguration->GetReturnFirstAndLastStep() || returnAllSteps;
  const bool directHandoff          = fAdePTConfiguration->GetDirectHandoff();

  // Transport owns the step-batch lifetime and calls this lambda once
  // for each currently available returned batch. This lambda provides the
  // Geant4-side step reconstruction for the current worker and event.
  fAdeptTransport->HandleGPUStepBatchesWith(threadId, eventId, [&](std::span<const GPUStep> gpuSteps) {
    // The batch contains a flat sequence of parent-step records followed by
    // their secondaries:
    // [parent1][secondary1_1][secondary1_2][parent2][parent3][secondary3_1]
    //
    // `AdePTGeant4Integration::ProcessGPUStep` expects exactly one parent step
    // together with all secondaries created in that step, so this loop re-groups
    // the flat batch into those per-parent subspans.
    //
    // For each parent record, `fNumSecondaries` tells us how many subsequent
    // entries belong to the same step. Therefore the iterator advances by
    // 1 + fNumSecondaries each time.
    for (auto it = gpuSteps.begin(); it != gpuSteps.end();) {
      // important sanity check: thread should only process its own GPU steps and
      // only from the current event
      if (it->threadId != threadId)
        std::cerr << "\033[1;31mError, threadId doesn't match it->threadId " << it->threadId << " threadId " << threadId
                  << "\033[0m" << std::endl;
      if (it->fEventId != eventId) {
        std::cerr << "\033[1;31mError, eventId doesn't match it->fEventId " << it->fEventId << " eventId " << eventId
                  << " num GPU steps to be processed " << gpuSteps.size() << " trackID " << it->fTrackID << " parentID "
                  << it->fParentID << " StepNumber " << it->fStepCounter << " ptype "
                  << static_cast<short>(it->fParticleType) << " stepLimit / creator process " << it->fStepLimProcessId
                  << "\033[0m" << std::endl;
      }
      auto blockSize                  = 1 + it->fNumSecondaries;
      const bool useHostData          = globalHostData || it->fHasHostData;
      const bool doUserSteppingAction = callUserSteppingAction && useHostData;
      const bool doUserTrackingAction = callUserTrackingAction && useHostData;
      const bool isDeferredStep =
          ((it->fParticleType == ParticleType::Gamma || it->fParticleType == ParticleType::Electron ||
            it->fParticleType == ParticleType::Positron) &&
           it->fStepLimProcessId == 3) ||
          it->fStepLimProcessId == kAdePTOutOfGPURegionProcess || it->fStepLimProcessId == kAdePTFinishOnCPUProcess;
      if (isDeferredStep) {
        // The last GPU step of a track that Geant4 takes over (left the GPU regions, finished on the CPU) or whose
        // interaction the host performs (gamma- or lepton-nuclear). Such a step is handled in one of two ways:
        // - ReturnTrack (AdePTGeant4Integration::ReturnDeferredTrack): a gamma leaving the GPU regions or a track
        //   finished on the CPU, without energy deposit or secondaries and with no user stepping action to call.
        //   No G4Step is rebuilt: the G4Track is made from the step end point and pushed to the stack.
        // - ReplayStep (AdePTGeant4Integration::ProcessGPUStep): all other cases. The G4Step is rebuilt, SD and user
        //   actions are called, the host performs a nuclear interaction and stacks its secondaries, and the track
        //   (unless it ended, as in gamma-nuclear) is pushed to the stack.
        // By default the step is queued with its type, and FlushEvent makes the same calls in a fixed order once the
        // GPU has finished the event. With direct handoff, the calls are made here, in arrival order.
        const std::span<const GPUStep> deferredStep(&*it, blockSize);
        const auto type = CanSkipStepReconstruction(*it, blockSize, doUserSteppingAction, returnAllSteps)
                              ? AdePTGeant4Integration::DeferredStepType::ReturnTrack
                              : AdePTGeant4Integration::DeferredStepType::ReplayStep;
        if (!directHandoff) {
          fGeant4Integration.QueueDeferredStep(deferredStep, type);
        } else if (type == AdePTGeant4Integration::DeferredStepType::ReturnTrack) {
          fGeant4Integration.ReturnDeferredTrack(deferredStep, useHostData);
        } else {
          fGeant4Integration.ProcessGPUStep(deferredStep, doUserSteppingAction, doUserTrackingAction, useHostData);
        }
      } else {
        fGeant4Integration.ProcessGPUStep(std::span<const GPUStep>(&*it, blockSize), doUserSteppingAction,
                                          doUserTrackingAction, useHostData);
      }
      it += blockSize;
    }
  });
}

void AdePTTrackingManager::ProcessTrack(G4Track *aTrack)
{
  G4EventManager *eventManager       = G4EventManager::GetEventManager();
  G4TrackingManager *trackManager    = eventManager->GetTrackingManager();
  G4SteppingManager *steppingManager = trackManager->GetSteppingManager();
  const bool callUserTrackingAction  = CallUserTrackingAction(*fAdePTConfiguration);
  const bool globalHostData =
      fAdePTConfiguration->GetReturnFirstAndLastStep() || fAdePTConfiguration->GetReturnAllSteps();

  const auto eventID = eventManager->GetConstCurrentEvent()->GetEventID();

  // Check for GPU steps, to alleviate pressure on the GPU step buffer
  G4int threadId = adept_integration::GetThreadId();
  ProcessReturnedGPUSteps(threadId, eventID);
  auto &trackMapper = fGeant4Integration.GetHostTrackDataMapper();

  if (fCurrentEventID != eventID) trackMapper.beginEvent(eventID);

  // new event detected, reset
  if (fHepEmTrackingManager->GetFinishEventOnCPU(threadId) >= 0 &&
      fHepEmTrackingManager->GetFinishEventOnCPU(threadId) != eventID) {
    fHepEmTrackingManager->SetFinishEventOnCPU(threadId, -1);
  }

  // First particle to be finished on CPU detected, so finish the full event on CPU.
  if (fHepEmTrackingManager->GetFinishEventOnCPU(threadId) < 0 && aTrack->GetTrackStatus() == fStopButAlive) {
    fHepEmTrackingManager->SetFinishEventOnCPU(threadId, eventID);
    if (fAdePTConfiguration->GetVerbosity() >= 2) {
      std::cout << "AdePTTrackingManager: particles are finished on CPU for event " << eventID << std::endl;
    }
  }
  // Reset the status that was used to identify the FinishOnCPU being triggered before handing the track to G4HepEm.
  if (aTrack->GetTrackStatus() == fStopButAlive) aTrack->SetTrackStatus(fAlive);

  // If this is the first step, set touchable and next touchable via SetInitialStep
  // All other tracks should have a current and next touchable being set
  if (aTrack->GetCurrentStepNumber() == 0) {
    steppingManager->SetInitialStep(aTrack);
  }

  // Track the particle Step-by-Step while it is alive
  while ((aTrack->GetTrackStatus() == fAlive) || (aTrack->GetTrackStatus() == fStopButAlive)) {
    G4Region const *region = aTrack->GetNextVolume()->GetLogicalVolume()->GetRegion();

    // Check if the particle is in a GPU region
    const bool isGPURegion = fGPURegions.find(region) != fGPURegions.end();

    if (isGPURegion && (fHepEmTrackingManager->GetFinishEventOnCPU(threadId) < 0)) {

      // Speed of light: kill all e-+/gamma immediately
      if (fSpeedOfLight) {
        delete aTrack;
        return;
      }

      // If the track is in a GPU region, hand it over to AdePT
      auto pdg = aTrack->GetParticleDefinition()->GetPDGEncoding();

      // Get GPU ID: either it already exists, then the previously used GPU id is given back to the G4 id, or a new one
      // is created (by casting the int G4 id into a uint64 GPU id) Then, the existing hostTrackData is returned or a
      // new one is created in case it either never existed or was retired after the track left the GPU region
      uint64_t gpuTrackID;
      HostTrackData dummy; // default constructed dummy if no advanced information is available
      bool useHostData = globalHostData;
#if defined(ADEPT_STEPACTION_TYPE) && (ADEPT_STEPACTION_TYPE == 3)
      // In ATLAS, the G4VUserTrackInfo is already attached when tracks are given to AdePT:
      // primaries by AthenaStackingAction, and secondaries during the SteppingAction of their parents,
      // in the step where the secondary was created. Thus, whether the hostTrackData is needed (to store the
      // G4VUserTrackInfo) is determined by whether the UserTrackInfo is already attached.
      // A track handed back without HostTrackData keeps its Geant4 ID (HostTrackDataMapper::getG4Ids) and gets its
      // GPU id back below, so user information attached on the CPU can be kept in new HostTrackData. The ID check
      // guards against tracks that carry no ID.
      useHostData = useHostData || (aTrack->GetTrackID() > 0 && aTrack->GetUserInformation() != nullptr);
#endif
      bool entryExists = trackMapper.getGPUId(aTrack->GetTrackID(), gpuTrackID);
      HostTrackData &hostTrackData =
          useHostData ? trackMapper.activateForGPU(gpuTrackID, aTrack->GetTrackID(), entryExists) : dummy;

      // Fill HostTrackData if being used.
      if (useHostData) {
        // set pointers and G4 parent id
        hostTrackData.primary        = aTrack->GetDynamicParticle()->GetPrimaryParticle();
        hostTrackData.creatorProcess = const_cast<G4VProcess *>(aTrack->GetCreatorProcess());
        hostTrackData.g4parentid     = aTrack->GetParentID();

        // Set the vertex information
        if (aTrack->GetCurrentStepNumber() == 0) {
          // If it's the first step of the track these values are not set
          hostTrackData.vertexPosition          = aTrack->GetPosition();
          hostTrackData.vertexMomentumDirection = aTrack->GetMomentumDirection();
          hostTrackData.vertexKineticEnergy     = aTrack->GetKineticEnergy();
          hostTrackData.logicalVolumeAtVertex   = aTrack->GetTouchableHandle()->GetVolume()->GetLogicalVolume();
        } else {
          hostTrackData.vertexPosition          = aTrack->GetVertexPosition();
          hostTrackData.vertexMomentumDirection = aTrack->GetVertexMomentumDirection();
          hostTrackData.vertexKineticEnergy     = aTrack->GetVertexKineticEnergy();
          hostTrackData.logicalVolumeAtVertex   = const_cast<G4LogicalVolume *>(aTrack->GetLogicalVolumeAtVertex());
        }

        // For an initializing step, call PreUserTrackingAction
        if (aTrack->GetCurrentStepNumber() == 0) {
          if (callUserTrackingAction) {
            auto *userTrackingAction = eventManager->GetUserTrackingAction();
            if (userTrackingAction) {

              // PreUserTrackingAction may attach or replace the user information; store the final pointer below.
              // Already-attached information is preserved if the action leaves it unchanged.
              userTrackingAction->PreUserTrackingAction(aTrack);
            }
          }
          hostTrackData.userTrackInfo = aTrack->GetUserInformation();
        } else {
          // For non-initializing steps, just preserve user information if it is present.
          hostTrackData.userTrackInfo = aTrack->GetUserInformation();
        }
      }

      // The PreUserTrackingAction of this track, called above or by G4HepEm, may have enabled trajectory storage, which
      // is fundamentally incompatible with parallel transport on the GPU.
      AdePTGeant4Integration::RejectTrajectoryStorage("AdePTTrackingManager::ProcessTrack");

      uint64_t gpuParentID;
      trackMapper.getGPUId(aTrack->GetParentID(), gpuParentID);

      auto particlePosition     = aTrack->GetPosition();
      auto particleDirection    = aTrack->GetMomentumDirection();
      G4double energy           = aTrack->GetKineticEnergy();
      G4double globalTime       = aTrack->GetGlobalTime();
      G4double localTime        = aTrack->GetLocalTime();
      G4double properTime       = aTrack->GetProperTime();
      G4double weight           = aTrack->GetWeight();
      unsigned short stepNumber = static_cast<unsigned short>(aTrack->GetCurrentStepNumber());
      const auto applicability  = fAdePTConfiguration->GetCMSSteppingActionConfig().gammaRussianRouletteApplicability;
      const bool gammaRussianRouletteApplicable = applicability == nullptr || applicability(*aTrack);

      if (fCurrentEventID != eventID) {
        // Do this to reproducibly seed the AdePT random numbers:
        fCurrentEventID = eventID;
        fTrackCounter   = 0;
      }

      // Get VecGeom Navigation state from G4History
      vecgeom::NavigationState converted = GetVecGeomFromG4State(*aTrack);

#ifdef ADEPT_USE_ORIGINNAVSTATE
      // The VecGeom NavState is stored in the hostTrackData; in principle, the G4TouchableHandle could also be stored
      // directly, but it has proven to be very expensive to create new G4TouchableHandle objects for each track in the
      // HostTrackData. Instead, it was much cheaper to just store the vecgeom::NavState and create the
      // G4TouchableHandle only when the track is returned from the GPU
      if (useHostData) {
        if (aTrack->GetParentID() == 0 && aTrack->GetCurrentStepNumber() == 0) {
          // For the first step of primary tracks, the origin touchable handle is not set,
          // so we need to use the track's current position
          // If the vertex is not in a GPU region, the origin touchable handle will be set by the HepEmTrackingManager
          hostTrackData.originNavState = converted;
        } else {
          // For secondary tracks, the origin touchable handle is set when they are stacked
          vecgeom::NavigationState convertedOrigin =
              GetVecGeomFromG4State(*aTrack, aTrack->GetOriginTouchableHandle()->GetHistory());
          hostTrackData.originNavState = convertedOrigin;
        }
      }
#endif

      fAdeptTransport->AddTrack(pdg, gpuTrackID, gpuParentID, energy, particlePosition[0], particlePosition[1],
                                particlePosition[2], particleDirection[0], particleDirection[1], particleDirection[2],
                                globalTime, localTime, properTime, weight, stepNumber, threadId, eventID,
                                std::move(converted), useHostData, gammaRussianRouletteApplicable);
      fTracksOffloadedSinceFlushRequest = true;

      fTrackCounter++; // increment the track counter for AdePT

      // The track dies from the point of view of Geant4
      aTrack->SetTrackStatus(fStopAndKill);

      // After the track has been offloaded to the GPU, it can be deleted on the CPU.
      // If host data is used, HostTrackData now owns the TrackUserInfo data.
      // To avoid deletion of the TrackUserInfo data when the track is deleted, the pointer must be reset.
      // Then, the underlying data is either deleted via hostTrackData.removeTrack in case the track is finished on GPU,
      // or the ownership is transferred back to G4, when the track is given back to the CPU.
      if (useHostData) aTrack->SetUserInformation(nullptr);

    } else { // If the particle is not in a GPU region, track it on CPU
             // Track the particle step by step until it dies or enters a GPU region in the (specialized)
             // G4HepEmTrackingManager
      fHepEmTrackingManager->HandOverOneTrack(aTrack);
    }
  }

  // delete track after finishing offloading to AdePT or finished tracking in G4HepEmTrackingManager
  delete aTrack;
}

const vecgeom::NavigationState AdePTTrackingManager::GetVecGeomFromG4State(
    const G4NavigationHistory &aG4NavigationHistory)
{

  // get history and depth from track
  auto aG4HistoryDepth = aG4NavigationHistory.GetDepth();

  // Initialize the NavState to be filled and push the world to it
  vecgeom::NavigationState aNavState;
  auto current_volume = vecgeom::GeoManager::Instance().GetWorld();
  aNavState.Push(current_volume);

  // we pushed already the world, so we can start at level 1
  for (unsigned int level = 1; level <= aG4HistoryDepth; ++level) {

    // Get current G4 volume and its copy identity in the Geant4 navigation history.
    const G4VPhysicalVolume *g4Volume = aG4NavigationHistory.GetVolume(level);
    const auto g4VolumeType           = aG4NavigationHistory.GetVolumeType(level);
    const auto g4CopyNo               = aG4NavigationHistory.GetReplicaNo(level);

    // The parent-aware inverse map must identify exactly one child for this history level.
    auto const *matchingVolume =
        AdePTGeometryBridge::FindVecGeomPlacement(current_volume->GetLogicalVolume(), g4Volume, g4VolumeType, g4CopyNo);
    if (matchingVolume == nullptr || !MatchesG4HistoryLevel(matchingVolume, g4Volume, g4VolumeType, g4CopyNo)) {
      throw std::runtime_error("Fatal: G4 To VecGeom Geometry matching failed: G4 Volume name " +
                               std::string(g4Volume->GetLogicalVolume()->GetName()) + " with copy number " +
                               std::to_string(g4CopyNo) + " was not found in VecGeom Parent volume " +
                               std::string(current_volume->GetLogicalVolume()->GetName()));
    }
    aNavState.Push(matchingVolume);
    current_volume = matchingVolume;
  }

  // Set boundary status
  aNavState.SetBoundaryState(false);

  return aNavState;
}

const vecgeom::NavigationState AdePTTrackingManager::GetVecGeomFromG4State(
    const G4Track &aG4Track, const G4NavigationHistory *aG4NavigationHistory)
{

  if (!aG4NavigationHistory) {
    aG4NavigationHistory = aG4Track.GetNextTouchableHandle()->GetHistory();
  }

  auto aNavState = GetVecGeomFromG4State(*aG4NavigationHistory);

  // Set boundary status based on the track
  if (aG4Track.GetStep() != nullptr) { // at initialization, the G4Step is not set yet, then we put OnBoundary to false
    if (aG4Track.GetStep()->GetPostStepPoint()->GetStepStatus() == fGeomBoundary) {
      aNavState.SetBoundaryState(true);
    } else {
      aNavState.SetBoundaryState(false);
    }
  } else {
    aNavState.SetBoundaryState(false);
  }

  return aNavState;
}
