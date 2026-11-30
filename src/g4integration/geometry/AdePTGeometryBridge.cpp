// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

#include <AdePT/AdePTBuildFlags.hh>
#include <AdePT/g4integration/geometry/AdePTGeometryBridge.hh>

#include <VecGeom/management/GeoManager.h>
#ifdef VECGEOM_GDML_SUPPORT
#include <VecGeom/gdml/Frontend.h>
#endif
#include <VecGeom/navigation/NavigationState.h>
#include <VecGeom/volumes/LogicalVolume.h>

#include <G4HepEmData.hh>
#include <G4Exception.hh>
#include <G4HepEmMatCutData.hh>
#include <G4LogicalVolume.hh>
#include <G4MaterialCutsCouple.hh>
#include <G4PVReplica.hh>
#include <G4RegionStore.hh>
#include <G4ReplicaNavigation.hh>
#include <G4SystemOfUnits.hh>
#include <G4TransportationManager.hh>
#include <G4VG.hh>
#include <G4VSensitiveDetector.hh>
#include <G4ios.hh>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

std::vector<AdePTGeometryBridge::MappedVolumeInstance> AdePTGeometryBridge::fGlobalVecGeomPvToG4Map;
std::vector<G4LogicalVolume const *> AdePTGeometryBridge::fGlobalVecGeomLvToG4Map;
std::vector<AdePTGeometryBridge::PlacementSlots> AdePTGeometryBridge::fGlobalG4PvToVecGeomSlots;
std::vector<vecgeom::VPlacedVolume const *> AdePTGeometryBridge::fGlobalG4ToVecGeomPlacements;
std::map<std::pair<std::size_t, std::size_t>, vecgeom::VPlacedVolume const *>
    AdePTGeometryBridge::fGlobalG4ToVecGeomExtraPlacements;

namespace {

/// Minimum component count for VecGeom's Boolean-to-MultiUnion conversion during geometry closure.
/// Eligible unions and left subtraction chains with at least this many components are converted;
/// 0 disables the conversion. Eight is VecGeom's measured starting threshold.
constexpr std::size_t kBooleanOptimizationThreshold = 8;

bool IsCopySpecificType(EVolume type)
{
  return type == kReplica || type == kParameterised;
}

std::size_t GetMultiplicity(G4VPhysicalVolume const *daughter)
{
  const auto multiplicity = daughter->GetMultiplicity();
  if (multiplicity < 1) {
    throw std::runtime_error("Fatal: geometry traversal: physical volume " + std::string(daughter->GetName()) +
                             " has invalid multiplicity");
  }
  return static_cast<std::size_t>(multiplicity);
}

bool HasCopySpecificPlacement(G4VPhysicalVolume const *daughter)
{
  return IsCopySpecificType(daughter->VolumeType());
}

AdePTGeometryBridge::MappedVolumeInstance MakeMappedVolumeInstance(G4VPhysicalVolume const *g4Volume,
                                                                   vecgeom::VPlacedVolume const *placedVolume)
{
  const auto type   = g4Volume->VolumeType();
  const auto copyNo = type == kNormal ? g4Volume->GetCopyNo() : placedVolume->GetCopyNo();
  return {g4Volume, type, copyNo};
}

struct DaughterInfo {
  G4VPhysicalVolume const *volume = nullptr;
  std::size_t multiplicity        = 0;
  bool copySpecificPlacement      = false;
};

// The visitor receives copySpecificPlacement=true when the Geant4 daughter is a
// replica or parameterised volume whose concrete copy transform/copy number is
// represented by the matched VecGeom placement.
template <typename Visitor>
void VisitDaughters(G4LogicalVolume const *g4_lvol, vecgeom::LogicalVolume const *vg_lvol, Visitor visit)
{
  auto const &vgDaughters    = vg_lvol->GetDaughters();
  const auto g4DaughterCount = static_cast<std::size_t>(g4_lvol->GetNoDaughters());

  std::vector<DaughterInfo> daughters;
  daughters.reserve(g4DaughterCount);

  std::size_t expandedDaughterCount = 0;
  for (std::size_t id = 0; id < g4DaughterCount; ++id) {
    auto const *g4Daughter  = g4_lvol->GetDaughter(id);
    const auto multiplicity = GetMultiplicity(g4Daughter);
    daughters.push_back(DaughterInfo{g4Daughter, multiplicity, HasCopySpecificPlacement(g4Daughter)});
    expandedDaughterCount += multiplicity;
  }

  if (vgDaughters.size() != expandedDaughterCount) {
    throw std::runtime_error("Fatal: geometry traversal: VecGeom daughters do not match Geant4 multiplicities in " +
                             std::string(g4_lvol->GetName()) + " (Geant4 daughters " + std::to_string(g4DaughterCount) +
                             ", expanded multiplicity " + std::to_string(expandedDaughterCount) +
                             ", VecGeom daughters " + std::to_string(vgDaughters.size()) + ")");
  }

  std::size_t vgId = 0;
  for (auto const &daughter : daughters) {
    const auto nextVecGeomIndex = vgId + daughter.multiplicity;

    for (; vgId < nextVecGeomIndex; ++vgId) {
      visit(daughter.volume, vgDaughters[vgId], daughter.copySpecificPlacement);
    }
  }
}

} // namespace

void AdePTGeometryBridge::MapVecGeomToG4(std::vector<MappedVolumeInstance> &vecgeomPvToG4Map,
                                         std::vector<G4LogicalVolume const *> &vecgeomLvToG4Map)
{
  const G4VPhysicalVolume *g4world =
      G4TransportationManager::GetTransportationManager()->GetNavigatorForTracking()->GetWorldVolume();
  const vecgeom::VPlacedVolume *vecgeomWorld = vecgeom::GeoManager::Instance().GetWorld();

  // Recursive geometry visitor lambda matching Geant4 volumes to VecGeom placements.
  using VisitFn         = std::function<void(G4VPhysicalVolume const *, vecgeom::VPlacedVolume const *)>;
  VisitFn visitGeometry = [&](G4VPhysicalVolume const *g4_pvol, vecgeom::VPlacedVolume const *vg_pvol) {
    const auto g4_lvol = g4_pvol->GetLogicalVolume();
    const auto vg_lvol = vg_pvol->GetLogicalVolume();

    // Initialize cached Geant4 volume instances indexed by VecGeom placed-volume id.
    vecgeomPvToG4Map.resize(std::max<std::size_t>(vecgeomPvToG4Map.size(), vg_pvol->id() + 1));
    vecgeomPvToG4Map[vg_pvol->id()] = MakeMappedVolumeInstance(g4_pvol, vg_pvol);

    // Initialize mapping of VecGeom logical-volume ids to Geant4 logical volumes.
    vecgeomLvToG4Map.resize(std::max<std::size_t>(vecgeomLvToG4Map.size(), vg_lvol->id() + 1), nullptr);
    vecgeomLvToG4Map[vg_lvol->id()] = g4_lvol;

    // Now do the daughters. Supported VecGeom import paths represent
    // replica/parameterised daughters as concrete copy placements, so traversal
    // validates against the expanded Geant4 multiplicity count.
    VisitDaughters(g4_lvol, vg_lvol,
                   [&](G4VPhysicalVolume const *g4Daughter, vecgeom::VPlacedVolume const *vgDaughter, bool) {
                     visitGeometry(g4Daughter, vgDaughter);
                   });
  };

  visitGeometry(g4world, vecgeomWorld);
}

void AdePTGeometryBridge::MapG4ToVecGeom()
{
  // Build the lookup once during geometry setup: (parent, Geant4 volume, copy) -> VecGeom placement.
  // Build local tables first, so a failed check cannot leave a partly built lookup in use.
  std::vector<PlacementSlots> slots;
  std::vector<vecgeom::VPlacedVolume const *> placements;
  decltype(fGlobalG4ToVecGeomExtraPlacements) extraPlacements;

  // A "slot" is one entry in the placement table. Normal placements always use slot 0, even if their
  // Geant4 copy number is different. Replicas and parameterised placements use one slot per copy number.
  auto slotOf = [](MappedVolumeInstance const &instance) {
    return IsCopySpecificType(instance.type) ? instance.copyNo : 0;
  };

  auto const *world = vecgeom::GeoManager::Instance().GetWorld();
  if (world == nullptr) {
    throw std::runtime_error("AdePTGeometryBridge::MapG4ToVecGeom: VecGeom world is nullptr");
  }
  // The world has no parent, so it needs no inverse entry. Still check that its existing mapping is valid.
  LookupMappedVolumeInstance(world);

  // Start at the world and collect each logical parent once. Repeated placements of the same logical volume
  // share the same children, so we do not add the same logical parent to the list again.
  std::vector<vecgeom::LogicalVolume const *> parents;
  std::vector<bool> visited;
  auto addParent = [&](vecgeom::LogicalVolume const *parent) {
    const auto id = static_cast<std::size_t>(parent->id());
    if (id >= visited.size()) visited.resize(id + 1, false);
    if (!visited[id]) {
      visited[id] = true;
      parents.push_back(parent);
    }
  };
  addParent(world->GetLogicalVolume());
  // First pass: check every child and work out how many copy entries each Geant4 volume needs.
  // Adding each child's logical volume to the list lets this loop also reach the deeper levels.
  for (std::size_t i = 0; i < parents.size(); ++i) {
    auto const &children = parents[i]->GetDaughters();
    for (std::size_t childId = 0; childId < children.size(); ++childId) {
      auto const *child = children[childId];
      // FindVecGeomPlacement uses this index to check one child-list entry instead of searching the list.
      if (child->GetChildId() < 0 || static_cast<std::size_t>(child->GetChildId()) != childId) {
        throw std::runtime_error("AdePTGeometryBridge::MapG4ToVecGeom: invalid child index in VecGeom parent " +
                                 std::string(parents[i]->GetLabel()));
      }
      // The existing lookup tells us which Geant4 volume and copy this VecGeom child represents.
      auto const &instance = LookupMappedVolumeInstance(child);
      if (instance.g4Volume->GetInstanceID() < 0 || slotOf(instance) < 0) {
        throw std::runtime_error("AdePTGeometryBridge::MapG4ToVecGeom: invalid Geant4 instance for VecGeom volume " +
                                 std::string(child->GetLabel()));
      }
      const auto g4Id = static_cast<std::size_t>(instance.g4Volume->GetInstanceID());
      if (g4Id >= slots.size()) slots.resize(g4Id + 1);
      // For replicas and parameterised volumes, copy 2 needs space for slots 0, 1 and 2.
      slots[g4Id].count = std::max(slots[g4Id].count, static_cast<std::uint32_t>(slotOf(instance)) + 1);
      addParent(child->GetLogicalVolume());
    }
  }

  // Give each Geant4 volume its own range in one flat array. "first" is the start of that range;
  // "count" is its length. The entry for a copy will be at first + slotOf(instance).
  std::size_t total = 0;
  for (auto &volumeSlots : slots) {
    if (total > std::numeric_limits<std::uint32_t>::max() - volumeSlots.count) {
      throw std::runtime_error("AdePTGeometryBridge::MapG4ToVecGeom: too many Geant4 volume instances");
    }
    volumeSlots.first = static_cast<std::uint32_t>(total);
    total += volumeSlots.count;
  }
  slots.shrink_to_fit(); // Release spare memory left by growing the array as volume IDs were discovered.
  placements.resize(total);
  // Remember which parent first used each entry, so we can detect duplicate matches below.
  // This temporary list is discarded when setup finishes; it adds no permanent lookup memory.
  std::vector<vecgeom::LogicalVolume const *> primaryParents(total, nullptr);

  // Second pass: fill the tables. The first match for a Geant4 volume/copy goes in the fast direct array.
  // Matches under other parents go in the extra table, using the parent ID as part of the key.
  for (auto const *parent : parents) {
    for (auto const *child : parent->GetDaughters()) {
      auto const &instance = LookupMappedVolumeInstance(child);
      const auto index = slots[instance.g4Volume->GetInstanceID()].first + static_cast<std::size_t>(slotOf(instance));
      auto &placement  = placements[index];
      if (placement == nullptr) {
        placement             = child;
        primaryParents[index] = parent;
      } else if (primaryParents[index] == parent ||
                 !extraPlacements.emplace(std::make_pair(parent->id(), index), child).second) {
        // Two matches under the same parent would give the lookup two answers. Reject that during setup.
        throw std::runtime_error("AdePTGeometryBridge::MapG4ToVecGeom: multiple VecGeom children in parent " +
                                 std::string(parent->GetLabel()) + " match Geant4 volume " +
                                 std::string(instance.g4Volume->GetName()) + " with copy number " +
                                 std::to_string(instance.copyNo));
      }
    }
  }

  // All checks passed. Make the completed tables available to track conversion.
  fGlobalG4PvToVecGeomSlots.swap(slots);
  fGlobalG4ToVecGeomPlacements.swap(placements);
  fGlobalG4ToVecGeomExtraPlacements.swap(extraPlacements);
}

#ifdef VECGEOM_GDML_SUPPORT
/// @brief Initialize the process-global VecGeom world from a GDML file.
void AdePTGeometryBridge::CreateVecGeomWorld(std::string filename)
{
  // Import the GDML file into VecGeom.
  vecgeom::GeoManager::Instance().SetTransformationCacheDepth(0);
  // The VGDML loader closes the geometry, so the threshold must be set before loading.
  vecgeom::GeoManager::Instance().SetBooleanOptimizationThreshold(kBooleanOptimizationThreshold);
  vgdml::Parser vgdmlParser;
  auto middleWare = vgdmlParser.Load(filename, false, mm);
  if (middleWare == nullptr) {
    std::cerr << "Failed to read geometry from GDML file '" << filename << "'" << G4endl;
    return;
  }

  // Generate the mapping of VecGeom volume ids to Geant4 physical volumes.
  MapVecGeomToG4(fGlobalVecGeomPvToG4Map, fGlobalVecGeomLvToG4Map);
  MapG4ToVecGeom();

  const vecgeom::VPlacedVolume *vecgeomWorld = vecgeom::GeoManager::Instance().GetWorld();
  if (vecgeomWorld == nullptr) {
    std::cerr << "GeoManager vecgeomWorld volume is nullptr" << G4endl;
    return;
  }
}
#endif

/// @brief Convert the Geant4 world into the process-global VecGeom world via G4VG.
void AdePTGeometryBridge::CreateVecGeomWorld(G4VPhysicalVolume const *physvol)
{
  // EXPECT: a non-null input volume.
  if (physvol == nullptr) {
    throw std::runtime_error("AdePTGeometryBridge::CreateVecGeomWorld: Input Geant4 physical volume is nullptr");
  }

  vecgeom::GeoManager::Instance().SetTransformationCacheDepth(0);
  g4vg::Options options;
  options.reflection_factory = false;
  auto conversion            = g4vg::convert(physvol, options);
  // Boolean conversion happens during closure and may replace placed volumes,
  // so placements are only looked up by id below, after closing.
  vecgeom::GeoManager::Instance().SetBooleanOptimizationThreshold(kBooleanOptimizationThreshold);
  vecgeom::GeoManager::Instance().SetWorldAndClose(conversion.world);

  // Build the immutable VecGeom placed-volume to Geant4 instance map.
  // Replica and parameterised PVs are mutable shared objects, so their concrete
  // copy identity must come from the corresponding VecGeom placement.
  fGlobalVecGeomPvToG4Map.clear();
  fGlobalVecGeomPvToG4Map.resize(conversion.physical_volumes.size());
  for (std::size_t id = 0; id < conversion.physical_volumes.size(); ++id) {
    auto const *g4Volume = conversion.physical_volumes[id];
    if (g4Volume == nullptr) continue;

    auto const *placedVolume = vecgeom::GeoManager::Instance().FindPlacedVolume(static_cast<int>(id));
    if (placedVolume == nullptr) {
      throw std::runtime_error("AdePTGeometryBridge::CreateVecGeomWorld: G4VG mapping contains an unknown VecGeom "
                               "placed-volume id");
    }
    fGlobalVecGeomPvToG4Map[id] = MakeMappedVolumeInstance(g4Volume, placedVolume);
  }
  fGlobalVecGeomLvToG4Map = conversion.logical_volumes;
  MapG4ToVecGeom();

  // EXPECT: we finish with a non-null VecGeom host geometry.
  if (vecgeom::GeoManager::Instance().GetWorld() == nullptr) {
    throw std::runtime_error("AdePTGeometryBridge::CreateVecGeomWorld: Output VecGeom world is nullptr");
  }
}

namespace {
struct VisitContext {
  const int *g4tohepmcindex;
  std::size_t nvolumes;
  G4HepEmData const *hepEmData;
};

/// @brief Recursively compare the Geant4 and VecGeom geometry trees.
void VisitGeometryForChecks(G4VPhysicalVolume const *g4_pvol, vecgeom::VPlacedVolume const *vg_pvol,
                            bool copySpecificPlacement, const VisitContext &context)
{
  const auto g4_lvol = g4_pvol->GetLogicalVolume();
  const auto vg_lvol = vg_pvol->GetLogicalVolume();

  // Check whether transformations are matching.
  // Parameterized/replica daughters are flattened into direct VecGeom placements
  // by the supported import paths. Recompute the Geant4 transform for the
  // concrete VecGeom copy before comparing placements.
  // NOTE:
  // 1. This needs a const_cast because the current Geant4 API computes the transform by
  //    mutating the physical volume.
  // 2. This does modify the physical volume, but navigation will reset things afterwards.
  if (copySpecificPlacement) {
    if (G4VPVParameterisation *param = g4_pvol->GetParameterisation()) {
      param->ComputeTransformation(vg_pvol->GetCopyNo(), const_cast<G4VPhysicalVolume *>(g4_pvol));
    } else if (auto *replica = dynamic_cast<G4PVReplica *>(const_cast<G4VPhysicalVolume *>(g4_pvol))) {
      G4ReplicaNavigation nav;
      nav.ComputeTransformation(vg_pvol->GetCopyNo(), replica);
    }
  }

  const auto g4trans            = g4_pvol->GetTranslation();
  const G4RotationMatrix *g4rot = g4_pvol->GetRotation();
  G4RotationMatrix idrot;
  const auto vgtransformation = vg_pvol->GetTransformation();
  constexpr double epsil      = 1.e-8;

  for (int i = 0; i < 3; ++i) {
    if (std::abs(g4trans[i] - vgtransformation->Translation(i)) > epsil) {
      throw std::runtime_error(
          std::string("Fatal: CheckGeometry: Mismatch between Geant4 translation for physical volume") +
          vg_pvol->GetName());
    }
  }

  // Check if VecGeom and Geant4 local transformations are matching.
  // This is not optimized and will re-check already-checked placed volumes when
  // revisiting the same volumes in different branches.
  if (!g4rot) g4rot = &idrot;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      int i = row + 3 * col;
      if (std::abs((*g4rot)(row, col) - vgtransformation->Rotation(i)) > epsil) {
        throw std::runtime_error(
            std::string("Fatal: CheckGeometry: Mismatch between Geant4 rotation for physical volume") +
            vg_pvol->GetName());
      }
    }
  }

  if (g4_lvol->GetMaterialCutsCouple() == nullptr) {
    throw std::runtime_error("Fatal: CheckGeometry: G4LogicalVolume " + std::string(g4_lvol->GetName()) +
                             std::string(" has no material-cuts couple"));
  }
  const int g4mcindex    = g4_lvol->GetMaterialCutsCouple()->GetIndex();
  const int hepemmcindex = context.g4tohepmcindex[g4mcindex];
  // Check consistency with G4HepEm data.
  if (context.hepEmData->fTheMatCutData->fMatCutData[hepemmcindex].fG4MatCutIndex != g4mcindex) {
    throw std::runtime_error("Fatal: CheckGeometry: Mismatch between Geant4 mcindex and corresponding G4HepEm index");
  }
  if (vg_lvol->id() >= context.nvolumes) {
    throw std::runtime_error("Fatal: CheckGeometry: Volume id larger than number of volumes");
  }

  // Now do the daughters.
  VisitDaughters(
      g4_lvol, vg_lvol,
      [&](G4VPhysicalVolume const *g4Daughter, vecgeom::VPlacedVolume const *vgDaughter, bool copySpecificPlacement) {
        VisitGeometryForChecks(g4Daughter, vgDaughter, copySpecificPlacement, context);
      });
}
} // namespace

/// @brief Compare the Geant4 and VecGeom host geometries for consistency.
void AdePTGeometryBridge::CheckGeometry(G4HepEmData const *hepEmData)
{
  const G4VPhysicalVolume *g4world =
      G4TransportationManager::GetTransportationManager()->GetNavigatorForTracking()->GetWorldVolume();
  const vecgeom::VPlacedVolume *vecgeomWorld = vecgeom::GeoManager::Instance().GetWorld();
  const int *g4tohepmcindex                  = hepEmData->fTheMatCutData->fG4MCIndexToHepEmMCIndex;
  const auto nvolumes                        = vecgeom::GeoManager::Instance().GetRegisteredVolumesCount();

  std::cout << "Visiting geometry ...\n";
  const VisitContext context{g4tohepmcindex, nvolumes, hepEmData};
  VisitGeometryForChecks(g4world, vecgeomWorld, false, context);
  std::cout << "Visiting geometry done\n";
}

/// @brief Fill the auxiliary per-volume transport metadata used by AdePT.
void AdePTGeometryBridge::InitVolAuxData(adeptint::VolAuxData *volAuxData, G4HepEmData const *hepEmData,
                                         G4HepEmTrackingManagerSpecialized *hepEmTM,
                                         std::set<G4Region const *> const &gpuRegions,
                                         CMSSteppingActionConfig const &cmsConfig,
                                         ATLASSteppingActionConfig const &atlasConfig, adeptint::WDTHostRaw &wdtRaw)
{
  // Note: the hepEmTM must be passed explicitly here, since this is now a stateless
  // global bridge helper and therefore cannot reach any per-thread integration members.
  wdtRaw.ekinMin = (float)hepEmTM->GetWDTKineticEnergyLimit();

  const G4VPhysicalVolume *g4world =
      G4TransportationManager::GetTransportationManager()->GetNavigatorForTracking()->GetWorldVolume();
  const vecgeom::VPlacedVolume *vecgeomWorld = vecgeom::GeoManager::Instance().GetWorld();
  const int *g4tohepmcindex                  = hepEmData->fTheMatCutData->fG4MCIndexToHepEmMCIndex;

#if defined(ADEPT_STEPACTION_TYPE) && (ADEPT_STEPACTION_TYPE == 1)
  // CMS stepping action: resolve the region names of the configuration once on the host.
  std::vector<G4Region const *> deadRegions{};
  for (const std::string &regionName : cmsConfig.deadRegions) {
    G4Region const *region = G4RegionStore::GetInstance()->GetRegion(regionName, false);
    if (!region) {
      G4Exception("AdePTGeometryBridge", "Invalid parameter", FatalErrorInArgument,
                  ("Dead region of the CMS stepping action configuration: " + regionName + " not found\n").c_str());
    }
    deadRegions.push_back(region);
  }
  auto findRegions = [](std::vector<std::string> const &regionNames) {
    std::vector<G4Region const *> regions;
    for (const std::string &regionName : regionNames) {
      if (G4Region const *region = G4RegionStore::GetInstance()->GetRegion(regionName, false))
        regions.push_back(region);
    }
    return regions;
  };
  const auto lowDensityRegions         = findRegions(cmsConfig.lowDensityRegions);
  const auto rouletteRestrictedRegions = findRegions(cmsConfig.gammaRussianRouletteRestrictedRegions);
  auto contains                        = [](std::vector<G4Region const *> const &regions, G4Region const *region) {
    return std::find(regions.begin(), regions.end(), region) != regions.end();
  };
  for (auto const &[regionName, probability] : cmsConfig.gammaRussianRoulette) {
    // GPU track weights are floats: survivors must keep a weight above one, or CMSSW plays Russian roulette again
    if (probability < 1. && static_cast<float>(1. / probability) <= 1.f) {
      throw std::runtime_error("Gamma Russian roulette survival probability of region " + regionName +
                               " too close to one");
    }
  }
#else
  (void)cmsConfig;
#endif

#if defined(ADEPT_STEPACTION_TYPE) && (ADEPT_STEPACTION_TYPE == 3)
  std::vector<bool> atlasPhotonRRInitialized(vecgeom::GeoManager::Instance().GetRegisteredVolumesCount(), false);

  // ATLAS stepping action: resolve the region names of the configuration once on the host.
  auto findATLASRegions = [](std::vector<std::string> const &regionNames) {
    std::vector<G4Region const *> regions;
    for (const std::string &regionName : regionNames) {
      G4Region const *region = G4RegionStore::GetInstance()->GetRegion(regionName, false);
      if (!region) {
        G4Exception("AdePTGeometryBridge", "Invalid parameter", FatalErrorInArgument,
                    ("Region of the ATLAS stepping action configuration: " + regionName + " not found\n").c_str());
      }
      regions.push_back(region);
    }
    return regions;
  };
  const auto atlasDeadRegions               = findATLASRegions(atlasConfig.deadRegions);
  const auto atlasDeadMaterialShowerRegions = findATLASRegions(atlasConfig.deadMaterialShowerRegions);
  auto atlasContains                        = [](std::vector<G4Region const *> const &regions, G4Region const *region) {
    return std::find(regions.begin(), regions.end(), region) != regions.end();
  };
#else
  (void)atlasConfig;
#endif

  // Collect the GPU regions and first CPU region found inside each WDT envelope.
  // CPU-only envelopes are allowed; envelopes containing both CPU and GPU regions are not.
  // A CPU root can have GPU daughters, so its descendants also need to be checked.
  struct WDTRootCandidate {
    adeptint::WDTRoot root;
    G4LogicalVolume const *logicalVolume;
    std::set<int> regionIds;             // GPU regions found inside this envelope.
    G4Region const *cpuRegion = nullptr; // First CPU region, also used to name it in an error.
  };
  std::vector<WDTRootCandidate> wdtRootCandidates;

  // Recursive geometry visitor lambda matching Geant4 volumes to VecGeom placements.
  using VisitFn =
      std::function<void(G4VPhysicalVolume const *, vecgeom::VPlacedVolume const *, vecgeom::NavigationState, int)>;
  VisitFn visitGeometry = [&](G4VPhysicalVolume const *g4_pvol, vecgeom::VPlacedVolume const *vg_pvol,
                              vecgeom::NavigationState currentNavState, int activeWDTRoot) {
    const auto g4_lvol = g4_pvol->GetLogicalVolume();
    const auto vg_lvol = vg_pvol->GetLogicalVolume();

    // Push this placed volume into the running navigation state.
    currentNavState.Push(vg_pvol);
    currentNavState.SetBoundaryState(false);

    // Fill the material-cuts-couple index in the auxiliary array.
    int g4mcindex                      = g4_lvol->GetMaterialCutsCouple()->GetIndex();
    int hepemmcindex                   = g4tohepmcindex[g4mcindex];
    volAuxData[vg_lvol->id()].fMCIndex = hepemmcindex;

    const auto *region     = g4_lvol->GetRegion();
    const int regionId     = region->GetInstanceID();
    const bool isGPURegion = gpuRegions.find(region) != gpuRegions.end();
    if (isGPURegion) {
      volAuxData[vg_lvol->id()].fGPUregionId = regionId;
    }

    // Discover envelope roots through the existing G4HepEm metadata. Subregions
    // inherit the active outer placement rather than introducing their own root.
    if (activeWDTRoot < 0 && hepEmTM->IsWDTRegion(regionId)) {
      const int rootIMC = hepEmTM->GetWDTCoupleHepEmIndex(regionId, g4_lvol->GetInstanceID());
      if (rootIMC >= 0) {
        activeWDTRoot = static_cast<int>(wdtRootCandidates.size());
        wdtRootCandidates.push_back({adeptint::WDTRoot{currentNavState, rootIMC}, g4_lvol, {}});
      }
    }
    if (activeWDTRoot >= 0) {
      auto &candidate = wdtRootCandidates[activeWDTRoot];
      if (isGPURegion) {
        candidate.regionIds.insert(regionId);
      } else if (!candidate.cpuRegion) {
        // WDT skips internal boundaries, including the handoff to CPU tracking.
        candidate.cpuRegion = region;
      }
    }

    if (g4_lvol->GetSensitiveDetector() != nullptr) {
      if (volAuxData[vg_lvol->id()].fSensIndex < 0) {
        G4cout << "VecGeom: Making " << vg_lvol->GetName() << " sensitive" << G4endl;
      }
      volAuxData[vg_lvol->id()].fSensIndex = 1;
    }

#if defined(ADEPT_STEPACTION_TYPE) && (ADEPT_STEPACTION_TYPE == 1)
    // CMS stepping action: per-volume part of the configuration.
    auto &cmsAuxData                              = volAuxData[vg_lvol->id()];
    cmsAuxData.fCMSDeadRegion                     = contains(deadRegions, g4_lvol->GetRegion());
    cmsAuxData.fCMSLowDensityRegion               = contains(lowDensityRegions, g4_lvol->GetRegion());
    cmsAuxData.fCMSGammaRussianRouletteRestricted = contains(rouletteRestrictedRegions, g4_lvol->GetRegion());
    for (auto const &[regionName, probability] : cmsConfig.gammaRussianRoulette) {
      if (g4_lvol->GetRegion()->GetName() == regionName) cmsAuxData.fCMSGammaRussianRouletteProbability = probability;
    }
    // WDT skips internal boundaries, so its CMS dead-region flag must stay the same throughout the envelope.
    if (activeWDTRoot >= 0 && isGPURegion &&
        cmsAuxData.fCMSDeadRegion !=
            contains(deadRegions, wdtRootCandidates[activeWDTRoot].logicalVolume->GetRegion())) {
      G4Exception("AdePTGeometryBridge::InitVolAuxData", "WDTEnvelopeContainsCMSDeadRegion", FatalException,
                  "Woodcock tracking cannot mix live and CMS dead regions in the same envelope.");
    }
#endif

#if defined(ADEPT_STEPACTION_TYPE) && (ADEPT_STEPACTION_TYPE == 3)
    const bool atlasPhotonRR = g4_pvol->GetName().rfind("LAr", 0) == 0;
    auto &atlasPhotonRRFlag  = volAuxData[vg_lvol->id()].fAtlasPhotonRussianRoulette;
    const bool initialized   = atlasPhotonRRInitialized[vg_lvol->id()];
    if (!initialized) {
      atlasPhotonRRFlag                       = atlasPhotonRR;
      atlasPhotonRRInitialized[vg_lvol->id()] = true;
    } else if (atlasPhotonRRFlag != atlasPhotonRR) {
      G4cerr << "ATLAS photon Russian Roulette flag is inconsistent for logical volume '" << g4_lvol->GetName()
             << "': saw both LAr and non-LAr placed-volume names while building VolAuxData." << G4endl;
    }

    // ATLAS stepping action: per-volume part of the configuration.
    auto &atlasAuxData                    = volAuxData[vg_lvol->id()];
    atlasAuxData.fAtlasDeadRegion         = atlasContains(atlasDeadRegions, region);
    atlasAuxData.fAtlasDeadMaterialShower = atlasContains(atlasDeadMaterialShowerRegions, region);
    // WDT skips internal boundaries, so the ATLAS kill must stay the same throughout the envelope.
    if (activeWDTRoot >= 0 && isGPURegion) {
      G4Region const *rootRegion = wdtRootCandidates[activeWDTRoot].logicalVolume->GetRegion();
      if (atlasAuxData.fAtlasDeadRegion != atlasContains(atlasDeadRegions, rootRegion) ||
          atlasAuxData.fAtlasDeadMaterialShower != atlasContains(atlasDeadMaterialShowerRegions, rootRegion)) {
        G4Exception("AdePTGeometryBridge::InitVolAuxData", "WDTEnvelopeContainsATLASKillRegion", FatalException,
                    "Woodcock tracking cannot mix regions with different ATLAS kills in the same envelope.");
      }
    }
#endif

    // Now do the daughters.
    VisitDaughters(g4_lvol, vg_lvol,
                   [&](G4VPhysicalVolume const *g4Daughter, vecgeom::VPlacedVolume const *vgDaughter, bool) {
                     visitGeometry(g4Daughter, vgDaughter, currentNavState, activeWDTRoot);
                   });

    // Pop the navigation state before returning.
    currentNavState.Pop();
  };

  // Initialize the root navigation state.
  vecgeom::NavigationState rootNavState;
  visitGeometry(g4world, vecgeomWorld, rootNavState, -1);

  // All descendants have now been visited. Add GPU-only envelopes, skip CPU-only
  // envelopes, and reject mixed envelopes before creating the final GPU WDT data.
  for (auto const &candidate : wdtRootCandidates) {
    if (candidate.cpuRegion) {
      // A nonempty regionIds means that GPU regions were found as well as a CPU region.
      if (!candidate.regionIds.empty()) {
        const std::string message =
            "Woodcock envelope logical volume '" + std::string(candidate.logicalVolume->GetName()) +
            "' spans GPU regions and CPU region '" + std::string(candidate.cpuRegion->GetName()) +
            "'. Woodcock tracking skips the CPU/GPU handoff boundaries. Assign the entire envelope to CPU or GPU, "
            "or disable Woodcock tracking for its outer region.";
        G4Exception("AdePTGeometryBridge::InitVolAuxData", "WDTEnvelopeContainsCPURegion", FatalException,
                    message.c_str());
      }
      // CPU-only envelopes are transported by G4HepEm and need no GPU WDT data.
      continue;
    }
    const int rootIndex = static_cast<int>(wdtRaw.roots.size());
    wdtRaw.roots.push_back(candidate.root);
    for (int regionId : candidate.regionIds) {
      wdtRaw.regionToRootIndices[regionId].push_back(rootIndex);
    }
  }

  // Defensive check for attached SD code: GetSensitiveDetector() is thread local.
  // If the GPU geometry is initialized on a thread without SD code attached, issue a warning.
  {
    const std::size_t nLVs = vecgeom::GeoManager::Instance().GetRegisteredVolumesCount();
    std::size_t nSensitive = 0;
    for (std::size_t i = 0; i < nLVs; ++i) {
      if (volAuxData[i].fSensIndex >= 0) ++nSensitive;
    }
    if (nSensitive == 0) {
      G4Exception("AdePTGeometryBridge::InitVolAuxData", "NoSensitiveVolumes", JustWarning,
                  "No logical volume is marked sensitive: AdePT was likely initialized on a thread without attached "
                  "sensitive detectors; GPU energy deposits will not be scored.");
    }
  }

  auto findRegionName = [](int rid) -> std::string {
    for (auto *r : *G4RegionStore::GetInstance()) {
      if (r && r->GetInstanceID() == rid) return r->GetName();
    }
    return std::string("<unknown>");
  };

  std::cout << "\n=== Woodcock tracking summary (host) ===\n";
  std::cout << "KineticEnergyLimit = " << wdtRaw.ekinMin << " [G4 units]\n";
  std::cout << "Total WDT roots found: " << wdtRaw.roots.size() << std::endl;
  std::cout << "Regions with WDT: " << wdtRaw.regionToRootIndices.size() << std::endl;

  if (wdtRaw.regionToRootIndices.empty()) {
    std::cout << "  (none)\n";
  } else {
    for (const auto &[regionId, indices] : wdtRaw.regionToRootIndices) {
      std::cout << "\nRegionID " << regionId << "  (" << findRegionName(regionId) << "): " << indices.size()
                << " root placed-volume(s)\n";

      for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto &root = wdtRaw.roots[indices[i]];
        std::cout << "  [" << i << "] hepemIMC=" << root.hepemIMC << "\n";
        std::cout << "      NavState (level=" << root.root.GetLevel() << "):\n";
        // vecgeom::NavigationState::Print() prints the full stack.
        root.root.Print();
      }
    }
  }
  std::cout << "=== End Woodcock tracking summary ===\n\n";
}

adeptint::WDTHostPacked AdePTGeometryBridge::PackWDT(adeptint::WDTHostRaw const &wdtRaw)
{
  adeptint::WDTHostPacked packed;

  int maxRegionId = -1;
  for (auto *region : *G4RegionStore::GetInstance())
    if (region) maxRegionId = std::max(maxRegionId, region->GetInstanceID());

  packed.regionToWDT.assign(maxRegionId + 1, -1);

  packed.roots.reserve(wdtRaw.roots.size());
  packed.regions.reserve(wdtRaw.regionToRootIndices.size());

  // Remember where each complete root list starts in packed.roots.
  // Regions with identical lists reuse that offset instead of copying the roots again.
  std::map<std::vector<int>, int> rootListOffsets;
  for (auto const &[regionId, rootIndices] : wdtRaw.regionToRootIndices) {
    // A new list gets the next free offset, and inserted is true.
    // For a repeated list, emplace returns the existing entry with its saved offset.
    const auto [span, inserted] = rootListOffsets.emplace(rootIndices, static_cast<int>(packed.roots.size()));
    // Each region still gets its own header, pointing to the new or existing root data.
    packed.regionToWDT[regionId] = static_cast<int>(packed.regions.size());
    packed.regions.push_back(adeptint::WDTRegion{span->second, static_cast<int>(rootIndices.size()), wdtRaw.ekinMin});

    // Copy the root data only the first time this complete list is encountered.
    if (inserted) {
      for (int index : rootIndices) {
        packed.roots.push_back(wdtRaw.roots[index]);
      }
    }
  }

  return packed;
}

/// @brief Resolve the Geant4 placed volume associated with a VecGeom placed volume.
G4VPhysicalVolume const *AdePTGeometryBridge::GetG4PhysicalVolume(vecgeom::VPlacedVolume const *placedVolume)
{
  return LookupMappedVolumeInstance(placedVolume).g4Volume;
}

AdePTGeometryBridge::MappedVolumeInstance AdePTGeometryBridge::GetMappedVolumeInstance(
    vecgeom::VPlacedVolume const *placedVolume)
{
  return LookupMappedVolumeInstance(placedVolume);
}

AdePTGeometryBridge::MappedVolumeInstance const &AdePTGeometryBridge::LookupMappedVolumeInstance(
    vecgeom::VPlacedVolume const *placedVolume)
{
  if (placedVolume == nullptr) {
    throw std::runtime_error("AdePTGeometryBridge::LookupMappedVolumeInstance: Input VecGeom placed volume is nullptr");
  }
  if (placedVolume->id() >= fGlobalVecGeomPvToG4Map.size()) {
    throw std::runtime_error(
        "AdePTGeometryBridge::LookupMappedVolumeInstance: VecGeom placed volume id is outside the lookup table");
  }

  auto const &instance = fGlobalVecGeomPvToG4Map[placedVolume->id()];
  if (instance.g4Volume == nullptr) {
    throw std::runtime_error(
        "AdePTGeometryBridge::LookupMappedVolumeInstance: VecGeom placed volume not found in Geant4 mapping");
  }
  return instance;
}

vecgeom::VPlacedVolume const *AdePTGeometryBridge::FindVecGeomPlacement(vecgeom::LogicalVolume const *parent,
                                                                        G4VPhysicalVolume const *g4Volume,
                                                                        EVolume g4VolumeType, int g4CopyNo)
{
  // Each Geant4 volume has an ID. Use it to find the range of table entries reserved for that volume.
  const auto g4Id = g4Volume->GetInstanceID();
  if (g4Id < 0 || static_cast<std::size_t>(g4Id) >= fGlobalG4PvToVecGeomSlots.size()) return nullptr;

  // A normal placement has one entry. Replicas and parameterised volumes have one entry per copy number.
  auto const &volumeSlots = fGlobalG4PvToVecGeomSlots[g4Id];
  const int slot          = IsCopySpecificType(g4VolumeType) ? g4CopyNo : 0;
  if (slot < 0 || static_cast<std::size_t>(slot) >= volumeSlots.count) return nullptr;

  // "first" is the start of this volume's entries; "slot" selects the requested copy within them.
  const auto index = volumeSlots.first + static_cast<std::size_t>(slot);

  // This helper answers: "Is this exact placement a direct child of the requested parent?"
  auto belongsToParent = [parent](vecgeom::VPlacedVolume const *placement) {
    if (placement == nullptr) return false;
    // The stored child index tells us which single entry to check in the parent's child list.
    // It belongs to the requested parent only if that entry points to this exact placement.
    const auto childId   = placement->GetChildId();
    auto const &children = parent->GetDaughters();
    return childId >= 0 && static_cast<std::size_t>(childId) < children.size() && children[childId] == placement;
  };

  // Usually there is only one VecGeom match for this Geant4 volume/copy, so try the direct entry first.
  auto const *placement = fGlobalG4ToVecGeomPlacements[index];
  if (belongsToParent(placement)) return placement;

  // If the same Geant4 volume/copy appears under different VecGeom parents, the additional matches are stored
  // with their parent IDs. Look up the match for this parent, or return nullptr if there is none.
  auto const it = fGlobalG4ToVecGeomExtraPlacements.find(std::make_pair(parent->id(), index));
  return it != fGlobalG4ToVecGeomExtraPlacements.end() && belongsToParent(it->second) ? it->second : nullptr;
}
