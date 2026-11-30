// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <AdePT/g4integration/ATLASSteppingActionConfig.hh>
#include <AdePT/g4integration/CMSSteppingActionConfig.hh>
#include <AdePT/transport/geometry/GeometryAuxData.hh>
#include <AdePT/transport/woodcock/WoodcockData.hh>
#include <AdePT/g4integration/tracking_managers/G4HepEmTrackingManagerSpecialized.hh>

#include <VecGeom/base/Config.h>

#include <G4VPhysicalVolume.hh>

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

class G4LogicalVolume;
class G4Region;
struct G4HepEmData;

/// @brief Global bridge between Geant4 host geometry and the VecGeom world used by AdePT.
/// @details
/// The geometry world and the VecGeom-to-Geant4 lookup tables are process-global,
/// so this bridge provides the corresponding global services needed during setup and
/// touchable reconstruction.
class AdePTGeometryBridge {
public:
#ifdef VECGEOM_GDML_SUPPORT
  /// @brief Initializes the VecGeom world from a GDML file.
  /// @details
  /// This is the temporary path used when a standalone VecGeom GDML description is
  /// provided instead of converting the Geant4 world through G4VG.
  static void CreateVecGeomWorld(std::string filename);
#endif

  /// @brief Converts the Geant4 world volume into the process-global VecGeom world.
  /// @throws std::runtime_error if the input Geant4 world or resulting VecGeom world is null.
  static void CreateVecGeomWorld(G4VPhysicalVolume const *physvol);

  /// @brief Verifies that the Geant4 and VecGeom geometries match.
  static void CheckGeometry(G4HepEmData const *hepEmData);

  /// @brief Fills the auxiliary per-volume data needed by AdePT.
  /// @param gpuRegions Regions handled by AdePT.
  /// @param cmsConfig Configuration of the CMS stepping action, only used in CMS builds.
  /// @param atlasConfig Configuration of the ATLAS stepping action, only used in ATLAS builds.
  static void InitVolAuxData(adeptint::VolAuxData *volAuxData, G4HepEmData const *hepEmData,
                             G4HepEmTrackingManagerSpecialized *hepEmTM, std::set<G4Region const *> const &gpuRegions,
                             CMSSteppingActionConfig const &cmsConfig, ATLASSteppingActionConfig const &atlasConfig,
                             adeptint::WDTHostRaw &wdtRaw);

  /// @brief Pack the Woodcock tracking data from the sparse host-side map into arrays that can be copied to the GPU.
  /// @param wdtRaw Raw WDT data collected during geometry traversal.
  /// @return Packed, dense WDT data ready to be handed to the transport for device upload.
  static adeptint::WDTHostPacked PackWDT(adeptint::WDTHostRaw const &wdtRaw);

  /// @brief Cached Geant4 placement information represented by a VecGeom placed volume.
  /// @details One mapped instance is precomputed for every VecGeom placed-volume ID when
  /// the geometry bridge is initialized. This keeps touchable reconstruction from
  /// repeatedly querying mutable Geant4 physical volumes for their type and copy number.
  struct MappedVolumeInstance {
    G4VPhysicalVolume const *g4Volume = nullptr;
    EVolume type                      = kNormal;
    int copyNo                        = -1;
  };

  /// @brief Returns the Geant4 placed volume matching a VecGeom placed volume.
  /// @throws std::runtime_error if the VecGeom placed volume is not present in the global lookup table.
  static G4VPhysicalVolume const *GetG4PhysicalVolume(vecgeom::VPlacedVolume const *placedVolume);

  /// @brief Returns the Geant4 placement information represented by a VecGeom placed volume.
  /// @details Replica and parameterised Geant4 physical volumes are shared by multiple concrete VecGeom placements.
  /// For those volumes, the VecGeom placement copy number identifies the concrete Geant4 instance.
  /// @throws std::runtime_error if the VecGeom placed volume is not present in the global lookup table.
  static MappedVolumeInstance GetMappedVolumeInstance(vecgeom::VPlacedVolume const *placedVolume);

  /// @brief Looks up a cached Geant4 volume instance by VecGeom placed volume.
  /// @details This returns a reference to avoid copying mapped instances in
  /// navigation-history reconstruction hot paths.
  /// @throws std::runtime_error if the VecGeom placed volume is not present in the global lookup table.
  static MappedVolumeInstance const &LookupMappedVolumeInstance(vecgeom::VPlacedVolume const *placedVolume);

  /// @brief Returns the VecGeom placement of one level of a Geant4 navigation history.
  /// @details Looks up the placement under the given VecGeom logical parent by Geant4 physical-volume instance
  /// id and, for replica and parameterised volumes, copy number. Returns nullptr for an unknown parent, volume,
  /// or copy. Setup rejects multiple placements with the same parent and Geant4 instance identity.
  static vecgeom::VPlacedVolume const *FindVecGeomPlacement(vecgeom::LogicalVolume const *parent,
                                                            G4VPhysicalVolume const *g4Volume, EVolume g4VolumeType,
                                                            int g4CopyNo);

private:
  /// @brief Builds the lookup tables from VecGeom placed/logical volume ids to Geant4 volumes.
  static void MapVecGeomToG4(std::vector<MappedVolumeInstance> &vecgeomPvToG4Map,
                             std::vector<G4LogicalVolume const *> &vecgeomLvToG4Map);

  /// @brief Builds and validates the parent-aware inverse lookup for all reachable VecGeom children.
  static void MapG4ToVecGeom();

  /// @brief Slots of one Geant4 physical volume in fGlobalG4ToVecGeomPlacements.
  /// @details One slot for a normal placement, one slot per copy number for replica and parameterised volumes.
  struct PlacementSlots {
    std::uint32_t first = 0;
    std::uint32_t count = 0;
  };

  static std::vector<MappedVolumeInstance> fGlobalVecGeomPvToG4Map;
  static std::vector<G4LogicalVolume const *> fGlobalVecGeomLvToG4Map;
  static std::vector<PlacementSlots> fGlobalG4PvToVecGeomSlots; ///< indexed by G4VPhysicalVolume::GetInstanceID()
  static std::vector<vecgeom::VPlacedVolume const *> fGlobalG4ToVecGeomPlacements;
  /// Additional parents sharing a Geant4 volume/copy; keyed by (VecGeom parent logical id, flat copy-slot index).
  static std::map<std::pair<std::size_t, std::size_t>, vecgeom::VPlacedVolume const *>
      fGlobalG4ToVecGeomExtraPlacements;
};
