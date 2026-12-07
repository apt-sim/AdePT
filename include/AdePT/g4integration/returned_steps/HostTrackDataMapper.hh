// SPDX-FileCopyrightText: 2025 CERN
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "G4VUserTrackInformation.hh"
#include "G4VProcess.hh"

#include <VecGeom/navigation/NavigationState.h>

#include <unordered_map>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <memory>

// Forward declaration
class G4PrimaryParticle;

/// @brief A helper struct to store the data that is stored exclusively on the CPU
struct HostTrackData {
  int g4id                               = 0; // the Geant4 track ID
  int g4parentid                         = 0; // the Geant4 parent ID
  uint64_t gpuId                         = 0; // the GPU's 64-bit track ID
  G4PrimaryParticle *primary             = nullptr;
  G4VProcess *creatorProcess             = nullptr;
  G4VUserTrackInformation *userTrackInfo = nullptr;
  G4LogicalVolume *logicalVolumeAtVertex = nullptr;
  G4ThreeVector vertexPosition;
  G4ThreeVector vertexMomentumDirection;
  G4double vertexKineticEnergy = 0.0;
#ifdef ADEPT_USE_ORIGINNAVSTATE
  vecgeom::NavigationState originNavState;
#endif

  HostTrackData() = default;

  HostTrackData(HostTrackData &&) noexcept            = default;
  HostTrackData &operator=(HostTrackData &&) noexcept = default;

  HostTrackData(HostTrackData const &)            = delete;
  HostTrackData &operator=(HostTrackData const &) = delete;
};

// This class provides a mapping between G4 id's (int) and AdePT id's (uint64_t).
// Furthermore it holds a vector to all the information that must be kept on the CPU
// such as the pointer to the creator process, the G4 primary particle, and the G4VUserTrackInformation
class HostTrackDataMapper {
public:
  static constexpr size_t kDefaultExpectedTracks           = 30'000;
  static constexpr size_t kDefaultMaxRetainedTrackCapacity = 4 * kDefaultExpectedTracks;

  ~HostTrackDataMapper()
  {
    // Clear all memory upon destruction
    gpuToIndex.clear();
    gpuToIndex.rehash(0);
    g4idToGpuId.clear();
    g4idToGpuId.rehash(0);
    gpuToG4Ids.clear();
    gpuToG4Ids.rehash(0);
    std::vector<HostTrackData>().swap(hostDataVec);
  }

  // Using a hash map to find the correct index for a given GPU id and then a vector for all the CPU-only data
  /// Call once at the start of each event, so we can clear and reserve.
  /// Keeps normal-event storage around, but releases rare large-event allocations.
  void beginEvent(int eventID, size_t expectedTracks = kDefaultExpectedTracks)
  {
    if (eventID != currentEventID) {
      currentEventID = eventID;

      // for debugging:
      // should be 0 unless there are no GPU regions, in that case tracks that are created on the GPU
      // and die on the CPU will still be listed in g4idToGpuId
      // std::cout << " CLEARING HostTrackDataMapper size of gpuToIndex " << gpuToIndex.size() << " size of g4idToGPUid
      // " << g4idToGpuId.size() << " size of hostDataVec " << hostDataVec.size() << std::endl;

      gpuToIndex.max_load_factor(0.5f);
      clearAndReserve(gpuToIndex, expectedTracks);

      g4idToGpuId.max_load_factor(0.25f);
      clearAndReserve(g4idToGpuId, expectedTracks);

      // Filled only when some tracks have no HostTrackData: keep no buckets for it otherwise
      if (tracksWithoutHostData) {
        clearAndReserve(gpuToG4Ids, expectedTracks);
      } else {
        gpuToG4Ids.clear();
      }

      hostDataVec.clear();
      if (hostDataVec.capacity() > maxRetainedCapacity(expectedTracks)) {
        std::vector<HostTrackData>().swap(hostDataVec);
      }
      hostDataVec.reserve(expectedTracks);
      currentGpuReturnG4ID = std::numeric_limits<int>::max();
    }
  }

  size_t hostDataCapacity() const noexcept { return hostDataVec.capacity(); }
  size_t gpuToIndexRetainedCapacity() const noexcept { return retainedCapacity(gpuToIndex); }
  size_t g4idToGpuIdRetainedCapacity() const noexcept { return retainedCapacity(g4idToGpuId); }

  /// HOT PATH: 1 hash + bucket probe, returns a reference into the table

  // Assumes caller knows entry exists
  HostTrackData &get(uint64_t gpuId) noexcept
  {
    auto it = gpuToIndex.find(gpuId); // guaranteed to exist here
    assert(it != gpuToIndex.end());
    return hostDataVec[it->second];
  }

  // creates new entry in HostTrackData map
  HostTrackData &create(uint64_t gpuId, bool useNewId = true)
  {
    const int idx = static_cast<int>(hostDataVec.size());
    hostDataVec.emplace_back();            // 1) add the element
    HostTrackData &d = hostDataVec.back(); // 2) take reference

    d.gpuId = gpuId;
    d.g4id  = useNewId ? currentGpuReturnG4ID-- : static_cast<int>(gpuId);

    gpuToIndex.emplace(gpuId, idx); // 3) map gpuId -> slot
    // Note: this is a hot path and increases run time significantly, but is needed for correct re-mapping of tracks
    // that go from GPU to CPU back to GPU, as they need to be assigned the same ID on the GPU
    g4idToGpuId.emplace(d.g4id, gpuId); // 4) reverse map

    return d;
  }

  /// Ensure a live HostTrackData slot exists for this GPU track. If the slot was
  /// retired (or never existed), create it and bind it to the given G4 id.
  /// Preserves reproducibility by keeping the original g4id.
  /// @return reference to the active HostTrackData.
  inline HostTrackData &activateForGPU(uint64_t gpuId, int g4id, bool haveReverse) noexcept
  {
    // Single lookup/insert for gpuToIndex:
    auto [it, inserted] = gpuToIndex.try_emplace(gpuId, static_cast<int>(hostDataVec.size()));
    if (!inserted) return hostDataVec[it->second];

    // beginEvent() pre-reserves the normal event size; rare large events may grow here.
    hostDataVec.emplace_back();
    HostTrackData &d = hostDataVec.back();
    d.gpuId          = gpuId;
    d.g4id           = g4id; // preserve CPU id for reproducibility

    // Reverse map: only touch if missing
    if (!haveReverse) {
      g4idToGpuId.emplace(g4id, gpuId);
    }
#ifdef DEBUG
    else {
      auto rit = g4idToGpuId.find(g4id);
      if (rit == g4idToGpuId.end() || rit->second != gpuId) {
        std::cerr << "HostTrackDataMapper: inconsistent reverse map for g4id=" << g4id << std::endl;
        std::abort();
      }
    }
#endif
    return d;
  }

  /// @brief Geant4 track and parent ID of a GPU track without HostTrackData (see getG4Ids()).
  struct G4Ids {
    int g4id       = 0; ///< Geant4 track ID
    int g4parentid = 0; ///< Geant4 parent ID, 0 for a primary
  };

  /// @brief Geant4 track and parent ID of a GPU track that has no HostTrackData, assigned at its first use.
  /// @details Used for its replayed steps, and as its Geant4 ID if it is handed back to the CPU. A track injected from
  /// the CPU keeps its Geant4 ID, which is also its GPU ID (see getGPUId()). A GPU-born track gets an ID from the same
  /// descending counter as create() when it is first seen in the event, and keeps it until the end of the event, also
  /// when it is handed back to the CPU and offloaded again. Its parent ID is resolved when it is first seen and stored
  /// with it (see parentG4Id()). Cost per call: one hash lookup for a GPU-born track, none for a track from the CPU
  /// whose parent is a CPU track.
  /// GPU-born IDs are random 64-bit numbers. One at or below INT_MAX (probability 2^-33 per track) is taken for a CPU
  /// track and used as its Geant4 ID, which identifies it uniquely unless it equals the ID of another track of the
  /// event. As a parent it is taken for a CPU track as well: if it has HostTrackData, its children without
  /// HostTrackData get this number as parent ID instead of its Geant4 ID.
  /// @param gpuId GPU ID of the track
  /// @param gpuParentId GPU ID of its parent (GPUStep::fParentID), 0 for a primary
  /// @return the Geant4 track and parent ID
  G4Ids getG4Ids(uint64_t gpuId, uint64_t gpuParentId)
  {
    if (gpuId <= kMaxG4Id) return {static_cast<int>(gpuId), parentG4Id(gpuParentId)};
    auto [it, inserted] = gpuToG4Ids.try_emplace(gpuId, G4Ids{0, kUnresolvedParent});
    G4Ids &ids          = it->second; // stays valid if parentG4Id() inserts
    if (inserted) ids.g4id = currentGpuReturnG4ID--;
    if (ids.g4parentid == kUnresolvedParent) ids.g4parentid = parentG4Id(gpuParentId);
    return ids;
  }

  /// @brief Declare that some tracks have no HostTrackData (a run setting).
  /// @details Then the Geant4 IDs of a GPU-born track are kept after its HostTrackData is removed, until the end of the
  /// event, because a child without HostTrackData may be replayed after its parent ended or went to the CPU (see
  /// getG4Ids()). This costs one map entry per such track, and gpuToG4Ids is reserved at each event. Leave it off
  /// when every track has HostTrackData.
  void setTracksWithoutHostData(bool value) { tracksWithoutHostData = value; }

  /// @brief Sets the gpuid by reference and returns whether the entry already existed
  /// @param g4id int G4 id that is checked
  /// @param gpuid uint64 gpu id that is returned
  /// @return whether the GPU id already existed
  bool getGPUId(int g4id, uint64_t &gpuid)
  {
    auto it = g4idToGpuId.find(g4id);
    if (it == g4idToGpuId.end()) {
      gpuid = static_cast<uint64_t>(g4id);
      return false;
    }
    gpuid = it->second;
    return true;
  }

  /// Call when a track (with given gpuId) is completely done:
  void removeTrack(uint64_t gpuId)
  {
    auto it = gpuToIndex.find(gpuId);
    if (it == gpuToIndex.end()) return; // already gone
    eraseHostTrackData(it, /*keepReverseMap=*/false, /*deleteUserTrackInfo=*/true);
  }

  // Free the big struct + index, keep g4id->gpuId for possible future reuse
  // This is needed for reproducibility. Since the track ID is used to seed the RNG
  // if a particle from the GPU goes to the CPU and then back to the GPU, we must ensure that it gets the same GPU id.
  // therefore, when we retire to the CPU, we must not delete the g4idToGpuId to keep the link!
  // A GPU-born track without HostTrackData continues on the CPU with the Geant4 ID from getG4Ids(); link that ID to
  // its GPU id in the same way.
  void retireToCPU(uint64_t gpuId)
  {
    auto it = gpuToIndex.find(gpuId);
    if (it == gpuToIndex.end()) {
      auto ids = gpuToG4Ids.find(gpuId);
      if (ids != gpuToG4Ids.end()) g4idToGpuId.emplace(ids->second.g4id, gpuId);
      return;
    }
    eraseHostTrackData(it, /*keepReverseMap=*/true, /*deleteUserTrackInfo=*/false);
  }

  /// @brief Whether an entry exists in the GPU to Index map for the given GPU id
  /// @param gpuId GPU id to be checked
  /// @return true if the value exists
  bool contains(uint64_t gpuId) const { return gpuToIndex.find(gpuId) != gpuToIndex.end(); }

private:
  using GpuToIndexMap = std::unordered_map<uint64_t, int>;

  static constexpr uint64_t kMaxG4Id     = std::numeric_limits<int>::max(); // larger GPU IDs are GPU-born
  static constexpr int kUnresolvedParent = -1;                              // Geant4 IDs are never negative

  /// Geant4 ID of the parent of a track without HostTrackData: for a CPU parent its own ID; for a GPU-born parent the
  /// ID from getG4Ids(), from its HostTrackData, or the one kept when its HostTrackData was removed
  /// (setTracksWithoutHostData()). A GPU-born parent not seen yet gets its ID here; its own parent ID is resolved when
  /// getG4Ids() first sees it.
  int parentG4Id(uint64_t gpuParentId)
  {
    if (gpuParentId <= kMaxG4Id) return static_cast<int>(gpuParentId);
    if (auto it = gpuToG4Ids.find(gpuParentId); it != gpuToG4Ids.end()) return it->second.g4id;
    if (auto it = gpuToIndex.find(gpuParentId); it != gpuToIndex.end()) return hostDataVec[it->second].g4id;
    const int g4id = currentGpuReturnG4ID--;
    gpuToG4Ids.emplace(gpuParentId, G4Ids{g4id, kUnresolvedParent});
    return g4id;
  }

  static size_t maxRetainedCapacity(size_t expectedTracks) noexcept
  {
    return std::max(expectedTracks, kDefaultExpectedTracks) * 4;
  }

  template <typename Map>
  static size_t retainedCapacity(Map const &map) noexcept
  {
    return static_cast<size_t>(map.bucket_count() * map.max_load_factor());
  }

  template <typename Map>
  static void clearAndReserve(Map &map, size_t expectedTracks)
  {
    map.clear();
    if (retainedCapacity(map) > maxRetainedCapacity(expectedTracks)) {
      map.rehash(0);
    }
    map.reserve(expectedTracks);
  }

  void eraseHostTrackData(GpuToIndexMap::iterator it, bool keepReverseMap, bool deleteUserTrackInfo)
  {
    int idx = it->second;

    if (deleteUserTrackInfo && hostDataVec[idx].userTrackInfo) {
      delete hostDataVec[idx].userTrackInfo;
      hostDataVec[idx].userTrackInfo = nullptr;
    }

    const int g4idToErase = hostDataVec[idx].g4id;
    if (tracksWithoutHostData && it->first > kMaxG4Id) {
      // GPU-born: its children without HostTrackData may still need its IDs (setTracksWithoutHostData())
      gpuToG4Ids.emplace(it->first, G4Ids{g4idToErase, hostDataVec[idx].g4parentid});
    }
    const int last = int(hostDataVec.size()) - 1;
    if (idx != last) {
      std::swap(hostDataVec[idx], hostDataVec[last]);
      gpuToIndex[hostDataVec[idx].gpuId] = idx;
    }
    hostDataVec.pop_back();
    gpuToIndex.erase(it);
    if (!keepReverseMap) g4idToGpuId.erase(g4idToErase);
  }

  std::unordered_map<uint64_t, int> gpuToIndex;  // key->slot in hostDataVec
  std::unordered_map<int, uint64_t> g4idToGpuId; // geant4 id to GPU id, needed for reverse lookup
  std::vector<HostTrackData> hostDataVec;        // contiguous array of all data
  // GPU id to Geant4 ids of GPU-born tracks without HostTrackData, and of removed ones (tracksWithoutHostData)
  std::unordered_map<uint64_t, G4Ids> gpuToG4Ids;

  int currentGpuReturnG4ID = std::numeric_limits<int>::max();
  int currentEventID       = -1;

  bool tracksWithoutHostData = false; // see setTracksWithoutHostData()
};
