// SPDX-FileCopyrightText: 2025 CERN
// SPDX-License-Identifier: Apache-2.0

#include "AdePT/g4integration/returned_steps/HostTrackDataMapper.hh"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>

TEST(HostTrackDataMapper, BeginEventClearsOnlyWhenEventChanges)
{
  HostTrackDataMapper mapper;

  // A new event clears old state and prepares storage. Entries created in the
  // event must remain addressable through both GPU-id and G4-id lookups.
  mapper.beginEvent(/*eventID*/ 1, /*expectedTracks*/ 8);
  auto &first = mapper.create(/*gpuId*/ 100u, /*useNewId=*/false);
  EXPECT_EQ(first.gpuId, 100u);
  EXPECT_EQ(first.g4id, 100);
  EXPECT_EQ(&first, &mapper.get(100u));
  EXPECT_TRUE(mapper.contains(100u));

  uint64_t gotGpu{};
  EXPECT_TRUE(mapper.getGPUId(/*g4id*/ 100, gotGpu));
  EXPECT_EQ(gotGpu, 100u);

  // Re-entering beginEvent() with the same event ID is intentionally a no-op:
  // ProcessTrack can call it repeatedly inside one event without losing mapper state.
  mapper.beginEvent(1);
  EXPECT_TRUE(mapper.contains(100u));
  EXPECT_TRUE(mapper.getGPUId(100, gotGpu));
  EXPECT_EQ(gotGpu, 100u);

  // A different event ID starts a fresh event. Old live entries and reverse-map
  // entries must disappear, and missing G4 IDs fall back to gpuId == g4id.
  mapper.beginEvent(2);
  EXPECT_FALSE(mapper.contains(100u));
  EXPECT_FALSE(mapper.getGPUId(100, gotGpu));
  EXPECT_EQ(gotGpu, 100u);

  // GPU-born tracks use descending synthetic G4 IDs. The counter must reset at
  // event boundaries so runs remain reproducible event by event.
  auto &a = mapper.create(/*gpuId*/ 1u, /*useNewId=*/true);
  auto &b = mapper.create(/*gpuId*/ 2u, /*useNewId=*/true);
  EXPECT_EQ(a.g4id, std::numeric_limits<int>::max());
  EXPECT_EQ(b.g4id, std::numeric_limits<int>::max() - 1);
}

TEST(HostTrackDataMapper, DefaultBeginEventUsesSmallRetainedCapacity)
{
  HostTrackDataMapper mapper;

  // The default reserve should cover ordinary events without keeping the old
  // million-track buffer alive in every worker thread.
  mapper.beginEvent(1);

  EXPECT_GE(mapper.hostDataCapacity(), HostTrackDataMapper::kDefaultExpectedTracks);
  EXPECT_LE(mapper.hostDataCapacity(), HostTrackDataMapper::kDefaultMaxRetainedTrackCapacity);
  EXPECT_GE(mapper.gpuToIndexRetainedCapacity(), HostTrackDataMapper::kDefaultExpectedTracks);
  EXPECT_LE(mapper.gpuToIndexRetainedCapacity(), HostTrackDataMapper::kDefaultMaxRetainedTrackCapacity);
  EXPECT_GE(mapper.g4idToGpuIdRetainedCapacity(), HostTrackDataMapper::kDefaultExpectedTracks);
  EXPECT_LE(mapper.g4idToGpuIdRetainedCapacity(), HostTrackDataMapper::kDefaultMaxRetainedTrackCapacity);
}

TEST(HostTrackDataMapper, LargeEventCapacityIsReleasedBeforeNextDefaultEvent)
{
  HostTrackDataMapper mapper;
  constexpr size_t largeEventTracks = HostTrackDataMapper::kDefaultMaxRetainedTrackCapacity + 1;

  // Rare large events are allowed to grow beyond the default retained capacity.
  // This keeps correctness for pathological showers; the reserve is not a hard cap.
  mapper.beginEvent(1, largeEventTracks);
  EXPECT_GE(mapper.hostDataCapacity(), largeEventTracks);
  EXPECT_GE(mapper.gpuToIndexRetainedCapacity(), largeEventTracks);
  EXPECT_GE(mapper.g4idToGpuIdRetainedCapacity(), largeEventTracks);

  // The next default-sized event should release that oversized storage before
  // reserving the normal capacity again, reducing long-lived worker RSS.
  mapper.beginEvent(2);
  EXPECT_LE(mapper.hostDataCapacity(), HostTrackDataMapper::kDefaultMaxRetainedTrackCapacity);
  EXPECT_LE(mapper.gpuToIndexRetainedCapacity(), HostTrackDataMapper::kDefaultMaxRetainedTrackCapacity);
  EXPECT_LE(mapper.g4idToGpuIdRetainedCapacity(), HostTrackDataMapper::kDefaultMaxRetainedTrackCapacity);

  // After shrinking, the mapper must still be fully usable for new entries.
  auto &data = mapper.create(/*gpuId*/ 7u, /*useNewId=*/false);
  EXPECT_EQ(data.gpuId, 7u);
  EXPECT_EQ(data.g4id, 7);
  EXPECT_TRUE(mapper.contains(7u));
}

TEST(HostTrackDataMapper, CreateAndLookupReturnStableSlot)
{
  HostTrackDataMapper mapper;
  mapper.beginEvent(1, 8);

  // create(..., false) represents a CPU-born track entering the GPU: its GPU ID
  // is the original G4 track ID, and both maps should point back to one slot.
  auto &data = mapper.create(/*gpuId*/ 42u, /*useNewId=*/false);
  EXPECT_EQ(data.gpuId, 42u);
  EXPECT_EQ(data.g4id, 42);
  EXPECT_TRUE(mapper.contains(42u));

  uint64_t gotGpu{};
  EXPECT_TRUE(mapper.getGPUId(42, gotGpu));
  EXPECT_EQ(gotGpu, 42u);

  // No extra insertion happened, so get() must return the exact same vector slot.
  auto &same = mapper.get(42u);
  EXPECT_EQ(&data, &same);
}

TEST(HostTrackDataMapper, RemoveTrackSwapErasesLiveSlotAndReverseMap)
{
  HostTrackDataMapper mapper;
  mapper.beginEvent(1, 8);

  auto &first  = mapper.create(1u, false);
  auto &second = mapper.create(2u, false);
  EXPECT_TRUE(mapper.contains(1u));
  EXPECT_TRUE(mapper.contains(2u));
  EXPECT_EQ(first.g4id, 1);
  EXPECT_EQ(second.g4id, 2);

  // Removing a non-last vector element uses swap-erase. The moved survivor must
  // keep a correct gpuId -> vector-slot entry after its index changes.
  mapper.removeTrack(1u);
  EXPECT_FALSE(mapper.contains(1u));
  EXPECT_TRUE(mapper.contains(2u));

  // removeTrack() means the track is done, so both the live slot and reverse map
  // are erased. A later query falls back to gpuId == g4id.
  uint64_t got{};
  EXPECT_FALSE(mapper.getGPUId(1, got));
  EXPECT_EQ(got, 1u);

  EXPECT_TRUE(mapper.getGPUId(2, got));
  EXPECT_EQ(got, 2u);
  auto &survivor = mapper.get(2u);
  EXPECT_EQ(survivor.g4id, 2);
  EXPECT_EQ(survivor.gpuId, 2u);

  // Removing an already-absent track is part of the cleanup contract and must be harmless.
  EXPECT_NO_THROW(mapper.removeTrack(123456u));
}

TEST(HostTrackDataMapper, RetireToCPUCanReactivateWithPreservedReverseMap)
{
  HostTrackDataMapper mapper;
  mapper.beginEvent(1, 8);

  // A CPU-born track that leaves the GPU temporarily loses its live HostTrackData
  // slot, but it keeps the reverse map so a future GPU handoff reuses the same ID.
  auto &data = mapper.create(/*gpuId*/ 10u, /*useNewId=*/false);
  EXPECT_EQ(data.g4id, 10);
  EXPECT_TRUE(mapper.contains(10u));

  mapper.retireToCPU(10u);
  EXPECT_FALSE(mapper.contains(10u));

  uint64_t gotGpu{};
  EXPECT_TRUE(mapper.getGPUId(/*g4id*/ 10, gotGpu));
  EXPECT_EQ(gotGpu, 10u);

  // Reactivation with an existing reverse-map entry must recreate the live slot
  // without changing the preserved ID relationship.
  auto &revived = mapper.activateForGPU(/*gpuId*/ 10u, /*g4id*/ 10, /*haveReverse*/ true);
  EXPECT_TRUE(mapper.contains(10u));
  EXPECT_EQ(revived.gpuId, 10u);
  EXPECT_EQ(revived.g4id, 10);

  // A second activation for an already-live track is a no-op and returns the same slot.
  auto &same = mapper.activateForGPU(10u, 10, true);
  EXPECT_EQ(&same, &revived);

  // A first activation with no reverse-map entry should create both the live slot
  // and the reverse mapping in one pass.
  mapper.beginEvent(2, 8);
  auto &created = mapper.activateForGPU(/*gpuId*/ 77u, /*g4id*/ 77, /*haveReverse*/ false);
  EXPECT_EQ(created.gpuId, 77u);
  EXPECT_EQ(created.g4id, 77);
  EXPECT_TRUE(mapper.contains(77u));
  EXPECT_TRUE(mapper.getGPUId(77, gotGpu));
  EXPECT_EQ(gotGpu, 77u);
}

TEST(HostTrackDataMapper, GPUBornTrackReactivationPreservesSyntheticG4Id)
{
  HostTrackDataMapper mapper;
  mapper.beginEvent(1, 8);

  // GPU-born secondaries get synthetic decreasing G4 IDs. If they later return to
  // CPU and are handed back to the GPU, reproducibility requires preserving that ID.
  auto &born           = mapper.create(/*gpuId*/ 555u, /*useNewId=*/true);
  const int originalG4 = born.g4id;
  EXPECT_EQ(originalG4, std::numeric_limits<int>::max());

  mapper.retireToCPU(555u);
  EXPECT_FALSE(mapper.contains(555u));

  auto &revived = mapper.activateForGPU(/*gpuId*/ 555u, /*g4id*/ originalG4, /*haveReverse*/ true);
  EXPECT_EQ(revived.g4id, originalG4);
  EXPECT_EQ(revived.gpuId, 555u);
  EXPECT_TRUE(mapper.contains(555u));

  uint64_t gotGpu{};
  EXPECT_TRUE(mapper.getGPUId(originalG4, gotGpu));
  EXPECT_EQ(gotGpu, 555u);
}

TEST(HostTrackDataMapper, GetGPUIdFallsBackToG4IdForUnknownTracks)
{
  HostTrackDataMapper mapper;
  mapper.beginEvent(1, 8);

  // Unknown G4 IDs are CPU-born by convention, so getGPUId() returns false while
  // still giving the caller gpuId == g4id as the handoff ID to use.
  uint64_t gpuId{};
  EXPECT_FALSE(mapper.getGPUId(42, gpuId));
  EXPECT_EQ(gpuId, 42u);

  // Once the track is created, the same lookup becomes an existing reverse-map hit.
  mapper.create(42u, false);
  EXPECT_TRUE(mapper.contains(42u));
  EXPECT_TRUE(mapper.getGPUId(42, gpuId));
  EXPECT_EQ(gpuId, 42u);
}

namespace {
// GPU-born track IDs are random 64-bit numbers; IDs at or below INT_MAX are Geant4 IDs of tracks from the CPU.
constexpr uint64_t kGPUBorn = UINT64_C(0xc000000000000001);
constexpr int kMaxG4Id      = std::numeric_limits<int>::max();
} // namespace

TEST(HostTrackDataMapper, TracksWithoutHostDataGetTheirOwnG4Ids)
{
  HostTrackDataMapper mapper;
  mapper.beginEvent(1, 8);

  // A track from the CPU keeps its Geant4 ID, which is also its GPU ID, and so does its CPU parent.
  const auto fromCPU = mapper.getG4Ids(37u, 5u);
  EXPECT_EQ(fromCPU.g4id, 37);
  EXPECT_EQ(fromCPU.g4parentid, 5);

  // GPU-born tracks without HostTrackData get their own IDs. Their steps arrive interleaved, and each track must keep
  // its ID for all its steps.
  const int first  = mapper.getG4Ids(kGPUBorn, 37u).g4id;
  const int second = mapper.getG4Ids(kGPUBorn + 1, 37u).g4id;
  EXPECT_EQ(first, kMaxG4Id);
  EXPECT_EQ(second, kMaxG4Id - 1);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(mapper.getG4Ids(kGPUBorn + 1, 37u).g4id, second);
    EXPECT_EQ(mapper.getG4Ids(kGPUBorn, 37u).g4id, first);
  }
  EXPECT_FALSE(mapper.contains(kGPUBorn)); // an ID, but no HostTrackData

  // Tracks with HostTrackData share the counter, so the two kinds of IDs never collide.
  EXPECT_EQ(mapper.create(kGPUBorn + 2).g4id, kMaxG4Id - 2);
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn + 3, 0u).g4id, kMaxG4Id - 3);

  // The IDs belong to the event.
  mapper.beginEvent(2, 8);
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn + 1, 0u).g4id, kMaxG4Id);
}

TEST(HostTrackDataMapper, ParentIdsMatchTheParentsOwnG4Id)
{
  HostTrackDataMapper mapper;
  mapper.beginEvent(1, 8);

  // Primaries and parents from the CPU.
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn, 0u).g4parentid, 0);
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn + 1, 5u).g4parentid, 5);

  // A parent with HostTrackData.
  const int withHostData = mapper.create(kGPUBorn + 2).g4id;
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn + 3, kGPUBorn + 2).g4parentid, withHostData);

  // A parent without HostTrackData that is seen after its child: it keeps the ID the child gave it, and its own parent
  // ID is resolved when it is first seen itself.
  const auto child  = mapper.getG4Ids(kGPUBorn + 4, kGPUBorn + 5);
  const auto parent = mapper.getG4Ids(kGPUBorn + 5, kGPUBorn);
  EXPECT_EQ(child.g4parentid, parent.g4id);
  EXPECT_EQ(parent.g4parentid, mapper.getG4Ids(kGPUBorn, 0u).g4id);
  EXPECT_NE(parent.g4id, withHostData);
}

TEST(HostTrackDataMapper, RemovedParentsKeepTheirG4IdsWhenTracksLackHostData)
{
  HostTrackDataMapper mapper;
  mapper.setTracksWithoutHostData(true);
  mapper.beginEvent(1, 8);

  // A GPU-born parent with HostTrackData can end, or go to the CPU, before the steps of its children without
  // HostTrackData are replayed.
  const int ended   = mapper.create(kGPUBorn).g4id;
  const int retired = mapper.create(kGPUBorn + 1).g4id;
  mapper.removeTrack(kGPUBorn);
  mapper.retireToCPU(kGPUBorn + 1);
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn + 2, kGPUBorn).g4parentid, ended);
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn + 3, kGPUBorn + 1).g4parentid, retired);

  // Tracks from the CPU need no entry: their GPU ID is their Geant4 ID.
  mapper.create(7u, /*useNewId=*/false);
  mapper.removeTrack(7u);
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn + 4, 7u).g4parentid, 7);

  // The kept IDs belong to the event: in the next event, the same GPU ID is a new track.
  mapper.beginEvent(2, 8);
  EXPECT_NE(retired, kMaxG4Id);
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn + 1, 0u).g4id, kMaxG4Id);
}

TEST(HostTrackDataMapper, TrackWithoutHostDataGetsItsGPUIdBackAfterTheCPU)
{
  HostTrackDataMapper mapper;
  mapper.beginEvent(1, 8);

  // A GPU-born track without HostTrackData is handed back to the CPU with its Geant4 ID. When it is offloaded again,
  // it must get its GPU ID back: the GPU ID seeds its random numbers.
  const int id = mapper.getG4Ids(kGPUBorn, 0u).g4id;
  mapper.retireToCPU(kGPUBorn);
  uint64_t gpuId{};
  EXPECT_TRUE(mapper.getGPUId(id, gpuId));
  EXPECT_EQ(gpuId, kGPUBorn);
  EXPECT_EQ(mapper.getG4Ids(kGPUBorn, 0u).g4id, id);

  // If the CPU attached user information, it is offloaded with HostTrackData under the same ID.
  auto &promoted = mapper.activateForGPU(kGPUBorn, id, /*haveReverse*/ true);
  EXPECT_EQ(promoted.g4id, id);

  // A track from the CPU needs no entry: getGPUId() falls back to GPU ID == Geant4 ID.
  EXPECT_EQ(mapper.getG4Ids(37u, 0u).g4id, 37);
  mapper.retireToCPU(37u);
  EXPECT_FALSE(mapper.getGPUId(37, gpuId));
  EXPECT_EQ(gpuId, 37u);

  mapper.beginEvent(2, 8);
  EXPECT_FALSE(mapper.getGPUId(id, gpuId));
}
