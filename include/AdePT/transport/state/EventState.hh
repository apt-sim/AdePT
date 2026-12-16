// SPDX-FileCopyrightText: 2024 CERN
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace adept::transport {

struct GPUstate;

// Keep the public transport header independent of the full device-side GPUstate
// definition while still allowing unique_ptr ownership.
struct GPUstateDeleter {
  void operator()(GPUstate *ptr);
};

enum class EventState : unsigned char {
  NewTracksFromG4,
  G4RequestsFlush,
  Inject,
  InjectionCompleted,
  Transporting,
  WaitingForTransportToFinish,
  RequestStepFlush,
  SwappingStepBuffers,
  FlushingSteps,
  StepsFlushed,
  DeviceFlushed
};

} // namespace adept::transport
