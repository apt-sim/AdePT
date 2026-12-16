// SPDX-FileCopyrightText: 2023 CERN
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>

namespace adept::transport {
void freeDevice(void *ptr);
void freeMallocHost(void *ptr);
void freeStream(void *stream);
void freeEvent(void *event);

/// Pinned (page-locked) host memory for large buffers: ordinary 2 MB aligned memory pinned with HostRegister.
/// Use it instead of MallocHost for any host buffer larger than a few MB that the GPU reads or writes:
/// on Linux, large MallocHost buffers make the kernel's memory compaction interrupt all CPU cores over and over
/// and cost several percent of throughput. A detailed explanation can be found in ResourceManagement.cuh.
void *allocPinnedHost(std::size_t bytes);
void freePinnedHost(void *ptr);

template <class T>
struct DeviceDeleter {
  void operator()(T *ptr) const { freeDevice(ptr); }
};
template <class T>
struct MallocHostDeleter {
  void operator()(T *ptr) const { freeMallocHost(ptr); }
};

template <class T>
struct PinnedHostDeleter {
  void operator()(T *ptr) const { freePinnedHost(ptr); }
};

/// Owner of a resource of the device runtime: device memory, or a stream or an event through the specializations of
/// DeviceDeleter, or pinned host memory with MallocHostDeleter or PinnedHostDeleter.
template <typename T = void, typename Deleter = DeviceDeleter<T>>
using unique_ptr_device = std::unique_ptr<T, Deleter>;

} // namespace adept::transport
