// SPDX-FileCopyrightText: 2020 CERN
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file VariableSizeObjAllocator.h
 * @brief Backend-aware allocator for variable size objects
 * @author Andrei Gheata (andrei.gheata@cern.ch).
 *
 * @details A standard allocator providing allocate/deallocate interface
 * for VariableSizeObj objects. Specializations are provided for the CPU and for the device (CUDA or HIP).
 */

#include <cstddef>
#include <iostream>
#include <new>
#include <stdexcept>

#include <AdePT/transport/support/Global.h>

namespace copcore {

template <class T, BackendType backend>
class VariableSizeObjAllocator {};

#ifdef ADEPT_DEVICE_SOURCE

/** @brief Partial variable-size allocator specialization for the device backend (CUDA or HIP) */
template <class T>
class VariableSizeObjAllocator<T, BackendType::Device> {
public:
  using value_type = T;

  VariableSizeObjAllocator(std::size_t capacity, int device = 0) : fCapacity(capacity), fDeviceId(device) {}

  VariableSizeObjAllocator() : VariableSizeObjAllocator(0, 0) {}

  VariableSizeObjAllocator(const VariableSizeObjAllocator &) = default;

  template <class U>
  VariableSizeObjAllocator(const VariableSizeObjAllocator<U, BackendType::Device> &other) : fDeviceId(other.device())
  {
  }

  bool operator==(const VariableSizeObjAllocator &other) const { return fDeviceId == other.fDeviceId; }

  bool operator!=(const VariableSizeObjAllocator &other) const { return !(*this == other); }

  template <typename... P>
  value_type *allocate(std::size_t n, const P &...params) const
  {
    int old_device = SetDevice(fDeviceId);

    value_type *result   = nullptr;
    std::size_t obj_size = T::SizeOfAlignAware(fCapacity);
    std::size_t numConstructed{0};

    try {
      ADEPT_DEVICE_API_CALL(MallocManaged(&result, n * obj_size));
      char *buff = (char *)result;

      // Allocate all objects at their aligned positions in the buffer.
      for (; numConstructed < n; ++numConstructed) {
        if (!T::MakeInstanceAt(fCapacity, buff, params...)) {
          throw std::runtime_error{"VariableSizeObjAllocator: object construction was rejected"};
        }
        buff += obj_size;
      }
    } catch (...) {
      while (numConstructed > 0) {
        --numConstructed;
        char *object = reinterpret_cast<char *>(result) + numConstructed * obj_size;
        T::ReleaseInstance(reinterpret_cast<T *>(object));
      }
      if (result) (void)ADEPT_DEVICE_API_SYMBOL(Free)(result);
      (void)ADEPT_DEVICE_API_SYMBOL(SetDevice)(old_device);
      throw;
    }

    SetDevice(old_device);

    return result;
  }

  void deallocate(value_type *ptr, std::size_t n = 0) const
  {
    int old_device       = SetDevice(fDeviceId);
    std::size_t obj_size = T::SizeOfAlignAware(fCapacity);
    char *buff           = (char *)ptr;

    // Call destructor for all allocated objects
    for (auto i = 0; i < n; ++i) {
      T::ReleaseInstance((T *)buff);
      buff += obj_size;
    }

    // Release the memory
    ADEPT_DEVICE_API_CALL(Free(ptr));
    SetDevice(old_device);
  }

  int GetDevice() const { return fDeviceId; }

  void SetCapacity(std::size_t capacity) { fCapacity = capacity; }

private:
  static int SetDevice(int new_device)
  {
    int old_device = -1;
    ADEPT_DEVICE_API_CALL(GetDevice(&old_device));
    ADEPT_DEVICE_API_CALL(SetDevice(new_device));
    return old_device;
  }

  std::size_t fCapacity{0}; ///< Capacity of each VariableSizeObj container
  int fDeviceId{0};         ///< Device id
};
#endif

/** @brief Partial variable-size allocator specialization for the CPU backend */
template <class T>
class VariableSizeObjAllocator<T, BackendType::CPU> {
public:
  using value_type = T;

  VariableSizeObjAllocator(std::size_t capacity, int device = 0) : fCapacity(capacity), fDeviceId(device) {}

  VariableSizeObjAllocator() : VariableSizeObjAllocator(0, 0) {}

  VariableSizeObjAllocator(const VariableSizeObjAllocator &) = default;

  template <class U>
  VariableSizeObjAllocator(const VariableSizeObjAllocator<U, BackendType::CPU> &other) : fDeviceId(other.device())
  {
  }

  bool operator==(const VariableSizeObjAllocator &other) const { return fDeviceId == other.fDeviceId; }

  bool operator!=(const VariableSizeObjAllocator &other) const { return !(*this == other); }

  template <typename... P>
  value_type *allocate(std::size_t n, const P &...params) const
  {
    value_type *result   = nullptr;
    std::size_t obj_size = T::SizeOfAlignAware(fCapacity);
    result               = (value_type *)malloc(n * obj_size);
    if (!result && n > 0) throw std::bad_alloc{};

    std::size_t numConstructed{0};
    try {
      char *buff = (char *)result;

      // Allocate all objects at their aligned positions in the buffer.
      for (; numConstructed < n; ++numConstructed) {
        if (!T::MakeInstanceAt(fCapacity, buff, params...)) {
          throw std::runtime_error{"VariableSizeObjAllocator: object construction was rejected"};
        }
        buff += obj_size;
      }
    } catch (...) {
      while (numConstructed > 0) {
        --numConstructed;
        char *object = reinterpret_cast<char *>(result) + numConstructed * obj_size;
        T::ReleaseInstance(reinterpret_cast<T *>(object));
      }
      free(result);
      throw;
    }

    return result;
  }

  void deallocate(value_type *ptr, std::size_t n = 0) const
  {
    std::size_t obj_size = T::SizeOfAlignAware(fCapacity);
    char *buff           = (char *)ptr;

    // Call destructor for all allocated objects
    for (std::size_t i = 0; i < n; ++i) {
      T::ReleaseInstance((T *)buff);
      buff += obj_size;
    }

    // Release the memory
    free(ptr);
  }

  int GetDevice() const { return fDeviceId; }

  void SetCapacity(std::size_t capacity) { fCapacity = capacity; }

private:
  std::size_t fCapacity{0}; ///< Capacity of each VariableSizeObj container
  int fDeviceId{0};         ///< Device id
};

} // End namespace copcore
