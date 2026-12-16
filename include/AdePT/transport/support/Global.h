// SPDX-FileCopyrightText: 2020 CERN
// SPDX-License-Identifier: Apache-2.0

/**
 * @file AdePT/transport/support/Global.h
 * @brief CopCore global macros and types
 */

#pragma once

#include <cstdio>
#include <type_traits>
#include <AdePT/transport/support/Macros.h>

#include <AdePT/transport/support/Portability.hh>

#ifdef ADEPT_DEVICE_SOURCE
// Compiling with nvcc or hip-clang
#define COPCORE_IMPL device
#else
#define COPCORE_IMPL cxx
#endif

namespace copcore {

/** @brief Backend types enumeration */
enum BackendType { CPU = 0, Device };

/** @brief Trigger a runtime error depending on the backend */
#if defined(__HIP__)
// clang also checks __device__ bodies in the host pass: overload on the execution space instead of the pass
[[noreturn]] inline __host__ void Exception(const char *message)
{
  throw std::runtime_error(message);
}
[[noreturn]] inline __device__ void Exception(const char *message)
{
  printf("Exception: %s\n", message);
  ADEPT_DEVICE_TRAP();
}
#define COPCORE_EXCEPTION(message) ::copcore::Exception(message)
#elif !defined(ADEPT_DEVICE_COMPILE)
#define COPCORE_EXCEPTION(message) throw std::runtime_error(message)
#else
#define COPCORE_EXCEPTION(message)      \
  do {                                  \
    printf("Exception: %s\n", message); \
    ADEPT_DEVICE_TRAP();                \
  } while (0)
#endif

/** @brief Get number of SMs on the current device */
#ifndef ADEPT_DEVICE_SOURCE
static inline int get_num_SMs()
{
  return 0;
}
#else
static inline int get_num_SMs()
{
  int deviceId, numSMs;
  ADEPT_DEVICE_API_CALL(GetDevice(&deviceId));
#if defined(__HIP__)
  ADEPT_DEVICE_API_CALL(DeviceGetAttribute(&numSMs, hipDeviceAttributeMultiprocessorCount, deviceId));
#else
  ADEPT_DEVICE_API_CALL(DeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, deviceId));
#endif
  return numSMs;
}
#endif

} // End namespace copcore
