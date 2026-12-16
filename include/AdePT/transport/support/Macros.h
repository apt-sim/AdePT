// SPDX-FileCopyrightText: 2020 CERN
// SPDX-License-Identifier: Apache-2.0

/**
 * @file AdePT/transport/support/Macros.h
 * @brief CopCore global macros
 *
 * @details Compiling mixtures of C/C++ and CUDA or HIP, we run into the cases of compiling for
 * the host and the device. This involves both marking functions as accessible
 * from the host/device/both, as well as (potential) different compile paths
 * when compiling for the host vs for the device. The macros in this file
 * assist this markup process. C/C++, NVIDIA CUDA and AMD HIP are supported.
 *
 * AdePT follows LHCb's Allen project in using macros for host/device/inline functions that match the CUDA keywords.
 */
/**
 * @brief Macro documentation notes
 *
 * `__host__`
 * Marks a function as callable from host code. Without a device compiler this
 * macro expands to nothing.
 *
 * `__device__`
 * Marks a function as callable from device code. Without a device compiler this
 * macro expands to nothing.
 *
 * `__forceinline__`
 * Marks a function to always inline. If not provided by the CUDA or HIP headers, it
 * expands to `inline __attribute__((always_inline))` on host compilers.
 */

#pragma once

/*!
 * \def ADEPT_DEVICE_SOURCE
 *
 * Defined and true if building a HIP or CUDA source file. This is a generic
 * replacement for \c __CUDACC__ .
 */
/*!
 * \def ADEPT_DEVICE_COMPILE
 *
 * Defined and true if building device code in HIP or CUDA. This is a generic
 * replacement for \c __CUDA_ARCH__ .
 */
#if defined(__CUDACC__) || defined(__HIP__)
#define ADEPT_DEVICE_SOURCE 1
#elif defined(__DOXYGEN__)
#define ADEPT_DEVICE_SOURCE 0
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define ADEPT_DEVICE_COMPILE 1
#elif defined(__DOXYGEN__)
#define ADEPT_DEVICE_COMPILE 0
#endif

// Define function keywords if not already present.
#ifndef __host__
#define __host__
#endif

#ifndef __device__
#define __device__
#endif

#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif

// Pragmas to locally suppress -Wpedantic for __int128 or other non-standard extensions
#if defined(__GNUC__) && !defined(__clang__) && !defined(ADEPT_DEVICE_COMPILE)
#define DISABLE_PEDANTIC_WARNINGS _Pragma("GCC diagnostic push") _Pragma("GCC diagnostic ignored \"-Wpedantic\"")
#define ENABLE_PEDANTIC_WARNINGS _Pragma("GCC diagnostic pop")
#elif defined(__clang__) && !defined(ADEPT_DEVICE_COMPILE)
#define DISABLE_PEDANTIC_WARNINGS _Pragma("clang diagnostic push") _Pragma("clang diagnostic ignored \"-Wpedantic\"")
#define ENABLE_PEDANTIC_WARNINGS _Pragma("clang diagnostic pop")
#else
#define DISABLE_PEDANTIC_WARNINGS
#define ENABLE_PEDANTIC_WARNINGS
#endif
