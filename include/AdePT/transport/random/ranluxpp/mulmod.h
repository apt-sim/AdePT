// SPDX-FileCopyrightText: 2020 CERN
// SPDX-License-Identifier: LGPL-2.1-or-later

#pragma once

#include "helpers.h"

#include <cstdint>

/// Multiply two 576 bit numbers, stored as 9 numbers of 64 bits each
///
/// \param[in] in1 first factor as 9 numbers of 64 bits each
/// \param[in] in2 second factor as 9 numbers of 64 bits each
/// \param[out] out result with 18 numbers of 64 bits each
__host__ __device__ static void multiply9x9(const uint64_t *in1, const uint64_t *in2, uint64_t *out)
{
  uint64_t next      = 0;
  unsigned nextCarry = 0;

#if defined(__clang__) || defined(__INTEL_COMPILER) || defined(__CUDA_ARCH__)
#pragma unroll
#elif defined(__GNUC__) && __GNUC__ >= 8
// This pragma was introduced in GCC version 8.
#pragma GCC unroll 18
#endif
  for (int i = 0; i < 18; i++) {
    uint64_t current = next;
    unsigned carry   = nextCarry;

    next      = 0;
    nextCarry = 0;

#if defined(__clang__) || defined(__INTEL_COMPILER) || defined(__CUDA_ARCH__)
#pragma unroll
#elif defined(__GNUC__) && __GNUC__ >= 8
// This pragma was introduced in GCC version 8.
#pragma GCC unroll 9
#endif
    for (int j = 0; j < 9; j++) {
      int k = i - j;
      if (k < 0 || k >= 9) continue;

      uint64_t fac1 = in1[j];
      uint64_t fac2 = in2[k];
#if defined(__CUDA_ARCH__)
      // In principle, we could use the "portable" code path with __int128
      // starting from CUDA 11.5, but the math intrinsic is equally easy to
      // write and should work in older versions of CUDA.
      uint64_t lower = fac1 * fac2;
      uint64_t upper = __umul64hi(fac1, fac2);
#elif defined(__SIZEOF_INT128__)
      // disable pedantic warnings, as __int128 is not in the C++ standard
      DISABLE_PEDANTIC_WARNINGS
      unsigned __int128 prod = fac1;
      prod                   = prod * fac2;

      uint64_t upper = prod >> 64;
      uint64_t lower = static_cast<uint64_t>(prod);
      ENABLE_PEDANTIC_WARNINGS
#else
      uint64_t upper1 = fac1 >> 32;
      uint64_t lower1 = static_cast<uint32_t>(fac1);

      uint64_t upper2 = fac2 >> 32;
      uint64_t lower2 = static_cast<uint32_t>(fac2);

      // Multiply 32-bit parts, each product has a maximum value of
      // (2 ** 32 - 1) ** 2 = 2 ** 64 - 2 * 2 ** 32 + 1.
      uint64_t upper   = upper1 * upper2;
      uint64_t middle1 = upper1 * lower2;
      uint64_t middle2 = lower1 * upper2;
      uint64_t lower   = lower1 * lower2;

      // When adding the two products, the maximum value for middle is
      // 2 * 2 ** 64 - 4 * 2 ** 32 + 2, which exceeds a uint64_t.
      unsigned overflow;
      uint64_t middle = add_overflow(middle1, middle2, overflow);
      // Handling the overflow by a multiplication with 0 or 1 is cheaper
      // than branching with an if statement, which the compiler does not
      // optimize to this equivalent code. Note that we could do entirely
      // without this overflow handling when summing up the intermediate
      // products differently as described in the following SO answer:
      //    https://stackoverflow.com/a/51587262
      // However, this approach takes at least the same amount of thinking
      // why a) the code gives the same results without b) overflowing due
      // to the mixture of 32 bit arithmetic. Moreover, my tests show that
      // the scheme implemented here is actually slightly more performant.
      uint64_t overflow_add = overflow * (uint64_t(1) << 32);
      // This addition can never overflow because the maximum value of upper
      // is 2 ** 64 - 2 * 2 ** 32 + 1 (see above). When now adding another
      // 2 ** 32, the result is 2 ** 64 - 2 ** 32 + 1 and still smaller than
      // the maximum 2 ** 64 - 1 that can be stored in a uint64_t.
      upper += overflow_add;

      uint64_t middle_upper = middle >> 32;
      uint64_t middle_lower = middle << 32;

      lower = add_overflow(lower, middle_lower, overflow);
      upper += overflow;

      // This still can't overflow since the maximum of middle_upper is
      //  - 2 ** 32 - 4 if there was an overflow for middle above, bringing
      //    the maximum value of upper to 2 ** 64 - 2.
      //  - otherwise upper still has the initial maximum value given above
      //    and the addition of a value smaller than 2 ** 32 brings it to
      //    a maximum value of 2 ** 64 - 2 ** 32 + 2.
      // (Both cases include the increment to handle the overflow in lower.)
      //
      // All the reasoning makes perfect sense given that the product of two
      // 64 bit numbers is smaller than or equal to
      //     (2 ** 64 - 1) ** 2 = 2 ** 128 - 2 * 2 ** 64 + 1
      // with the upper bits matching the 2 ** 64 - 2 of the first case.
      upper += middle_upper;
#endif

      // Add to current, remember carry.
      current = add_carry(current, lower, carry);

      // Add to next, remember nextCarry.
      next = add_carry(next, upper, nextCarry);
    }

    next = add_carry(next, carry, nextCarry);

    out[i] = current;
  }
}

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
/// Multiply two 576 bit numbers like multiply9x9, row by row in a loop that stays rolled, for a small code footprint
/// on the device
///
/// \param[in] in1 first factor as 9 numbers of 64 bits each
/// \param[in] in2 second factor as 9 numbers of 64 bits each
/// \param[out] out result with 18 numbers of 64 bits each
///
/// The fully unrolled multiply9x9 is about half of the machine code of RanluxppEngineImpl::Advance(). On the GPU,
/// fetching that straight-line code costs more than the arithmetic, so this version multiplies row by row: each pass of
/// a rolled loop adds in1 times one limb of in2 to a running sum. A limb product plus a limb of the running sum plus
/// the carry fits into 128 bits, because (2^64 - 1)^2 + 2 (2^64 - 1) = 2^128 - 1, so each step is one 128-bit
/// multiply-add and the compiler handles the carries inside it: no carry needs a comparison. The array queue hands out
/// the limbs of in2 at its front and takes the finished low limbs of the product at its back, so every array index in
/// the loop body is a compile-time constant and all arrays stay in registers. The result is bitwise identical to
/// multiply9x9.
__device__ static __forceinline__ void multiply9x9_by_rows(const uint64_t *in1, const uint64_t *in2, uint64_t *out)
{
  DISABLE_PEDANTIC_WARNINGS
  using uint128 = unsigned __int128;
  ENABLE_PEDANTIC_WARNINGS

  uint64_t queue[9];      // front: the limbs of in2 not used yet; back: the finished limbs of the product
  uint64_t runningSum[9]; // sum of the rows so far, without its finished limbs
#pragma unroll
  for (int i = 0; i < 9; i++) {
    queue[i]      = in2[i];
    runningSum[i] = 0;
  }
  // One pass per limb of in2: runningSum + in1 * in2Limb. Its lowest limb is finished and goes to the back of the
  // queue; the rest, one limb lower, is the new running sum.
#pragma unroll 1
  for (int row = 0; row < 9; row++) {
    const uint64_t in2Limb      = queue[0];
    uint128 sum                 = static_cast<uint128>(in1[0]) * in2Limb + runningSum[0];
    const uint64_t finishedLimb = static_cast<uint64_t>(sum);
    uint64_t carry              = static_cast<uint64_t>(sum >> 64);
#pragma unroll
    for (int j = 1; j < 9; j++) {
      sum               = static_cast<uint128>(in1[j]) * in2Limb + runningSum[j] + carry;
      runningSum[j - 1] = static_cast<uint64_t>(sum);
      carry             = static_cast<uint64_t>(sum >> 64);
    }
    runningSum[8] = carry;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      queue[k] = queue[k + 1];
    }
    queue[8] = finishedLimb;
  }
  // queue now holds the low 576 bits of the product, runningSum the high 576 bits.
#pragma unroll
  for (int i = 0; i < 9; i++) {
    out[i]     = queue[i];
    out[i + 9] = runningSum[i];
  }
}
#endif

/// Compute a value congruent to mul modulo m less than 2 ** 576
///
/// \param[in] mul product from multiply9x9 with 18 numbers of 64 bits each
/// \param[out] out result with 9 numbers of 64 bits each
///
/// \f$ m = 2^{576} - 2^{240} + 1 \f$
///
/// The result in out is guaranteed to be smaller than the modulus.
__host__ __device__ static void mod_m(const uint64_t *mul, uint64_t *out)
{
  uint64_t r[9];
  // Assign r = t0
  for (int i = 0; i < 9; i++) {
    r[i] = mul[i];
  }

  int64_t c = compute_r(mul + 9, r);

  // To update r = r - c * m, it suffices to know c * (-2 ** 240 + 1)
  // because the 2 ** 576 will cancel out. Also note that c may be zero, but
  // the operation is still performed to avoid branching.

  // c * (-2 ** 240 + 1) in 576 bits looks as follows, depending on c:
  //  - if c = 0, the number is zero.
  //  - if c = 1: bits 576 to 240 are set,
  //              bits 239 to 1 are zero, and
  //              the last one is set
  //  - if c = -1, which corresponds to all bits set (signed int64_t):
  //              bits 576 to 240 are zero and the rest is set.
  // Note that all bits except the last are exactly complimentary (unless c = 0)
  // and the last byte is conveniently represented by c already.
  // Now construct the three bit patterns from c, their names correspond to the
  // assembly implementation by Alexei Sibidanov.

  // c = 0 -> t0 = 0; c = 1 -> t0 = 0; c = -1 -> all bits set (sign extension)
  // (The assembly implementation shifts by 63, which gives the same result.)
  int64_t t0 = c >> 1;

  // c = 0 -> t2 = 0; c = 1 -> upper 16 bits set; c = -1 -> lower 48 bits set
  int64_t t2 = t0 - (c << 48);

  // c = 0 -> t1 = 0; c = 1 -> all bits set; c = -1 -> t1 = 0
  // (The assembly implementation shifts by 63, which gives the same result.)
  int64_t t1 = t2 >> 48;

  unsigned carry = 0;
  {
    uint64_t r_0 = r[0];

    uint64_t out_0 = sub_carry(r_0, c, carry);
    out[0]         = out_0;
  }
  for (int i = 1; i < 3; i++) {
    uint64_t r_i = r[i];
    r_i          = sub_overflow(r_i, carry, carry);

    uint64_t out_i = sub_carry(r_i, t0, carry);
    out[i]         = out_i;
  }
  {
    uint64_t r_3 = r[3];
    r_3          = sub_overflow(r_3, carry, carry);

    uint64_t out_3 = sub_carry(r_3, t2, carry);
    out[3]         = out_3;
  }
  for (int i = 4; i < 9; i++) {
    uint64_t r_i = r[i];
    r_i          = sub_overflow(r_i, carry, carry);

    uint64_t out_i = sub_carry(r_i, t1, carry);
    out[i]         = out_i;
  }
}

/// Combine multiply9x9 and mod_m with internal temporary storage
///
/// \param[in] in1 first factor with 9 numbers of 64 bits each
/// \param[inout] inout second factor and also the output of the same size
///
/// The result in inout is guaranteed to be smaller than the modulus.
__host__ __device__ static void mulmod(const uint64_t *in1, uint64_t *inout)
{
  uint64_t mul[2 * 9] = {0};
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  multiply9x9_by_rows(in1, inout, mul);
#else
  multiply9x9(in1, inout, mul);
#endif
  mod_m(mul, inout);
}

/// Compute base to the n modulo m
///
/// \param[in] base with 9 numbers of 64 bits each
/// \param[out] res output with 9 numbers of 64 bits each
/// \param[in] n exponent
///
/// The arguments base and res may point to the same location.
__host__ __device__ static void powermod(const uint64_t *base, uint64_t *res, uint64_t n)
{
  uint64_t fac[9] = {0};
  fac[0]          = base[0];
  res[0]          = 1;
  for (int i = 1; i < 9; i++) {
    fac[i] = base[i];
    res[i] = 0;
  }

  uint64_t mul[18] = {0};
  while (n) {
    if (n & 1) {
      multiply9x9(res, fac, mul);
      mod_m(mul, res);
    }
    n >>= 1;
    if (!n) break;
    multiply9x9(fac, fac, mul);
    mod_m(mul, fac);
  }
}

// end disabling of -Wpedantic
#if defined(__GNUC__) && !defined(__CUDA_ARCH__)
#pragma GCC diagnostic pop
#endif
