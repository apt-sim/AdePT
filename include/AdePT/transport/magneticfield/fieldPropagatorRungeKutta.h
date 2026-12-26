// SPDX-FileCopyrightText: 2020 CERN
// SPDX-License-Identifier: Apache-2.0

// Author: J. Apostolakis  15 Nov 2021

#pragma once

#include <AdePT/AdePTBuildFlags.hh>

#include <VecGeom/base/Vector3D.h>

#include "fieldConstants.h" // For kB2C factor with units

#include <AdePT/transport/magneticfield/OffsetMagneticField.h>
#include <AdePT/transport/magneticfield/RkIntegrationDriver.h>
#include <AdePT/transport/tracks/SafetyCache.cuh>

#include <VecGeom/navigation/NavigationState.h>

#include <type_traits>

/// @brief Runge-Kutta propagator in magnetic field
/// @tparam Field_t Field type
/// @tparam RkDriver_t Driver type
/// @tparam Real_t Precision type
/// @tparam Navigator Navigator type
template <class Field_t, class RkDriver_t, typename Real_t, class Navigator>
class fieldPropagatorRungeKutta {
public:
  /// @brief Propagating method attempting to push a particle with the step proposed by physics
  /// @param magneticField Field map
  /// @param kinE Kinetc energy
  /// @param mass Particle mass
  /// @param charge Particle charge
  /// @param physicsStep Step to propagate with
  /// @param safeLength B-field safety depending only on track curvature, from ComputeSafeLength. Arcs outside the
  /// geometry safety are kChordArcFactor times longer, except the first arc of a step that starts on a boundary.
  /// @param position Particle position
  /// @param direction Particle direction
  /// @param[in] current_state Current geometry state
  /// @param[out] next_state Geometry state after propagation
  /// @param[out] hitsurf_index Index of the hit surface (surface model only)
  /// @param[out] propagated Checks if the step was fully propagated
  /// @param safetyCache Cached geometric isotropic safety
  /// @param max_iterations Maximum allowed iterations
  /// @param[out] iterDone Number of iterations performed
  /// @param threadId Thread id
  /// @param verbose Verbosity
  /// @return Length of the step made
  static inline __host__ __device__ double ComputeStepAndNextVolume(
      Field_t const &magneticField, double kinE, double mass, int charge, double physicsStep, double safeLength,
      vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &direction,
      vecgeom::NavigationState const &current_state, vecgeom::NavigationState &next_state, long &hitsurf_index,
      bool &propagated, SafetyCache &safetyCache, const int max_iterations, int &iterDone, int threadId,
      bool verbose = false);
  // Move the track,
  //   updating 'position', 'direction', the next state and returning the length moved.

  // Arc length over which the curved trajectory stays within fieldConstants::deltaChord of the
  // straight line along the current direction. The arcs of ComputeStepAndNextVolume are
  // kChordArcFactor times longer, except the first arc of a step that starts on a boundary.
  static inline __host__ __device__ Real_t ComputeSafeLength(vecgeom::Vector3D<double> &momentumVec,
                                                             vecgeom::Vector3D<Real_t> &BfieldVec, int charge);

  /// Fraction of the longest acceptable arc that a retry requests, as fFractionNextEstimate in Geant4's
  /// G4ChordFinder.
  static constexpr double kChordRetryFraction = 0.98;

  /// Largest fraction of the arc that a second or later retry from the same start requests. A retry scales the arc by
  /// sqrt(deltaChord / distance): it assumes that the chord distance grows with the square of the arc length (twice the
  /// arc, four times the distance), which holds for arcs well below half a turn. Towards half a turn, the most that an
  /// arc outside the geometry safety turns (see kTurnCapFraction), the distance grows more slowly, and that rule then
  /// shortens the arc by only a few per cent per retry.
  static constexpr double kRepeatedRetryFraction = 0.5;

  /// Outside the geometry safety, no arc turns by more than half a turn about the field (the turn cap, see the
  /// implementation), unless the helix of the track is narrower than deltaIntersection. A longer arc is integrated
  /// again with kTurnCapFraction of half a turn (0.45 turns) at the largest turning rate found in the call, and every
  /// later arc of the call is limited to that length.
  static constexpr double kTurnCapFraction = 0.9;

  /// sqrt(3.2): length of the arcs integrated outside the geometry safety, in units of safeLength. Along an arc of
  /// safeLength the track moves deltaChord away from its starting direction, but the chord of that arc stays within
  /// deltaChord / 4 of the track (on a circle, s^2 / 2R against s^2 / 8R). Both distances grow with the square of the
  /// arc length, so an arc sqrt(4 * 0.8) = sqrt(3.2) times longer has its chord 0.8 deltaChord from the track. The
  /// chord check retries any chord at deltaChord or farther, so this margin lets the curvature grow by 25 % along a
  /// step before a retry is needed.
  static constexpr double kChordArcFactor = 1.7888543819998317;

  /// Most refinements of boundary crossings in one call, besides the one aimed at the surface (HermiteAimedArc). Beyond
  /// them, the crossing found on the chord is accepted, also when its estimated distance from the track is above
  /// deltaIntersection.
  static constexpr int kMaxCrossingRefinements = 3;

protected:
  /// @brief Estimated largest distance between an arc and its chord
  /// @details A circular arc whose tangent makes the angle phi with its chord of length c lies at most
  /// c tan(phi/2) / 2 from the chord, with tan(phi/2) = sin(phi) / (1 + cos(phi)). Using the larger of the two end
  /// tangents makes the estimate exact for circles. In a varying field it is an estimate, as Geant4's chord distance
  /// is. If a tangent is at 90 degrees or more to the chord, half the arc length is returned instead, which bounds
  /// the distance of any arc: every point of it lies within half its length of one of its ends. The estimate never
  /// exceeds that bound.
  /// @param startDirection Unit tangent at the start of the arc
  /// @param endDirection Unit tangent at the end of the arc
  /// @param chordDir Unit direction of the chord
  /// @param chordLen Length of the chord
  /// @param arcLength Length of the arc
  /// @return Estimated largest distance between the arc and its chord
  static inline __host__ __device__ double ChordDistance(const vecgeom::Vector3D<double> &startDirection,
                                                         const vecgeom::Vector3D<double> &endDirection,
                                                         const vecgeom::Vector3D<double> &chordDir, double chordLen,
                                                         double arcLength);

  /// @brief Turning rate of the track about a field of squared magnitude @p fieldSq, |q| |B| / p (radians per unit
  /// length). With the squared magnitude of the field across the momentum, it is the curvature of the track.
  static inline __host__ __device__ double TurnRate(double fieldSq, int charge, double invMomentumMag);

  // True if the navigator has its own CrossedSurfaceNormal (the fake navigators of the host unit tests do)
  template <class Nav, class = void>
  struct HasCrossedSurfaceNormal : std::false_type {};
  template <class Nav>
  struct HasCrossedSurfaceNormal<Nav, std::void_t<decltype(&Nav::CrossedSurfaceNormal)>> : std::true_type {};

  /// @brief Unit normal, in global coordinates, of the surface that a chord crossed at @p crossing
  /// @details The surface belongs to the daughter entered at the level below the current volume, or to the current
  /// volume if the track leaves it. A navigator can provide its own CrossedSurfaceNormal with the same arguments, for
  /// geometries without VecGeom volumes (host tests).
  /// @param crossing Crossing point on the chord
  /// @param current_state State of the volume the chord starts in
  /// @param hit_state State the navigator found at the crossing
  /// @param[out] normal Unit normal of the crossed surface
  /// @return False if the solid reports no valid normal, for assemblies and for the surface model
  static inline __host__ __device__ bool CrossedSurfaceNormal(vecgeom::Vector3D<double> const &crossing,
                                                              vecgeom::NavigationState const &current_state,
                                                              vecgeom::NavigationState const &hit_state,
                                                              vecgeom::Vector3D<double> &normal);

  /// @brief Arc length of the refined arc aimed at the surface crossed by a chord (Hermite aim)
  /// @details The arc from @p x0 (unit tangent @p t0) to @p x1 (tangent @p t1) of length @p arc is approximated by
  /// the cubic Hermite curve through its ends, whose error is of order arc^4 curvature^3 and which follows a varying
  /// field. Newton's method, from the chord's crossing fraction, finds where the curve meets the plane through
  /// @p crossing with normal @p normal. The aim lies beyond it by an overshoot margin that keeps the next chord's
  /// crossing error within @p target: a chord of length s whose distance from the arc is d, crossing the surface the
  /// margin x before its end, has the error 4 (x / s) d. The margin is at most half the rest of the arc and a quarter
  /// of the predicted arc.
  /// @param chordDistance Distance between the arc and its chord
  /// @param[out] aimedArc Arc length to integrate next
  /// @return False if the curve does not approach the plane monotonically, or if the predicted arc does not lie inside
  /// the arc
  static inline __host__ __device__ bool HermiteAimedArc(
      vecgeom::Vector3D<double> const &x0, vecgeom::Vector3D<double> const &t0, vecgeom::Vector3D<double> const &x1,
      vecgeom::Vector3D<double> const &t1, double arc, vecgeom::Vector3D<double> const &crossing,
      vecgeom::Vector3D<double> const &normal, double fraction, double chordDistance, double target, double &aimedArc);

  /// @brief Tangent length of the cubic Hermite curve that follows a circular arc of length @p arc to sixth order in
  /// the turning angle theta between @p t0 and @p t1: arc * 4 tan(theta / 4) / theta (with tangents of length arc, the
  /// error would be of fourth order)
  static inline __host__ __device__ double HermiteTangentLength(vecgeom::Vector3D<double> const &t0,
                                                                vecgeom::Vector3D<double> const &t1, double arc);

  /// @brief Derivative dx/du of the cubic Hermite curve through (x0, h t0) and (x1, h t1), u in [0, 1]
  static inline __host__ __device__ vecgeom::Vector3D<double> HermiteDerivative(vecgeom::Vector3D<double> const &x0,
                                                                                vecgeom::Vector3D<double> const &t0,
                                                                                vecgeom::Vector3D<double> const &x1,
                                                                                vecgeom::Vector3D<double> const &t1,
                                                                                double h, double u);

  /// @brief Length of the cubic Hermite curve from u = 0 to @p u (3-point Gauss-Legendre)
  static inline __host__ __device__ double HermiteLength(vecgeom::Vector3D<double> const &x0,
                                                         vecgeom::Vector3D<double> const &t0,
                                                         vecgeom::Vector3D<double> const &x1,
                                                         vecgeom::Vector3D<double> const &t1, double h, double u);

  static constexpr unsigned int fMaxTrials = 100;
  static constexpr unsigned int Nvar       = 6; // For position (3) and momentum (3) -- invariant
  // Cannot change the energy (or momentum magnitude) -- currently usable only for pure magnetic fields
};

// ----------------------------------------------------------------------------

template <class Field_t, class RkDriver_t, typename Real_t, class Navigator_t>
inline __host__ __device__ Real_t
fieldPropagatorRungeKutta<Field_t, RkDriver_t, Real_t, Navigator_t>::ComputeSafeLength(
    vecgeom::Vector3D<double> &momentumVec, vecgeom::Vector3D<Real_t> &BfieldVec, int charge)
{
  // Curvature of the trajectory, kappa = |dT/ds| = |q| |p x B| / p^2, with T the unit direction and
  // s the arc length. In a uniform field it equals sin^2(alpha) / R, with alpha the angle between p
  // and B and R = p_perp / (|q| B) the helix radius. It is computed in double also when Real_t is
  // float, so that the curvature of a track moving along B stays at double rounding level.
  const double momentumMag2 = momentumVec.Mag2();
  const double curvature    = (momentumMag2 > 0.)
                                  ? fabs(fieldConstants::kB2C * charge) * momentumVec.Cross(BfieldVec).Mag() / momentumMag2
                                  : 0.;

  // Arc length s after which the trajectory has moved deltaChord away from the straight line along
  // its starting direction, from deltaChord = curvature * s^2 / 2. For a track that does not bend
  // (p along B, or no field) the 1e-30 keeps the result finite; it is then far longer than any step.
  return Real_t(sqrt(2.0 * fieldConstants::deltaChord / (curvature + 1.0e-30)));
}

template <class Field_t, class RkDriver_t, typename Real_t, class Navigator_t>
inline __host__ __device__ double fieldPropagatorRungeKutta<Field_t, RkDriver_t, Real_t, Navigator_t>::ChordDistance(
    const vecgeom::Vector3D<double> &startDirection, const vecgeom::Vector3D<double> &endDirection,
    const vecgeom::Vector3D<double> &chordDir, double chordLen, double arcLength)
{
  const double cosStart = startDirection.Dot(chordDir);
  const double cosEnd   = endDirection.Dot(chordDir);
  if (vecgeom::Min(cosStart, cosEnd) <= 0.) return 0.5 * arcLength;

  const double tanHalfStart = startDirection.Cross(chordDir).Mag() / (1. + cosStart);
  const double tanHalfEnd   = endDirection.Cross(chordDir).Mag() / (1. + cosEnd);
  return 0.5 * chordLen * vecgeom::Max(tanHalfStart, tanHalfEnd);
}

template <class Field_t, class RkDriver_t, typename Real_t, class Navigator_t>
inline __host__ __device__ double fieldPropagatorRungeKutta<Field_t, RkDriver_t, Real_t, Navigator_t>::TurnRate(
    double fieldSq, int charge, double invMomentumMag)
{
  return fabs(fieldConstants::kB2C * charge) * invMomentumMag * sqrt(fieldSq);
}

template <class Field_t, class RkDriver_t, typename Real_t, class Navigator_t>
inline __host__ __device__ bool fieldPropagatorRungeKutta<
    Field_t, RkDriver_t, Real_t, Navigator_t>::CrossedSurfaceNormal(vecgeom::Vector3D<double> const &crossing,
                                                                    vecgeom::NavigationState const &current_state,
                                                                    vecgeom::NavigationState const &hit_state,
                                                                    vecgeom::Vector3D<double> &normal)
{
  if constexpr (HasCrossedSurfaceNormal<Navigator_t>::value) {
    return Navigator_t::CrossedSurfaceNormal(crossing, current_state, hit_state, normal);
  } else {
#ifdef ADEPT_USE_SURF
    // No solid normals with the surface model: the refinement uses the chord fraction.
    (void)crossing, (void)current_state, (void)hit_state, (void)normal;
    return false;
#else
    // The chord enters a daughter if the hit state is one level deeper and its parent is the current volume.
    const int level     = current_state.GetLevel();
    const bool entering = hit_state.GetLevel() > level && hit_state.At(level) == current_state.Top();
    // The volume whose solid has the crossed surface, and its global-to-local transformation
    vecgeom::Transformation3D m;
    vecgeom::VPlacedVolume const *owner;
    if (entering) {
      owner = hit_state.At(level + 1);
      hit_state.TopMatrix(level + 1, m);
    } else {
      owner = current_state.Top();
      current_state.TopMatrix(m);
    }
    // An assembly has no solid of its own.
    if (owner == nullptr || owner->IsAssembly()) return false;
    // The solid's normal at the crossing, in its local frame, rotated back to the global frame
    vecgeom::Vector3D<double> localNormal;
    const bool valid  = owner->GetUnplacedVolume()->Normal(m.Transform(crossing), localNormal);
    normal            = m.InverseTransformDirection(localNormal);
    const double mag2 = normal.Mag2();
    if (!valid || !(mag2 > 0.)) return false;
    normal *= 1. / sqrt(mag2);
    return true;
#endif
  }
}

template <class Field_t, class RkDriver_t, typename Real_t, class Navigator_t>
inline __host__ __device__ double fieldPropagatorRungeKutta<
    Field_t, RkDriver_t, Real_t, Navigator_t>::HermiteTangentLength(vecgeom::Vector3D<double> const &t0,
                                                                    vecgeom::Vector3D<double> const &t1, double arc)
{
  // Turning angle between the unit end directions: |t1 - t0| = 2 sin(theta / 2)
  const double theta = 2. * asin(vecgeom::Min(0.5 * (t1 - t0).Mag(), 1.));
  // The curve's midpoint is H(1/2) = (x0 + x1) / 2 + h (t0 - t1) / 8. On a circle of radius R it lies on the circle
  // for h = 4 R tan(theta / 4), that is arc * 4 tan(theta / 4) / theta with arc = R theta. For theta -> 0 this tends
  // to arc, which is returned for tiny angles to avoid 0 / 0.
  return theta > 1.e-6 ? arc * 4. * tan(0.25 * theta) / theta : arc;
}

template <class Field_t, class RkDriver_t, typename Real_t, class Navigator_t>
inline __host__ __device__ vecgeom::Vector3D<double> fieldPropagatorRungeKutta<
    Field_t, RkDriver_t, Real_t, Navigator_t>::HermiteDerivative(vecgeom::Vector3D<double> const &x0,
                                                                 vecgeom::Vector3D<double> const &t0,
                                                                 vecgeom::Vector3D<double> const &x1,
                                                                 vecgeom::Vector3D<double> const &t1, double h,
                                                                 double u)
{
  // Derivatives of the four basis functions of H(u) (see HermiteAimedArc). Those of x0 and x1 differ only in sign.
  const double u2 = u * u;
  return (6 * u2 - 6 * u) * (x0 - x1) + (3 * u2 - 4 * u + 1) * h * t0 + (3 * u2 - 2 * u) * h * t1;
}

template <class Field_t, class RkDriver_t, typename Real_t, class Navigator_t>
inline __host__ __device__ double fieldPropagatorRungeKutta<Field_t, RkDriver_t, Real_t, Navigator_t>::HermiteLength(
    vecgeom::Vector3D<double> const &x0, vecgeom::Vector3D<double> const &t0, vecgeom::Vector3D<double> const &x1,
    vecgeom::Vector3D<double> const &t1, double h, double u)
{
  // The length is the integral of the speed |H'| from 0 to u, which has no closed form. 3-point Gauss-Legendre
  // quadrature: on [-1, 1], the nodes 0 and +-sqrt(3/5) with the weights 8/9 and 5/9 integrate any polynomial up to
  // degree 5 exactly. Mapped to [0, u], the nodes are u/2 and u/2 (1 -+ sqrt(3/5)), and the sum is scaled by u/2. The
  // speed of the curve changes little along it, so this is far more precise than needed.
  constexpr double kGaussNode = 0.7745966692414834; // sqrt(3/5)
  constexpr double kW0 = 8. / 9., kW1 = 5. / 9.;    // weights of the middle node and of the two outer nodes
  const double half = 0.5 * u;
  return half * (kW0 * HermiteDerivative(x0, t0, x1, t1, h, half).Mag() +
                 kW1 * (HermiteDerivative(x0, t0, x1, t1, h, half * (1. - kGaussNode)).Mag() +
                        HermiteDerivative(x0, t0, x1, t1, h, half * (1. + kGaussNode)).Mag()));
}

template <class Field_t, class RkDriver_t, typename Real_t, class Navigator_t>
inline __host__ __device__ bool fieldPropagatorRungeKutta<Field_t, RkDriver_t, Real_t, Navigator_t>::HermiteAimedArc(
    vecgeom::Vector3D<double> const &x0, vecgeom::Vector3D<double> const &t0, vecgeom::Vector3D<double> const &x1,
    vecgeom::Vector3D<double> const &t1, double arc, vecgeom::Vector3D<double> const &crossing,
    vecgeom::Vector3D<double> const &normal, double fraction, double chordDistance, double target, double &aimedArc)
{
  // Cubic Hermite curve, u in [0, 1], the only cubic with H(0) = x0, H(1) = x1, H'(0) = h t0 and H'(1) = h t1:
  //   H(u) = (2u^3 - 3u^2 + 1) x0 + (u^3 - 2u^2 + u) h t0 + (3u^2 - 2u^3) x1 + (u^3 - u^2) h t1
  // Each basis function is 1 for its own end condition and 0 for the other three. The tangents fix only the
  // directions of H' at the ends; their length h is free and chosen to follow a circle (HermiteTangentLength).
  const double h = HermiteTangentLength(t0, t1, arc);
  // The surface is taken as the plane through the crossing with the given normal. The distance of H(u) from it,
  // g(u) = normal . (H(u) - crossing), is the same cubic with the end conditions projected on the normal:
  const double a0 = normal.Dot(x0 - crossing), a1 = h * normal.Dot(t0);
  const double a2 = normal.Dot(x1 - crossing), a3 = h * normal.Dot(t1);
  // The curve crosses the plane in (0, 1), as the chord does: g(0) = a0 and g(1) = a2 have opposite signs. The aim
  // models a track that approaches the plane and crosses it once. That holds if g is monotonic in [0, 1]: with
  // g(u) = ((c3 u + c2) u + a1) u + a0, its slope g'(u) = 3 c3 u^2 + 2 c2 u + a1 keeps its sign at both ends (a1 and
  // a3) and at its extremum, u = -c2 / (3 c3), where g' = a1 + c2 u. Otherwise the track leaves the start away from
  // the plane or turns back to it, as on a large-angle or grazing arc, and can first cross a surface that no chord has
  // met, such as the near face of a thin layer whose far face the chord crossed; or it crosses the plane three times.
  // There is then no aim: the chord fraction refines the arc, as in Geant4.
  const double c3 = 2. * a0 + a1 - 2. * a2 + a3, c2 = -3. * a0 - 2. * a1 + 3. * a2 - a3;
  if (!(a1 * a3 > 0.)) return false;
  if (c3 != 0.) {
    const double extremum = -c2 / (3. * c3);
    if (extremum > 0. && extremum < 1. && !(a1 * (a1 + c2 * extremum) > 0.)) return false;
  }
  double lo = 0., hi = 1., u = fraction;
  // Newton's method for g(u) = 0, u <- u - g(u) / g'(u), from the chord's crossing fraction (g interpolated linearly
  // over the bracket). The crossing stays bracketed: a Newton step leaving the bracket, as it can where g' is small
  // or g bends strongly, is replaced by the middle of the bracket. Newton's method stops once a step would move the aim
  // by less than a thousandth of the target. Further steps only add rounding errors, and one that leaves the bracket
  // by a rounding error would move the aim to its middle. At most four steps: a poor u only gives a poor aim, which
  // costs one more refinement.
  for (int i = 0; i < 4; ++i) {
    const double g = ((c3 * u + c2) * u + a1) * u + a0;
    // g has the sign of a0 before the crossing
    (g * a0 > 0. ? lo : hi) = u;
    const double step       = g / ((3. * c3 * u + 2. * c2) * u + a1);
    if (!(fabs(step) * arc > 1.e-3 * target)) break;
    const double next = u - step;
    u                 = (next > lo && next < hi) ? next : 0.5 * (lo + hi);
  }
  // Arc length up to the crossing: u is not the fraction of the length, since the curve's speed varies along it.
  const double predicted = HermiteLength(x0, t0, x1, t1, h, u);
  if (!(predicted > 0. && predicted < arc)) return false;
  // Aim a little beyond the predicted crossing, so that the next chord surely meets the surface, near its end.
  // The next chord, of the predicted arc, lies chordDistance (predicted / arc)^2 from it. Crossing the surface the
  // margin x before its end, it has the error 4 (x / predicted) nextDistance, which this margin makes target / 2.
  const double ratio           = predicted / arc;
  const double nextDistance    = chordDistance * ratio * ratio;
  const double overshootMargin = target * predicted / (8. * nextDistance + 1.e-300);
  // At most half the rest of the arc and a quarter of the predicted arc
  aimedArc = vecgeom::Min(predicted + vecgeom::Min(overshootMargin, 0.5 * (arc - predicted)), 1.25 * predicted);
  return true;
}

// Determine the step along curved trajectory for charged particles in a field.
//  ( Same name as the navigator method. )

template <class Field_t, class RkDriver_t, typename Real_t, class Navigator_t>
inline __host__ __device__ double fieldPropagatorRungeKutta<Field_t, RkDriver_t, Real_t, Navigator_t>::
    ComputeStepAndNextVolume(Field_t const &magField, double kinE, double mass, int charge, double physicsStep,
                             double safeLength, vecgeom::Vector3D<double> &position,
                             vecgeom::Vector3D<double> &direction, vecgeom::NavigationState const &current_state,
                             vecgeom::NavigationState &next_state, long &hitsurf_index, bool &propagated,
                             SafetyCache &safetyCache, const int max_iterations,
                             int &itersDone, //  useful for now - to monitor and report -- unclear if needed later
                             int index, bool verbose)
{
  double stepDone = 0.0;         ///< step already done
  double remains  = physicsStep; ///< remainder of the step to be done
  constexpr bool inZeroFieldRegion =
      false; // This could be a per-region flag ... - better depend on template parameter?
  if (inZeroFieldRegion) {
#ifdef ADEPT_USE_SURF
    stepDone =
        Navigator_t::ComputeStepAndNextVolume(position, direction, remains, current_state, next_state, hitsurf_index);
#else
    stepDone = Navigator_t::ComputeStepAndNextVolume(position, direction, remains, current_state, next_state);
#endif
    position += stepDone * direction;
    return stepDone;
  }

  // Maximum integration trials
  constexpr int kMaxTrials = 30;
  // Limit for ignoring remainder depending on physics step
  const double tiniest_step = 1.0e-7 * physicsStep;

  const double momentumMag              = sqrt(kinE * (kinE + 2.0 * mass));
  vecgeom::Vector3D<double> momentumVec = momentumMag * direction;

  // The allowed safe move is normally determined by the bending accuracy: an arc whose chord aims at
  // 0.8 deltaChord. It can be enlarged by the geometric safety at the current position. A step that starts on a
  // boundary takes its first arc at safeLength, whose chord lies deltaChord / 4 from the track: a longer first chord
  // leaves the start at a larger angle to the track, so it more often clips the surface just left or meets a surface
  // touching it (thin layers, coincident surfaces), which the handling of tiny boundary steps and the overlap guard
  // below then have to resolve.
  const double chordArcLength = kChordArcFactor * safeLength;
  double maxNextSafeMove =
      vecgeom::Max(current_state.IsOnBoundary() ? double(safeLength) : chordArcLength, safetyCache.SafetyAt(position));
  int chordIters         = 0;   ///< number of iterations for this integration
  Real_t last_good_step  = 0.0; ///< to be reused for next cord iteration
  bool found_end         = false;
  bool continueIteration = false;
  bool fullChord         = false;
  // bool lastWasZero             = false; // Debug only ?  JA 2022.09.05
  const double inv_momentumMag = 1.0 / momentumMag;
  bool safetyRefreshed         = false; ///< safety was already refreshed at the current chord start
  int crossingRefinements      = 0;     ///< boundary crossings refined in this call
  bool aimedRefinement         = false; ///< one of them was aimed at the surface (at most one is)
  double firstChordArc         = 0.;    ///< arc of the first chord of a step starting on a boundary, while refined
  Real_t firstChordHint        = 0.;    ///< step hint that reproduces the integration of that chord
  int chordRetries             = 0;     ///< chord-distance retries in a row from the same start
  double maxTurnRate           = 0.;    ///< largest turning rate about the field found in this call (turn cap)
  bool firstChordAgain         = false; ///< the next integration takes the first chord again, exactly
  double crossingArcEnd        = 0.;    ///< while refining: arc length from the call start to the end of the arc whose
                                        ///< chord met the surface (0 otherwise)

  // State of the chord start: on a boundary only until the track moves, as the navigator pushes off a boundary start.
  vecgeom::NavigationState chordStartState;
  current_state.CopyTo(&chordStartState);

  // Prepare next_state in case we skip navigation inside the safety sphere.
  current_state.CopyTo(&next_state);
  next_state.SetBoundaryState(false);
#if ADEPT_DEBUG_TRACK > 0
  if (verbose) {
    printf("| fieldPropagatorRK start pos {%.19f, %.19f, %.19f} dir {%.19f, %.19f, %.19f} physicsStep %g safety %g "
           "safeLength %g",
           position[0], position[1], position[2], direction[0], direction[1], direction[2], physicsStep,
           safetyCache.SafetyAt(position), safeLength);
    current_state.Print();
  }
#endif

  //  Locate the intersection of the curved trajectory and the boundaries of the current
  //    volume (including daughters).
  do {
    static constexpr double ReduceFactor       = 0.1; ///< Factor to reduce the first step in case of crossing
    static constexpr int ReduceIters           = 6;   ///< Number of reduced step trials to move away from the boundary
    static constexpr double kBoundaryAmbiguity = 10.0 * Navigator_t::kBoundaryPush;

    // Position and momentum at the end of the current arc
    vecgeom::Vector3D<double> endPosition    = position;
    vecgeom::Vector3D<double> endMomentumVec = momentumVec;

    // Reduce the cached safety to the current chord start before testing the
    // proposed chord. The position is updated only after the chord is accepted.
    double safetyAtChordStart = safetyCache.SafetyAt(position);

    // Note: safeArc is not limited by geometry, so after pushing we need to validate that we have not crossed
    double safeArc = vecgeom::Min(remains, maxNextSafeMove);
    // Turn cap (see below): an arc beyond the geometry safety takes at most 0.45 turns at the largest turning rate
    // found in this call. The first chord taken again is exempt: it turned by at most half a turn, and it must end
    // exactly where it did (see below).
    if (maxTurnRate > 0. && !firstChordAgain)
      safeArc =
          vecgeom::Min(safeArc, vecgeom::Max(kTurnCapFraction * copcore::units::kPi / maxTurnRate, safetyAtChordStart));
    firstChordAgain = false;
    // Until a crossing is refined, keep the step hint of this integration, to take the first chord again exactly (see
    // below). Advance tries the whole arc at once in the first integration of a call and starts from the hint
    // otherwise, so in the first integration the arc itself is the hint that reproduces it.
    if (crossingRefinements == 0) firstChordHint = chordIters == 0 ? Real_t(safeArc) : last_good_step;

    Real_t dydx_end[Nvar]; // not reused at the moment, but could be used for FSAL between cord integrations
                           // Integrate the step.
    Real_t arcAdvanced;
    // Largest squared magnitudes of the field and of its component across the momentum that the integration used
    Real_t arcFieldSq[2] = {0., 0.};
    if constexpr (std::is_same<Real_t, double>::value) {
      arcAdvanced = RkDriver_t::Advance(endPosition, endMomentumVec, charge, Real_t(safeArc), magField, dydx_end,
                                        last_good_step, kMaxTrials, chordIters, arcFieldSq);
    } else {
      // Mixed precision: integrate the distance moved since the chord start instead of the
      // absolute position. Float cannot resolve small steps on top of meter-scale coordinates
      // (at r = 1 m neighboring float values are ~1e-4 mm apart), so such steps would be lost.
      // The wrapper adds the chord start back, in double, for every field lookup.
      const OffsetMagneticField<Field_t> offsetField(magField, endPosition);
      vecgeom::Vector3D<double> displacement(0., 0., 0.);
      arcAdvanced = RkDriver_t::Advance(displacement, endMomentumVec, charge, Real_t(safeArc), offsetField, dydx_end,
                                        last_good_step, kMaxTrials, chordIters, arcFieldSq);
      endPosition += displacement;
    }

    //----------------- Get chord
    vecgeom::Vector3D<double> chordDir = endPosition - position; // not yet normalized!
    double chordLen                    = chordDir.Length();
    // Advance can exhaust its trials after partial accepted progress. Use the
    // accepted arc length for bookkeeping, and only reject endpoints that made
    // no progress or cannot form a finite chord.
    if (!(arcAdvanced > 0.0) || !(chordLen > 0.0)) {
      propagated = false;
      break;
    }
    chordDir *= (1.0 / chordLen); // Now the normalized direction of the chord!
    vecgeom::Vector3D<double> endDirection = inv_momentumMag * endMomentumVec;
    // Normalize direction, which is NOT after calling Advance
    endDirection.Normalize();

#if ADEPT_DEBUG_TRACK > 0
    if (verbose) {
      if (chordIters > 0)
        printf("| field_point: pos {%.19f, %.19f, %.19f} dir {%.19f, %.19f, %.19f}\n", position[0], position[1],
               position[2], direction[0], direction[1], direction[2]);
      printf("| Advance #%d: safeArc %g | chordLen %g | reducedSafety %g ", chordIters, safeArc, chordLen,
             safetyAtChordStart);
    }
#endif
    if (safetyAtChordStart <= chordLen && stepDone > 0 && !safetyRefreshed) {
      // The reduced cached safety is not enough for this chord, so refresh the
      // cache at the current chord start before falling back to navigation.
      // A shorter retry from the same chord start reuses the refreshed value.
      safetyAtChordStart = safetyCache.Refresh(position, Navigator_t::ComputeSafety(position, current_state, remains));
      safetyRefreshed    = true;
#if ADEPT_DEBUG_TRACK > 0
      if (verbose) printf("| refreshedSafety %g  ", safetyAtChordStart);
#endif
    }

    // Outside the geometry safety, navigation uses the chord in place of the arc. As in Geant4's G4ChordFinder, the
    // chord is accepted only while its distance from the arc is below deltaChord.
    const bool insideSafety = safetyAtChordStart > chordLen;
    // Turn cap. The checks of a chord below hold for arcs of at most half a turn about the field. Along a longer arc,
    // the track can cross a surface, leave it and cross it again, so that its chord misses the surface, and the Hermite
    // curve of the arc does not follow the track. The turn of an arc is bounded with the largest field that its
    // integration used, at its start and wherever the integration evaluated the field: the field at the ends of the arc
    // does not bound it, as the field can be stronger in between, and a field that the integration does not see does
    // not bend the integrated track either. An arc outside the geometry safety that turns by more than half a turn is
    // integrated again with 0.45 turns at the largest turning rate found in this call, and every later arc of the call
    // is limited to that length (above). A helix narrower than deltaIntersection, of radius curvature / turnRate^2,
    // follows a straight line within the accuracy of a crossing: its arcs are not limited, as those of a track that
    // moves along the field and does not bend.
    double turn = 0.; ///< turn about the field, of a limited arc
    double bend = 0.; ///< bound on the turn of the direction along the arc
    if (!insideSafety) {
      const double turnRate  = TurnRate(double(arcFieldSq[0]), charge, inv_momentumMag);
      const double curvature = TurnRate(double(arcFieldSq[1]), charge, inv_momentumMag);
      bend                   = double(arcAdvanced) * curvature;
      if (2. * curvature >= fieldConstants::deltaIntersection * turnRate * turnRate) {
        maxTurnRate = vecgeom::Max(maxTurnRate, turnRate);
        turn        = double(arcAdvanced) * turnRate;
      }
      if (turn > copcore::units::kPi) {
        current_state.CopyTo(&next_state);
        next_state.SetBoundaryState(false);
        maxNextSafeMove   = kTurnCapFraction * copcore::units::kPi / maxTurnRate;
        continueIteration = true;
        ++chordIters;
#if ADEPT_DEBUG_TRACK > 0
        if (verbose) printf("| arc turns by %g rad, retry with %g\n", turn, maxNextSafeMove);
#endif
        continue;
      }
    }
    const double chordDistance =
        insideSafety ? 0. : ChordDistance(direction, endDirection, chordDir, chordLen, double(arcAdvanced));

    double move;
    if (insideSafety) {
      // The move is safe
      move = chordLen;
    } else if (chordDistance >= fieldConstants::deltaChord) {
      // Retry a shorter arc from the same start, as Geant4 does. For an arc well below half a turn the chord distance
      // grows with the square of the arc length, so this aims just below deltaChord.
      double reducedArc = kChordRetryFraction * double(arcAdvanced) * sqrt(fieldConstants::deltaChord / chordDistance);
      // After a retry that was too far as well, take at most half the arc (see kRepeatedRetryFraction).
      if (chordRetries > 0) reducedArc = vecgeom::Min(reducedArc, kRepeatedRetryFraction * double(arcAdvanced));
      ++chordRetries;
      // As for any arc, the geometry safety may allow a longer one, which then needs no chord check. The comparison
      // uses the requested length: in mixed precision the integrated length can round up above the safety, and a
      // retry at the safety would then repeat the same arc.
      maxNextSafeMove   = safetyAtChordStart < safeArc ? vecgeom::Max(reducedArc, safetyAtChordStart) : reducedArc;
      continueIteration = true;
      ++chordIters;
#if ADEPT_DEBUG_TRACK > 0
      if (verbose) printf("| chordDistance %g above deltaChord, retry with %g\n", chordDistance, maxNextSafeMove);
#endif
      continue;
    } else {
      // The move is not safe.
      // We need to check if the arc actually crosses any boundary along the chord and within chordLen
#if ADEPT_DEBUG_TRACK > 0
      if (verbose)
        printf("\n| +++  ComputeStepAndNextVolume pos {%.17f, %.17f, %.17f} chordDir {%.17f, %.17f, %.17f} "
               "chordLen %g\n",
               position[0], position[1], position[2], chordDir[0], chordDir[1], chordDir[2], chordLen);
#endif

#ifdef ADEPT_USE_SURF
      move = Navigator_t::ComputeStepAndNextVolume(position, chordDir, chordLen, chordStartState, next_state,
                                                   hitsurf_index);
#else
      move = Navigator_t::ComputeStepAndNextVolume(position, chordDir, chordLen, chordStartState, next_state);
#endif
    }

    chordRetries = 0; // the chord was accepted

    // lastWasZero &= chordIters < ReduceIters;

    // The navigator flags every surface it hits. Without a flag the chord is complete, even if the returned distance is
    // slightly shorter: on a surface VecGeom subtracts its boundary push from the limit and adds it back, which can
    // round one ULP below the limit.
    fullChord = (move >= chordLen) || !next_state.IsOnBoundary();
    if (fullChord) {
      // No boundary hit along the chord -> update
      // Note: the arc may have actually hit a corner, but this is accepted within the sagita error
      // which is accounted for by chordLen
      position    = endPosition;
      momentumVec = endMomentumVec;

      direction = endDirection;
      move      = arcAdvanced; // curvedStep
      chordStartState.SetBoundaryState(false);
#if ADEPT_DEBUG_TRACK > 0
      if (verbose) printf("| full chord advance %g ", arcAdvanced);
#endif

      // A safety-enlarged arc does not enlarge the curvature allowance for the next arc.
      maxNextSafeMove = vecgeom::Max(chordArcLength, safetyCache.SafetyAt(position));
      // A refined arc whose chord meets no surface ends short of the surface met by the chord of the longer arc that
      // was refined. An arc aimed at a curved surface can end well short of it, as the track can meet the tangent plane
      // long before the surface. As in Geant4's locators, the next arc ends where the longer arc ended, so that its
      // chord covers the rest of the track that the longer chord found crossing the surface. A full-sized arc from here
      // could pass a small volume met by the longer chord, with a chord that misses it.
      if (crossingArcEnd > 0.) {
        const double rest = crossingArcEnd - (stepDone + double(arcAdvanced));
        if (rest > kBoundaryAmbiguity) maxNextSafeMove = rest;
        crossingArcEnd = 0.;
      }
      safetyRefreshed   = false;
      continueIteration = true;
    } else if (firstChordArc > 0. && stepDone == 0 && current_state.IsOnBoundary() &&
               (move < 0.5 * chordLen || move <= kBoundaryAmbiguity) && chordIters + 1 < max_iterations) {
      // A refined chord meets the surface being refined near its end. If a refined chord of the first chord of a step
      // that starts on a boundary meets a surface in the first half of its length, or within kBoundaryAmbiguity, it
      // found another surface right next to the boundary just crossed: the face of a volume that overlaps by
      // nanometres, or by a fraction of a nanometre as volumes placed with rounding errors do. Stopping there, the
      // next steps would shuttle the track between the overlapping volumes. This is checked before the tiny-boundary
      // handling below, which would otherwise accept such a crossing. The first chord is integrated again, with the
      // same arc and step hint, so that it ends exactly where it did, and its crossing is accepted as found, as
      // without refinement: it carries the track out of the overlap.
      current_state.CopyTo(&next_state);
      next_state.SetBoundaryState(false);
      maxNextSafeMove     = firstChordArc;
      last_good_step      = firstChordHint;
      firstChordAgain     = true;
      firstChordArc       = 0.;
      crossingArcEnd      = 0.;
      crossingRefinements = kMaxCrossingRefinements + 1; // no further refinement, aimed or not
      continueIteration   = true;
      ++chordIters;
#if ADEPT_DEBUG_TRACK > 0
      if (verbose) printf("| refined chord met another surface at %g: first chord again, unrefined\n", move / chordLen);
#endif
      continue;
    } else if (stepDone == 0 && current_state.IsOnBoundary() && next_state.IsOnBoundary() &&
               move <= kBoundaryAmbiguity) {
      // A first chord step that immediately reports a boundary while already on
      // a boundary is ambiguous: the chord may touch a tolerance surface even if
      // the physical direction stays in the current volume. Probe once along the
      // physical direction before accepting the chord result.
      // The probe is also bounded by this RK chord so any accepted
      // distance stays inside the integrated endpoint used for the
      // chord interpolation below.
      const double directionProbeLimit = vecgeom::Min(chordLen, vecgeom::Min(remains, kBoundaryAmbiguity));

      vecgeom::NavigationState directionState;
      current_state.CopyTo(&directionState);
      directionState.SetBoundaryState(false);

#ifdef ADEPT_USE_SURF
      long directionHitsurfIndex = hitsurf_index;
      const double directionMove = Navigator_t::ComputeStepAndNextVolume(
          position, direction, directionProbeLimit, current_state, directionState, directionHitsurfIndex);
#else
      const double directionMove = Navigator_t::ComputeStepAndNextVolume(position, direction, directionProbeLimit,
                                                                         current_state, directionState);
#endif
      const bool directionHit          = directionState.IsOnBoundary();
      const bool directionTiny         = directionHit && directionMove <= kBoundaryAmbiguity;
      const bool directionStateChanged = !directionState.HasSamePathAsOther(current_state);

      if (!directionTiny) {
        // Chord-only boundary artifact: do not accept the chord state. Retry the
        // field integration with a shorter arc so the next chord is less likely
        // to clip the nearby surface.
        current_state.CopyTo(&next_state);
        next_state.SetBoundaryState(false);
        move              = 0.;
        maxNextSafeMove   = ReduceFactor * arcAdvanced;
        continueIteration = chordIters < ReduceIters;
#if ADEPT_DEBUG_TRACK > 0
        if (verbose) printf("| TINY CHORD ARTIFACT reducedAdvance %g continue %d", maxNextSafeMove, continueIteration);
#endif
      } else if (directionMove <= Navigator_t::kBoundaryPush) {
        // Both chord and physical direction report a boundary at the push scale.
        // Treat a clean state change as a zero-length relocation/backscatter,
        // matching the navigator contract without fabricating travelled length.
        if (directionStateChanged) {
          directionState.CopyTo(&next_state);
#ifdef ADEPT_USE_SURF
          hitsurf_index = directionHitsurfIndex;
#endif
#if ADEPT_DEBUG_TRACK > 0
          if (verbose) {
            printf("| DIRECTION-RESOLVED ZERO-LENGTH BOUNDARY RELOCATION hitting ");
            next_state.Print();
          }
#endif
        } else {
          current_state.CopyTo(&next_state);
          next_state.SetBoundaryState(false);
          maxNextSafeMove = ReduceFactor * arcAdvanced;
#if ADEPT_DEBUG_TRACK > 0
          if (verbose) printf("| UNRESOLVED TINY BOUNDARY AMBIGUITY");
#endif
        }
        move              = 0.;
        continueIteration = !directionStateChanged && chordIters < ReduceIters;
      } else {
        // The boundary is inside the ambiguity band, but it is still farther than
        // the navigator push. If the chord itself only clipped the tolerance
        // surface at push scale, preserve the physical-direction crossing that
        // resolved the ambiguity instead and keep the position on that same ray.
        const bool useDirectionProbePath = move <= Navigator_t::kBoundaryPush;
        if (useDirectionProbePath) {
          directionState.CopyTo(&next_state);
#ifdef ADEPT_USE_SURF
          hitsurf_index = directionHitsurfIndex;
#endif
          move = directionMove;
          position += move * direction;
        } else {
          double fraction = vecgeom::Max(move / chordLen, 0.);
          position += move * chordDir;
          direction   = direction * (1.0 - fraction) + endDirection * fraction;
          direction   = direction.Unit();
          momentumVec = momentumMag * direction;
        }
#if ADEPT_DEBUG_TRACK > 0
        if (verbose) {
          printf("| finite tiny boundary crossing %g hitting ", move);
          next_state.Print();
        }
#endif
        continueIteration = false;
      }
    } else {
      // A boundary is on the way at non-zero distance
      assert(next_state.IsOnBoundary());
      // assert( linearStep == chordLen );

      double fraction = vecgeom::Max(move / chordLen, 0.); // linearStep

      // The chord meets the surface at the fraction f of its length. There, a circular arc lies 4 f (1 - f) times the
      // chord distance away from the chord, which estimates how far the crossing point found on the chord is from the
      // track. As in Geant4, the crossing is accepted within deltaIntersection. Otherwise the arc is integrated again
      // from the same start, shorter, so that its chord ends close to the surface (a refinement). Once per call, its
      // length is aimed at the surface (HermiteAimedArc). Otherwise, and where the aim does not apply, it is set by the
      // chord fraction, which shortens the arc on every pass. A repeated aim would not: on a large-angle chord the
      // Hermite curve is coarse, and the aim can land past the surface on every pass. The aimed refinement does not
      // count against kMaxCrossingRefinements, so a failed aim costs one pass and leaves all chord-fraction
      // refinements. The refined chord meets the surface close to its end, where f (1 - f) is small, or it ends short
      // of the surface; the next arc then ends where the arc that was refined ended, and its chord meets the surface
      // near its start. A refinement therefore starts only while the iteration limit leaves two more passes, for the
      // refined arc and for the chord after it; otherwise a refined arc ending short of the surface would end the call
      // there, without a boundary. It also starts at most kMaxCrossingRefinements times per call (besides the aimed
      // one), and only while the refined arc is longer than kBoundaryAmbiguity. When a limit stops the refinement, the
      // crossing on the chord is accepted even if its estimated distance from the track is above deltaIntersection.
      // This happens mostly at shallow crossings, where a refinement gains less.
      const double intersectionError    = 4. * fraction * (1. - fraction) * chordDistance;
      double refinedArc                 = fraction * double(arcAdvanced);
      const bool firstChordFromBoundary = stepDone == 0 && current_state.IsOnBoundary();

      if (intersectionError > fieldConstants::deltaIntersection && chordIters + 2 < max_iterations &&
          crossingRefinements < kMaxCrossingRefinements + int(aimedRefinement) && refinedArc > kBoundaryAmbiguity) {
        const vecgeom::Vector3D<double> crossing = position + move * chordDir;
        vecgeom::Vector3D<double> normal;
        double aimedArc;
        // The aim applies to arcs that turn by at most half a turn about the field, as all arcs that reach a crossing
        // do (turn cap, above). On a longer arc, as on a helix narrower than deltaChord, whose arcs no chord check
        // shortens, the track can cross the surface, leave it and cross it again, where the Hermite curve does not: the
        // chord of an arc aimed past these crossings would miss the surface, and the track would skip them. The aim
        // also needs an arc that bends one way. An arc whose direction turns by less than half the bound on its turn
        // (bend) bends back, as where the field reverses inside it, where the track can cross the surface three times
        // as well, or passes a field much stronger than at its ends. Both are refined at the chord fraction. Along a
        // helix of up to half a turn, the direction turns by at least 2 / pi of that bound, and the aim applies.
        assert(turn <= copcore::units::kPi);
        const double netTurn = 2. * asin(vecgeom::Min(0.5 * (endDirection - direction).Mag(), 1.));
        if (!aimedRefinement && netTurn >= 0.5 * bend) {
          if (CrossedSurfaceNormal(crossing, current_state, next_state, normal) &&
              HermiteAimedArc(position, direction, endPosition, endDirection, double(arcAdvanced), crossing, normal,
                              fraction, chordDistance, fieldConstants::deltaIntersection, aimedArc) &&
              aimedArc > kBoundaryAmbiguity) {
            refinedArc      = aimedArc;
            aimedRefinement = true;
          }
        }
        // Kept, with firstChordHint, to integrate this chord again exactly as now, should a refined chord meet another
        // surface (see above).
        if (crossingRefinements == 0 && firstChordFromBoundary) firstChordArc = safeArc;
        // A refined arc ending short of the surface is followed by an arc ending where this one ends (see above).
        crossingArcEnd = stepDone + double(arcAdvanced);
        current_state.CopyTo(&next_state);
        next_state.SetBoundaryState(false);
        maxNextSafeMove   = refinedArc;
        continueIteration = true;
        ++crossingRefinements;
        ++chordIters;
#if ADEPT_DEBUG_TRACK > 0
        if (verbose)
          printf("| crossing %g from the track, above deltaIntersection: retry with %g\n", intersectionError,
                 refinedArc);
#endif
        continue;
      }

      // Use the intersection point of the chord with the surface. Its estimated distance from the track is within
      // deltaIntersection unless one of the limits above stopped the refinement, or the first chord of a step that
      // starts on a boundary was taken again.

      // Primitive approximation of end direction and linearStep to the crossing point ...
      position += move * chordDir; // linearStep
      direction   = direction * (1.0 - fraction) + endDirection * fraction;
      direction   = direction.Unit();
      momentumVec = momentumMag * direction;
#if ADEPT_DEBUG_TRACK > 0
      if (verbose) {
        printf("| linear step to crossing point %g hitting ", move);
        next_state.Print();
      }
#endif
      // The step length is the arc length up to the crossing, not the distance along the chord, which is shorter. As in
      // Geant4, it is taken as the same fraction of the arc as of the chord: at an accepted crossing, this is within
      // deltaIntersection of the true arc length on a circular arc of up to half a turn.
      move              = fraction * double(arcAdvanced);
      continueIteration = false;
    }

    stepDone += move; // curvedStep
    remains -= move;  // curvedStep
    chordIters++;
    // A boundary ends the step once the track has moved in this call, also when the last chord reached it after a
    // zero move, as a chord after a refined arc can that ended on the surface (curvedStep Fix 2022.09.05 JA: a zero
    // move at the start of the call does not end the step).
    found_end = ((stepDone > 0) && next_state.IsOnBoundary()) || (remains <= tiniest_step);
#if ADEPT_DEBUG_TRACK > 0
    if (verbose)
      printf("| stepDone %g remains %g foundEnd = %d chordIters %d point {%.8f, %.8f, %.8f} dir {%.8f, %.8f, "
             "%.8f}\n",
             stepDone, remains, found_end, chordIters, position[0], position[1], position[2], direction[0],
             direction[1], direction[2]);
#endif

  } while (!found_end && continueIteration && (chordIters < max_iterations));

  propagated = found_end;
  itersDone += chordIters;

  // Due to rounding errors, the sum of the arcs may not add up to the full physicsStep, especially in mixed precision.
  // If the end was found without hitting a boundary, the full step was done, so return exactly physicsStep.
  if (found_end && !next_state.IsOnBoundary()) stepDone = physicsStep;

  return stepDone;
}
