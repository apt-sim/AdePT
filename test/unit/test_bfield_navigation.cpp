// SPDX-FileCopyrightText: 2026 CERN
// SPDX-License-Identifier: Apache-2.0

// Host-side GTest coverage for the fieldPropagatorRungeKutta handoff between
// RK advancement, geometric safety, and VecGeom navigation. The tests use fake
// drivers and navigators so they can pin boundary-navigation contracts without
// requiring a real geometry or launching CUDA kernels.

// The production headers annotate many small functions for CUDA. Defining the
// qualifiers away lets this test compile the templated logic as ordinary host
// C++, which keeps the checks fast and runnable through GTest.
#define __device__
#define __host__

#include <AdePT/transport/support/PhysicalConstants.h>
#include <AdePT/transport/magneticfield/DormandPrinceRK45.h>
#include <AdePT/transport/magneticfield/MagneticFieldEquation.h>
#include <AdePT/transport/magneticfield/OffsetMagneticField.h>
#include <AdePT/transport/magneticfield/RkIntegrationDriver.h>
#include <AdePT/transport/magneticfield/UniformMagneticField.cuh>
#include <AdePT/transport/magneticfield/fieldPropagatorRungeKutta.h>
#include <VecGeom/base/Vector3D.h>
#include <VecGeom/navigation/NavigationState.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <vector>

namespace {

constexpr unsigned int kNvar              = 6;
constexpr unsigned long kParentNavIndex   = 1;
constexpr unsigned long kDaughterNavIndex = 2;
constexpr unsigned long kOtherNavIndex    = 3;

// No field: the fake drivers below move the track on their own, and report no field to the propagator.
struct DummyField {};

template <typename T>
void ExpectVectorNear(const vecgeom::Vector3D<T> &actual, const vecgeom::Vector3D<T> &expected, double tolerance)
{
  const double delta = (actual - expected).Length();
  EXPECT_LE(delta, tolerance) << "actual={" << actual[0] << ", " << actual[1] << ", " << actual[2] << "} expected={"
                              << expected[0] << ", " << expected[1] << ", " << expected[2] << "}";
}

vecgeom::NavigationState MakeState(unsigned long navIndex, bool onBoundary)
{
  vecgeom::NavigationState state;
  state.SetNavIndex(navIndex);
  state.SetBoundaryState(onBoundary);
  return state;
}

// The states of these tests have no VecGeom volumes, so the fake navigators provide the normal of a crossed surface
// themselves: none, so that refinements fall back to the chord fraction.
struct NoSurfaceNormal {
  static bool CrossedSurfaceNormal(const vecgeom::Vector3D<double> &, const vecgeom::NavigationState &,
                                   const vecgeom::NavigationState &, vecgeom::Vector3D<double> &)
  {
    return false;
  }
};

// Simulates the all-trials-failed path in RkIntegrationDriver::Advance. It
// leaves the endpoint unchanged, which is the case that used to risk normalizing
// a zero-length chord.
struct FailingPropagatorDriver {
  static double Advance(vecgeom::Vector3D<double> &, vecgeom::Vector3D<double> &, int, double, const DummyField &,
                        double[kNvar], double &, unsigned int, int, double *)
  {
    return 0.0;
  }
};

// Deterministic successful RK substitute: advance exactly along the incoming
// momentum direction and report the full trial step as the last good step.
struct StraightLinePropagatorDriver {
  static double Advance(vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &momentum, int, double step,
                        const DummyField &, double[kNvar], double &lastGoodStep, unsigned int, int, double *)
  {
    position += step * momentum.Unit();
    lastGoodStep = step;
    return step;
  }
};

// Exact circular motion keeps this carry-over regression independent of RK
// tolerances while recording the arc lengths requested by the propagator.
struct RecordingCircularPropagatorDriver {
  static constexpr double kRadius = 8.0;
  inline static std::array<double, 16> requestedSteps{};
  inline static unsigned int calls = 0;

  static void Reset()
  {
    calls = 0;
    requestedSteps.fill(0.0);
  }

  static double Advance(vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &momentum, int, double step,
                        const DummyField &, double[kNvar], double &lastGoodStep, unsigned int, int, double *)
  {
    if (calls < requestedSteps.size()) requestedSteps[calls] = step;
    ++calls;
    const double angle = step / kRadius;
    const auto tangent = momentum.Unit();
    const vecgeom::Vector3D<double> normal{-tangent[1], tangent[0], 0.0};
    position += kRadius * (std::sin(angle) * tangent + (1.0 - std::cos(angle)) * normal);
    momentum     = momentum.Mag() * (std::cos(angle) * tangent + std::sin(angle) * normal);
    lastGoodStep = step;
    return step;
  }
};

// Exact circular motion on a circle of a few millimetres or less, set by Reset: 0.2 mm, below deltaChord, lets one arc
// turn by about half a turn.
struct TightCircularPropagatorDriver {
  inline static double circleRadius = 0.2;
  inline static std::array<double, 16> requestedSteps{};
  inline static unsigned int calls = 0;

  static void Reset(double radius)
  {
    circleRadius = radius;
    calls        = 0;
    requestedSteps.fill(0.0);
  }

  static double Advance(vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &momentum, int, double step,
                        const DummyField &, double[kNvar], double &lastGoodStep, unsigned int, int, double *)
  {
    if (calls < requestedSteps.size()) requestedSteps[calls] = step;
    ++calls;
    const double angle = step / circleRadius;
    const auto tangent = momentum.Unit();
    const vecgeom::Vector3D<double> normal{-tangent[1], tangent[0], 0.0};
    position += circleRadius * (std::sin(angle) * tangent + (1.0 - std::cos(angle)) * normal);
    momentum     = momentum.Mag() * (std::cos(angle) * tangent + std::sin(angle) * normal);
    lastGoodStep = step;
    return step;
  }
};

// Exact motion by arc length along the curve y = 0.4 ((x - 0.05) (x - 0.7) (x - 0.82) + 0.0287) mm in the x-y plane,
// from the origin: the track in a field that changes along it, whose bending reverses. It crosses the plane
// y = 0.01148 mm three times, at x = 0.05, 0.7 and 0.82 mm.
struct SCurvePropagatorDriver {
  static double Y(double x) { return 0.4 * ((x - 0.05) * (x - 0.7) * (x - 0.82) + 0.0287); }
  static double Slope(double x)
  {
    return 0.4 * ((x - 0.7) * (x - 0.82) + (x - 0.05) * (x - 0.82) + (x - 0.05) * (x - 0.7));
  }
  // Arc length from x = a to x = b, by Simpson's rule
  static double ArcLength(double a, double b)
  {
    constexpr int n  = 200;
    const double dx  = (b - a) / n;
    const auto speed = [](double x) { return std::sqrt(1.0 + Slope(x) * Slope(x)); };
    double sum       = speed(a) + speed(b);
    for (int i = 1; i < n; ++i)
      sum += (i % 2 ? 4.0 : 2.0) * speed(a + i * dx);
    return sum * dx / 3.0;
  }

  inline static unsigned int calls = 0;

  static double Advance(vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &momentum, int, double step,
                        const DummyField &, double[kNvar], double &lastGoodStep, unsigned int, int, double *)
  {
    ++calls;
    // The x where the arc length from the current point reaches the step, by bisection
    const double x0 = position[0];
    double lo = x0, hi = x0 + step;
    for (int i = 0; i < 100; ++i) {
      const double mid                      = 0.5 * (lo + hi);
      (ArcLength(x0, mid) < step ? lo : hi) = mid;
    }
    const double x = 0.5 * (lo + hi);
    position       = {x, Y(x), 0.0};
    momentum       = momentum.Mag() * vecgeom::Vector3D<double>{1.0, Slope(x), 0.0}.Unit();
    lastGoodStep   = step;
    return step;
  }
};

// Reports that the requested RK advance did not fully finish, while still
// returning a nonzero accepted endpoint. RkIntegrationDriver can do this after
// exhausting its trial budget with partial accepted progress, and the propagator
// must bookkeep only that accepted distance.
struct PartialThenCompletePropagatorDriver {
  inline static int calls = 0;

  static void Reset() { calls = 0; }

  static double Advance(vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &momentum, int, double step,
                        const DummyField &, double[kNvar], double &lastGoodStep, unsigned int, int, double *)
  {
    ++calls;
    const double acceptedStep = (calls == 1) ? 2.0 : step;
    position += acceptedStep * momentum.Unit();
    lastGoodStep = acceptedStep;
    return acceptedStep;
  }
};

// Produces a chord whose direction differs from the physical direction kept in
// the momentum vector. This models the boundary-ambiguity shape where the RK
// chord can touch one side of a tolerance surface while the transported
// direction points somewhere else.
struct BentChordPropagatorDriver {
  static double Advance(vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &, int, double step,
                        const DummyField &, double[kNvar], double &lastGoodStep, unsigned int, int, double *)
  {
    position += step * vecgeom::Vector3D<double>{1.0, 0.0, -1.0e-5}.Unit();
    lastGoodStep = step;
    return step;
  }
};

// Produces a first RK chord shorter than the ambiguity band. This protects the
// classifier from accepting a physical-direction crossing that lies beyond the
// endpoint actually integrated by the RK driver.
struct TinyBentChordPropagatorDriver {
  static constexpr double kAcceptedStep = 4.0e-8;

  static double Advance(vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &, int, double step,
                        const DummyField &, double[kNvar], double &lastGoodStep, unsigned int, int, double *)
  {
    const double acceptedStep = (step < kAcceptedStep) ? step : kAcceptedStep;
    position += acceptedStep * vecgeom::Vector3D<double>{1.0, 0.0, -1.0e-5}.Unit();
    lastGoodStep = acceptedStep;
    return acceptedStep;
  }
};

// Navigator used when a test expects the propagator to return before geometry
// stepping. Any ComputeStepAndNextVolume call is therefore a test failure.
struct ThrowingNavigator : NoSurfaceNormal {
  static constexpr double kBoundaryPush = 0.0;
  inline static int stepCalls           = 0;
  inline static int safetyCalls         = 0;

  static void Reset()
  {
    stepCalls   = 0;
    safetyCalls = 0;
  }

  static double ComputeSafety(const vecgeom::Vector3D<double> &, const vecgeom::NavigationState &, double)
  {
    ++safetyCalls;
    return 0.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &, const vecgeom::Vector3D<double> &, double,
                                         const vecgeom::NavigationState &, vecgeom::NavigationState &)
  {
    ++stepCalls;
    ADD_FAILURE() << "navigation should not be called";
    return 0.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState, long &hitSurfaceIndex)
  {
    hitSurfaceIndex = -1;
    return ComputeStepAndNextVolume(position, direction, step, currentState, nextState);
  }
};

// Fake navigator with a boundary at one quarter of the proposed chord. This
// verifies that fieldPropagatorRungeKutta shortens the accepted chord according
// to the navigator result and marks the boundary state.
struct BoundaryNavigator : NoSurfaceNormal {
  static constexpr double kBoundaryPush = 0.0;
  inline static int stepCalls           = 0;

  static void Reset() { stepCalls = 0; }

  static double ComputeSafety(const vecgeom::Vector3D<double> &, const vecgeom::NavigationState &, double)
  {
    return 0.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &, const vecgeom::Vector3D<double> &,
                                         double step, const vecgeom::NavigationState &,
                                         vecgeom::NavigationState &nextState)
  {
    ++stepCalls;
    nextState.SetBoundaryState(true);
    return 0.25 * step;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState, long &hitSurfaceIndex)
  {
    hitSurfaceIndex = 0;
    return ComputeStepAndNextVolume(position, direction, step, currentState, nextState);
  }
};

// Fake navigator that finds no boundary but returns one ULP less than the step limit, as VecGeom does for some chords
// that start on a surface: it subtracts its boundary push from the limit and adds it back to the result.
struct PushRoundingNavigator {
  static constexpr double kBoundaryPush = 0.0;
  inline static int stepCalls           = 0;

  static void Reset() { stepCalls = 0; }

  static double ComputeSafety(const vecgeom::Vector3D<double> &, const vecgeom::NavigationState &, double)
  {
    return 0.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &, const vecgeom::Vector3D<double> &,
                                         double step, const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState)
  {
    ++stepCalls;
    currentState.CopyTo(&nextState);
    nextState.SetBoundaryState(false);
    return std::nextafter(step, 0.0);
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState, long &hitSurfaceIndex)
  {
    hitSurfaceIndex = -1;
    return ComputeStepAndNextVolume(position, direction, step, currentState, nextState);
  }
};

// Navigator stub with a configurable finite safety and an optional boundary at
// a fixed distance on a chosen navigation call. Counts safety refreshes and
// navigation calls so tests can assert how many chords were integrated, and
// records the chords passed to navigation.
struct FiniteSafetyNavigator : NoSurfaceNormal {
  static constexpr double kBoundaryPush        = 1.0e-8;
  static constexpr int kMaxRecordedChords      = 32;
  inline static int safetyCalls                = 0;
  inline static int stepCalls                  = 0;
  inline static double safety                  = 0.0;
  inline static double boundaryDistance        = -1.0; // < 0: never report a boundary
  inline static int boundaryOnCall             = -1;   // 1-based navigation call that reports it
  inline static unsigned long boundaryNavIndex = kDaughterNavIndex;
  inline static std::array<vecgeom::Vector3D<double>, kMaxRecordedChords> chordStarts{};
  inline static std::array<vecgeom::Vector3D<double>, kMaxRecordedChords> chordDirections{};
  inline static std::array<double, kMaxRecordedChords> chordLengths{};

  static void Reset(double safetyValue, double boundaryDist, int boundaryCall)
  {
    safetyCalls      = 0;
    stepCalls        = 0;
    safety           = safetyValue;
    boundaryDistance = boundaryDist;
    boundaryOnCall   = boundaryCall;
  }

  static double ComputeSafety(const vecgeom::Vector3D<double> &, const vecgeom::NavigationState &, double)
  {
    ++safetyCalls;
    return safety;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState)
  {
    if (stepCalls < kMaxRecordedChords) {
      chordStarts[stepCalls]     = position;
      chordDirections[stepCalls] = direction;
      chordLengths[stepCalls]    = step;
    }
    ++stepCalls;
    if (stepCalls == boundaryOnCall && boundaryDistance >= 0.0 && boundaryDistance < step) {
      nextState = MakeState(boundaryNavIndex, true);
      return boundaryDistance;
    }
    currentState.CopyTo(&nextState);
    nextState.SetBoundaryState(false);
    return step + 1.0; // no boundary before the proposed step
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState, long &hitSurfaceIndex)
  {
    hitSurfaceIndex = 0;
    return ComputeStepAndNextVolume(position, direction, step, currentState, nextState);
  }
};

struct NavigationResponse {
  double move;
  unsigned long navIndex;
  bool onBoundary;
};

// Scripted navigator for boundary-ambiguity algorithm tests. A negative move,
// or a positive move beyond the requested maximum step, is interpreted as "no
// boundary before the proposed step". This models the VecGeom max-step contract
// used by the physical-direction probe.
struct ScriptedNavigator : NoSurfaceNormal {
  static constexpr double kBoundaryPush                                     = 1.0e-8;
  static constexpr int kMaxScriptedCalls                                    = 256;
  inline static std::array<NavigationResponse, kMaxScriptedCalls> responses = {};
  inline static std::array<double, kMaxScriptedCalls> requestedSteps        = {};
  inline static std::array<bool, kMaxScriptedCalls> startOnBoundary         = {};
  inline static int responseCount                                           = 0;
  inline static int stepCalls                                               = 0;

  static void Reset(std::initializer_list<NavigationResponse> script)
  {
    responseCount = 0;
    stepCalls     = 0;
    requestedSteps.fill(0.0);
    startOnBoundary.fill(false);
    for (const NavigationResponse &response : script) {
      responses[responseCount++] = response;
    }
  }

  static double ComputeSafety(const vecgeom::Vector3D<double> &, const vecgeom::NavigationState &, double)
  {
    return 0.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &, const vecgeom::Vector3D<double> &,
                                         double step, const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState)
  {
    const int responseIndex = (stepCalls < responseCount) ? stepCalls : responseCount - 1;
    if (stepCalls < kMaxScriptedCalls) {
      requestedSteps[stepCalls]  = step;
      startOnBoundary[stepCalls] = currentState.IsOnBoundary();
    }
    ++stepCalls;
    const NavigationResponse &response = responses[responseIndex];
    currentState.CopyTo(&nextState);
    if (response.move >= 0.0 && response.move <= step) {
      nextState.SetNavIndex(response.navIndex);
      nextState.SetBoundaryState(response.onBoundary);
      return response.move;
    }
    nextState.SetBoundaryState(false);
    return step;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState, long &hitSurfaceIndex)
  {
    hitSurfaceIndex = stepCalls;
    return ComputeStepAndNextVolume(position, direction, step, currentState, nextState);
  }
};

// Outside the geometry safety, the propagator integrates arcs kChordArcFactor times the safeLength it is given. Tests
// that are set up for arcs of a given length pass SafeLengthForArc(arc).
constexpr double kChordArcFactor =
    fieldPropagatorRungeKutta<DummyField, StraightLinePropagatorDriver, double, ThrowingNavigator>::kChordArcFactor;

double SafeLengthForArc(double arc)
{
  return arc / kChordArcFactor;
}

} // namespace

// Existing fieldPropagatorRungeKutta navigation contracts. These keep the RK
// driver fake and focus on failed RK advance, safety shortcuts, and
// navigator-limited chord acceptance.

// If the RK driver makes no accepted progress, the propagator must stop before
// normalizing a zero-length chord or asking geometry to navigate a bogus step.
TEST(FieldPropagatorRungeKuttaNavigation, FailedAdvanceStopsBeforeZeroChordNormalization)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, FailingPropagatorDriver, double, ThrowingNavigator>;

  ThrowingNavigator::Reset();
  vecgeom::Vector3D<double> position{1.0, 2.0, 3.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  vecgeom::NavigationState currentState;
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = true;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 5.0, 5.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 0.0);
  EXPECT_FALSE(propagated);
  EXPECT_EQ(ThrowingNavigator::stepCalls, 0);
  ExpectVectorNear(position, vecgeom::Vector3D<double>{1.0, 2.0, 3.0}, 0.0);
  ExpectVectorNear(direction, vecgeom::Vector3D<double>{1.0, 0.0, 0.0}, 0.0);
}

// The RK driver may return partial accepted progress after exhausting its trial
// budget. The propagator must bookkeep that accepted arc length and continue.
TEST(FieldPropagatorRungeKuttaNavigation, UsesAcceptedArcLengthWhenDriverReportsIncomplete)
{
  using Propagator =
      fieldPropagatorRungeKutta<DummyField, PartialThenCompletePropagatorDriver, double, ThrowingNavigator>;

  PartialThenCompletePropagatorDriver::Reset();
  ThrowingNavigator::Reset();
  vecgeom::Vector3D<double> position{1.0, 2.0, 3.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  vecgeom::NavigationState currentState;
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 100.0);

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 5.0, 5.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 5.0);
  EXPECT_TRUE(propagated);
  EXPECT_EQ(PartialThenCompletePropagatorDriver::calls, 2);
  EXPECT_EQ(ThrowingNavigator::stepCalls, 0);
  ExpectVectorNear(position, vecgeom::Vector3D<double>{6.0, 2.0, 3.0}, 1.0e-14);
  ExpectVectorNear(direction, vecgeom::Vector3D<double>{1.0, 0.0, 0.0}, 0.0);
}

// A large cached geometric safety should allow the whole chord to be accepted
// without calling VecGeom navigation. This protects the fast safety shortcut.
TEST(FieldPropagatorRungeKuttaNavigation, UsesSafetyToAcceptFullChordWithoutNavigation)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, StraightLinePropagatorDriver, double, ThrowingNavigator>;

  ThrowingNavigator::Reset();
  vecgeom::Vector3D<double> position{1.0, 2.0, 3.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  vecgeom::NavigationState currentState;
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 100.0);

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 5.0, 5.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 5.0);
  EXPECT_TRUE(propagated);
  EXPECT_EQ(ThrowingNavigator::stepCalls, 0);
  ExpectVectorNear(position, vecgeom::Vector3D<double>{6.0, 2.0, 3.0}, 1.0e-14);
  ExpectVectorNear(direction, vecgeom::Vector3D<double>{1.0, 0.0, 0.0}, 0.0);
}

// Geometry safety may enlarge one arc without enlarging the curvature
// allowance for subsequent chords. The first 10 mm arc has a 9.362 mm chord,
// wholly inside the initial safety sphere. That safety is exhausted later.
// Reusing its 10 mm arc length would incorrectly request the remaining 5 mm
// in one go; the original 2 mm allowance must instead be restored.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotCarrySafetyEnlargedArcIntoNextChord)
{
  using Driver     = RecordingCircularPropagatorDriver;
  using Propagator = fieldPropagatorRungeKutta<DummyField, Driver, double, FiniteSafetyNavigator>;
  Driver::Reset();
  FiniteSafetyNavigator::Reset(/*safetyValue=*/0.0, /*boundaryDist=*/-1.0, /*boundaryCall=*/-1);

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  const auto currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 10.0);

  constexpr double chordArc    = 2.0;
  constexpr double physicsStep = 15.0;
  const double moved           = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, physicsStep, SafeLengthForArc(chordArc), position, direction, currentState, nextState,
      hitSurfaceIndex, propagated, safetyCache, 20, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, physicsStep);
  EXPECT_TRUE(propagated);
  EXPECT_FALSE(nextState.IsOnBoundary());
  EXPECT_TRUE(nextState.HasSamePathAsOther(currentState));
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[0], 10.0);
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[1], chordArc);
  EXPECT_EQ(Driver::calls, 4u);
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[2], chordArc);
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[3], 1.0);
  EXPECT_EQ(FiniteSafetyNavigator::stepCalls, 3);

  const double angle = physicsStep / Driver::kRadius;
  ExpectVectorNear(
      position,
      vecgeom::Vector3D<double>{Driver::kRadius * std::sin(angle), Driver::kRadius * (1.0 - std::cos(angle)), 0.0},
      1.0e-12);
  ExpectVectorNear(direction, vecgeom::Vector3D<double>{std::cos(angle), std::sin(angle), 0.0}, 1.0e-12);
}

// The cached safety has to be reduced to the current chord start, not to the
// proposed endpoint. Otherwise a safe chord can be rejected and sent to geometry.
TEST(FieldPropagatorRungeKuttaNavigation, UsesCurrentSafetyBeforeTestingCandidateChord)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, StraightLinePropagatorDriver, double, ThrowingNavigator>;

  ThrowingNavigator::Reset();
  vecgeom::Vector3D<double> position{1.0, 2.0, 3.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  vecgeom::NavigationState currentState;
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 6.0);

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 5.0, 5.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 5.0);
  EXPECT_TRUE(propagated);
  EXPECT_EQ(ThrowingNavigator::stepCalls, 0);
  ExpectVectorNear(position, vecgeom::Vector3D<double>{6.0, 2.0, 3.0}, 1.0e-14);
  ExpectVectorNear(direction, vecgeom::Vector3D<double>{1.0, 0.0, 0.0}, 0.0);
}

// The stored cache value belongs to its origin, not necessarily to the current
// position. A cache from an older point must be reduced before accepting a chord.
TEST(FieldPropagatorRungeKuttaNavigation, ReducesSafetyFromCacheOriginBeforeTestingChord)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, StraightLinePropagatorDriver, double, BoundaryNavigator>;

  BoundaryNavigator::Reset();
  vecgeom::Vector3D<double> position{1.0, 2.0, 3.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  vecgeom::NavigationState currentState;
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(vecgeom::Vector3D<double>{0.0, 2.0, 3.0}, 5.5);

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 5.0, 5.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 1.25);
  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_EQ(BoundaryNavigator::stepCalls, 1);
  ExpectVectorNear(position, vecgeom::Vector3D<double>{2.25, 2.0, 3.0}, 0.0);
  ExpectVectorNear(direction, vecgeom::Vector3D<double>{1.0, 0.0, 0.0}, 0.0);
}

// When the safety shortcut is not enough, the propagator must defer to the
// navigator and stop at the boundary distance reported along the chord.
TEST(FieldPropagatorRungeKuttaNavigation, StopsAtNavigatorBoundaryAlongChord)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, StraightLinePropagatorDriver, double, BoundaryNavigator>;

  BoundaryNavigator::Reset();
  vecgeom::Vector3D<double> position{1.0, 2.0, 3.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  vecgeom::NavigationState currentState;
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 8.0, 8.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 2.0);
  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_EQ(BoundaryNavigator::stepCalls, 1);
  ExpectVectorNear(position, vecgeom::Vector3D<double>{3.0, 2.0, 3.0}, 0.0);
  ExpectVectorNear(direction, vecgeom::Vector3D<double>{1.0, 0.0, 0.0}, 0.0);
}

// Only the first chord of a step that starts on a boundary starts on that boundary. Navigating a later chord with the
// boundary flag makes the navigator push its start by kBoundaryPush, across a surface closer than that, and the
// crossing then comes back at 0 with the track still inside the volume it leaves.
TEST(FieldPropagatorRungeKuttaNavigation, NavigatesChordsAfterTheFirstOffBoundary)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, StraightLinePropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState = MakeState(kParentNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({{-1.0, kParentNavIndex, false}});

  const double moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, 4.0, SafeLengthForArc(1.0), position, direction, currentState, nextState,
      hitSurfaceIndex, propagated, safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 4.0);
  EXPECT_TRUE(propagated);
  ASSERT_GE(ScriptedNavigator::stepCalls, 2);
  EXPECT_TRUE(ScriptedNavigator::startOnBoundary[0]);
  for (int i = 1; i < ScriptedNavigator::stepCalls; ++i)
    EXPECT_FALSE(ScriptedNavigator::startOnBoundary[i]) << "chord " << i;
}

// A navigation result one ULP short of the chord without a boundary completes the chord. Far from the origin the chord
// of a short step is shorter than its arc by position rounding (here 7e-14 mm of 5e-8 mm). Booking the chord as a
// crossing used to leave that rounding as the rest of the step, which can no longer be integrated.
TEST(FieldPropagatorRungeKuttaNavigation, NavigationOneUlpShortWithoutBoundaryTakesFullArc)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, StraightLinePropagatorDriver, double, PushRoundingNavigator>;

  PushRoundingNavigator::Reset();
  const double physicsStep = 5.0e-8;
  const vecgeom::Vector3D<double> start{0.0, 0.0, 2485.5};
  vecgeom::Vector3D<double> position = start;
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  vecgeom::NavigationState currentState = MakeState(kParentNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  const double moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, physicsStep, physicsStep, position, direction, currentState, nextState,
      hitSurfaceIndex, propagated, safetyCache, 10, itersDone, 0, false);

  EXPECT_EQ(moved, physicsStep);
  EXPECT_TRUE(propagated);
  EXPECT_FALSE(nextState.IsOnBoundary());
  EXPECT_EQ(PushRoundingNavigator::stepCalls, 1);
  ExpectVectorNear(position, start + physicsStep * vecgeom::Vector3D<double>{0.0, 0.0, 1.0}, 0.0);
}

// Boundary-ambiguity tests for the Geant4-inspired direction-resolved
// classifier in the RK field propagator. These use a bent RK chord so the
// chord navigator and physical-direction probe can deliberately disagree.

// Chord artifact case: the chord clips a daughter boundary inside the ambiguity
// band, but the physical-direction probe finds no boundary before the ambiguity
// limit. The propagator must reduce the arc and stay in the current volume.
// The bent chord lies far from its arc, so the chord check shortens the first
// arc a few times before it is navigated. These retries count towards the
// iteration limit of the reduced-arc retries (ReduceIters), so the first arc
// is kept at the 1 mm this case is set up with.
TEST(FieldPropagatorRungeKuttaNavigation, ReducesTinyChordArtifactWhenPhysicalDirectionStaysInCurrentVolume)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, BentChordPropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState = MakeState(kParentNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({
      {2.5e-8, kDaughterNavIndex, true},
      {-1.0, kParentNavIndex, false},
      {-1.0, kParentNavIndex, false},
  });

  const double moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, 4.0, SafeLengthForArc(1.0), position, direction, currentState, nextState,
      hitSurfaceIndex, propagated, safetyCache, 100, itersDone, 0, false);

  EXPECT_GT(moved, 2.5e-8);
  EXPECT_TRUE(propagated);
  EXPECT_EQ(nextState.GetNavIndex(), currentState.GetNavIndex());
  EXPECT_FALSE(nextState.IsOnBoundary());
  EXPECT_DOUBLE_EQ(ScriptedNavigator::requestedSteps[1], 10.0 * ScriptedNavigator::kBoundaryPush);
  EXPECT_GE(ScriptedNavigator::stepCalls, 2);
}

// The ambiguity classifier is only for tracks already located on a boundary.
// Away from a boundary, even a push-scale chord crossing is a normal navigator
// result and must not trigger the physical-direction probe.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotProbePhysicalDirectionWhenStartIsNotOnBoundary)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, BentChordPropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState  = MakeState(kParentNavIndex, false);
  const vecgeom::NavigationState daughterState = MakeState(kDaughterNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({
      {5.0e-9, kDaughterNavIndex, true},
      {-1.0, kParentNavIndex, false},
  });

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 4.0, 1.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 5.0e-9);
  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.HasSamePathAsOther(daughterState));
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_EQ(ScriptedNavigator::stepCalls, 1);
}

// The special classifier is restricted to the tiny ambiguity band. A chord hit
// just outside 10*kBoundaryPush is already a finite boundary crossing and should
// be accepted without any physical-direction probe.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotProbePhysicalDirectionOutsideTinyBoundaryBand)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, BentChordPropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState  = MakeState(kParentNavIndex, true);
  const vecgeom::NavigationState daughterState = MakeState(kDaughterNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({
      {1.1e-7, kDaughterNavIndex, true},
      {-1.0, kParentNavIndex, false},
  });

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 4.0, 1.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 1.1e-7);
  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.HasSamePathAsOther(daughterState));
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_GT(moved, 10.0 * ScriptedNavigator::kBoundaryPush);
  EXPECT_EQ(ScriptedNavigator::stepCalls, 1);
}

// Immediate physical return/backscatter: both the chord and physical direction
// find the previous volume at push scale. This remains a zero-length relocation
// so the navigator can re-establish the boundary state without fabricated motion.
TEST(FieldPropagatorRungeKuttaNavigation, AcceptsImmediatePhysicalReturnCrossing)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, BentChordPropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState = MakeState(kDaughterNavIndex, true);
  const vecgeom::NavigationState parentState  = MakeState(kParentNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({
      {5.0e-9, kParentNavIndex, true},
      {5.0e-9, kParentNavIndex, true},
  });

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 4.0, 1.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 0.0);
  EXPECT_FALSE(propagated);
  EXPECT_TRUE(nextState.HasSamePathAsOther(parentState));
  EXPECT_TRUE(nextState.IsOnBoundary());
  ExpectVectorNear(position, vecgeom::Vector3D<double>{0.0, 0.0, 0.0}, 0.0);
  EXPECT_EQ(ScriptedNavigator::stepCalls, 2);
}

// Review regression: the chord clips the tolerance surface at zero, but the
// physical direction exits at a real finite distance inside the ambiguity band.
// The finite direction crossing must win over the chord's zero-distance result.
TEST(FieldPropagatorRungeKuttaNavigation, UsesFiniteDirectionCrossingWhenChordHitIsPushScale)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, BentChordPropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState = MakeState(kDaughterNavIndex, true);
  const vecgeom::NavigationState parentState  = MakeState(kParentNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({
      {0.0, kParentNavIndex, true},
      {5.0e-8, kParentNavIndex, true},
  });

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 4.0, 1.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 5.0e-8);
  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.HasSamePathAsOther(parentState));
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_GT(moved, ScriptedNavigator::kBoundaryPush);
  EXPECT_LT(moved, 10.0 * ScriptedNavigator::kBoundaryPush);
  EXPECT_DOUBLE_EQ(ScriptedNavigator::requestedSteps[1], 10.0 * ScriptedNavigator::kBoundaryPush);
  EXPECT_EQ(ScriptedNavigator::stepCalls, 2);
}

// Position consistency regression: when a finite crossing is accepted from the
// physical-direction probe, the stored position must lie on that physical ray,
// not on the different RK chord ray that produced the original push-scale hit.
TEST(FieldPropagatorRungeKuttaNavigation, PlacesDirectionResolvedFiniteCrossingOnPhysicalRay)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, BentChordPropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState = MakeState(kDaughterNavIndex, true);
  const vecgeom::NavigationState parentState  = MakeState(kParentNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({
      {0.0, kParentNavIndex, true},
      {5.0e-8, kParentNavIndex, true},
  });

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 4.0, 1.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 5.0e-8);
  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.HasSamePathAsOther(parentState));
  EXPECT_TRUE(nextState.IsOnBoundary());
  ExpectVectorNear(position, vecgeom::Vector3D<double>{0.0, 0.0, 5.0e-8}, 0.0);
  EXPECT_EQ(ScriptedNavigator::stepCalls, 2);
}

// Short integrated chord: the physical-direction probe must not be allowed to
// accept a crossing farther away than the endpoint produced by the current RK
// advance, even if that crossing is still inside the ambiguity band.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotAcceptDirectionCrossingBeyondIntegratedChord)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, TinyBentChordPropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState = MakeState(kDaughterNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({
      {0.0, kParentNavIndex, true},
      {5.0e-8, kParentNavIndex, true},
  });

  const double moved =
      Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 4.0, 1.0, position, direction, currentState,
                                           nextState, hitSurfaceIndex, propagated, safetyCache, 1, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 0.0);
  EXPECT_FALSE(propagated);
  EXPECT_EQ(nextState.GetNavIndex(), currentState.GetNavIndex());
  EXPECT_FALSE(nextState.IsOnBoundary());
  EXPECT_DOUBLE_EQ(ScriptedNavigator::requestedSteps[0], TinyBentChordPropagatorDriver::kAcceptedStep);
  EXPECT_DOUBLE_EQ(ScriptedNavigator::requestedSteps[1], TinyBentChordPropagatorDriver::kAcceptedStep);
  EXPECT_EQ(ScriptedNavigator::stepCalls, 2);
}

// Finite tiny crossing: when the boundary is inside the ambiguity band but
// farther than the push distance, preserve the navigator distance instead of
// rounding it to zero or to the full ambiguity limit.
TEST(FieldPropagatorRungeKuttaNavigation, KeepsFiniteTinyDirectionCrossingAtNavigatorDistance)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, BentChordPropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState = MakeState(kDaughterNavIndex, true);
  const vecgeom::NavigationState parentState  = MakeState(kParentNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({
      {5.0e-8, kParentNavIndex, true},
      {5.0e-8, kParentNavIndex, true},
  });

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 4.0, 1.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(moved, 5.0e-8);
  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.HasSamePathAsOther(parentState));
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_LT(moved, 10.0 * ScriptedNavigator::kBoundaryPush);
  EXPECT_EQ(ScriptedNavigator::stepCalls, 2);
}

// End-to-end mixed-precision test with the real float RK driver: at large
// coordinates (r ~ 5 m) a very short physics step must move the track by
// exactly the length the propagator reports. Before this fix the float state
// carried the absolute position, and such steps are smaller than float can
// represent there: the propagator reported an advance but the position did
// not follow, producing stuck tracks.
TEST(FieldPropagatorRungeKuttaNavigation, MixedPrecisionMicronStepMovesTrackAtLargeRadius)
{
  using copcore::units::MeV;
  using copcore::units::tesla;

  using Field         = UniformMagneticField;
  using AnchoredField = OffsetMagneticField<Field>;
  using Equation      = MagneticFieldEquation<AnchoredField>;
  using Stepper       = DormandPrinceRK45<Equation, AnchoredField, kNvar, float>;
  using Driver        = RkIntegrationDriver<Stepper, float, int, Equation, AnchoredField>;
  using Propagator    = fieldPropagatorRungeKutta<Field, Driver, float, ThrowingNavigator>;

  const Field field(vecgeom::Vector3D<float>{0.0f, 0.0f, float(2.0 * tesla)});

  // 1e-7 mm matches the anti-stuck push (100 * vecgeom::kTolerance) in the
  // electron kernels, which was lost in float at this radius before the fix.
  for (const double physicsStep : {1.0e-3, 1.0e-4, 1.0e-7}) {
    SCOPED_TRACE(physicsStep);
    const vecgeom::Vector3D<double> start{3000.0, 3000.0, 3000.0};
    vecgeom::Vector3D<double> position = start;
    vecgeom::Vector3D<double> direction{0.3, -0.9, 0.3086067};
    direction = direction.Unit();

    const vecgeom::NavigationState currentState = MakeState(kParentNavIndex, false);
    vecgeom::NavigationState nextState;
    long hitSurfaceIndex = -1;
    bool propagated      = false;
    int itersDone        = 0;
    SafetyCache safetyCache;
    safetyCache.Refresh(position, 1.0e3); // far from any boundary: navigation must not be consulted

    const double moved = Propagator::ComputeStepAndNextVolume(
        field, 100.0 * MeV, copcore::units::kElectronMassC2, -1, physicsStep, /*safeLength=*/10.0, position, direction,
        currentState, nextState, hitSurfaceIndex, propagated, safetyCache, 10, itersDone, 0, false);

    EXPECT_TRUE(propagated);
    EXPECT_NEAR(moved, physicsStep, 1.0e-5 * physicsStep);
    EXPECT_NEAR((position - start).Length(), moved, 1.0e-2 * physicsStep);
  }
}

// Multi-chord mixed-precision propagation at detector-scale coordinates: the
// physics step is split into several chords, so the anchor moves with the
// track between Advance calls. The accumulated step must match the requested
// physics step and the actual displacement.
TEST(FieldPropagatorRungeKuttaNavigation, MixedPrecisionMultiChordAdvancesWithMovingAnchor)
{
  using copcore::units::MeV;
  using copcore::units::tesla;

  using Field         = UniformMagneticField;
  using AnchoredField = OffsetMagneticField<Field>;
  using Equation      = MagneticFieldEquation<AnchoredField>;
  using Stepper       = DormandPrinceRK45<Equation, AnchoredField, kNvar, float>;
  using Driver        = RkIntegrationDriver<Stepper, float, int, Equation, AnchoredField>;
  using Propagator    = fieldPropagatorRungeKutta<Field, Driver, float, FiniteSafetyNavigator>;

  const Field field(vecgeom::Vector3D<float>{0.0f, 0.0f, float(2.0 * tesla)});

  const vecgeom::Vector3D<double> start{3000.0, 3000.0, 3000.0};
  vecgeom::Vector3D<double> position = start;
  vecgeom::Vector3D<double> direction{0.3, -0.9, 0.3086067};
  direction = direction.Unit();

  const vecgeom::NavigationState currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0); // no cached safety: chords are limited by safeLength

  // Safety refreshes return just above the chord length, so every chord after
  // the first is validated against the refreshed safety and no boundary is hit.
  FiniteSafetyNavigator::Reset(/*safetyValue=*/2.5, /*boundaryDist=*/-1.0, /*boundaryCall=*/-1);

  const double physicsStep = 10.2; // not representable in float
  const double moved       = Propagator::ComputeStepAndNextVolume(
      field, 100.0 * MeV, copcore::units::kElectronMassC2, -1, physicsStep, SafeLengthForArc(2.0), position, direction,
      currentState, nextState, hitSurfaceIndex, propagated, safetyCache, 10, itersDone, 0, false);

  EXPECT_TRUE(propagated);
  // Exactly the requested length, although the float arcs do not add up to it.
  EXPECT_EQ(moved, physicsStep);
  // Several 2 mm chords were integrated, each starting from the advanced position.
  EXPECT_GE(FiniteSafetyNavigator::safetyCalls, 3);
  // With R ~ 167 mm the 10 mm arc stays close to its chord.
  const double displacement = (position - start).Length();
  EXPECT_LE(displacement, moved + 1.0e-6);
  EXPECT_GE(displacement, 0.97 * moved);
}

// Mixed-precision boundary crossing on a later chord: the first chord advances
// fully (moving the anchor), the second chord intersects a boundary partway.
// The accepted step must be the first chord plus the navigator-reported
// distance, with the end state flagged as on-boundary.
TEST(FieldPropagatorRungeKuttaNavigation, MixedPrecisionChordBoundaryCrossingAtLargeRadius)
{
  using copcore::units::MeV;
  using copcore::units::tesla;

  using Field         = UniformMagneticField;
  using AnchoredField = OffsetMagneticField<Field>;
  using Equation      = MagneticFieldEquation<AnchoredField>;
  using Stepper       = DormandPrinceRK45<Equation, AnchoredField, kNvar, float>;
  using Driver        = RkIntegrationDriver<Stepper, float, int, Equation, AnchoredField>;
  using Propagator    = fieldPropagatorRungeKutta<Field, Driver, float, FiniteSafetyNavigator>;

  const Field field(vecgeom::Vector3D<float>{0.0f, 0.0f, float(2.0 * tesla)});

  const vecgeom::Vector3D<double> start{3000.0, 3000.0, 3000.0};
  vecgeom::Vector3D<double> position = start;
  vecgeom::Vector3D<double> direction{0.3, -0.9, 0.3086067};
  direction = direction.Unit();

  const vecgeom::NavigationState currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  // Small refreshed safety forces navigation on every chord; the second
  // navigation call reports a boundary 0.1 mm into the chord. There, the 2 mm
  // chord lies less than deltaIntersection from the arc, so the crossing needs
  // no refinement.
  FiniteSafetyNavigator::Reset(/*safetyValue=*/0.5, /*boundaryDist=*/0.1, /*boundaryCall=*/2);

  const double physicsStep = 6.0;
  const double moved       = Propagator::ComputeStepAndNextVolume(
      field, 100.0 * MeV, copcore::units::kElectronMassC2, -1, physicsStep, SafeLengthForArc(2.0), position, direction,
      currentState, nextState, hitSurfaceIndex, propagated, safetyCache, 10, itersDone, 0, false);

  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_EQ(FiniteSafetyNavigator::stepCalls, 2);
  // First chord: full 2 mm arc; second chord: 0.1 mm to the boundary.
  EXPECT_NEAR(moved, 2.1, 2.0e-3);
  const double displacement = (position - start).Length();
  EXPECT_NEAR(displacement, moved, 2.0e-3);
}

// Persistent same-state ambiguity: if both chord and physical direction remain
// in the same volume at push scale, this is not a backscatter/return crossing.
// Leave it unresolved so the reduced-step retry path handles it.
TEST(FieldPropagatorRungeKuttaNavigation, KeepsPersistentTinySameStateSeparateFromBackscatter)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, BentChordPropagatorDriver, double, ScriptedNavigator>;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{0.0, 0.0, 1.0};
  const vecgeom::NavigationState currentState = MakeState(kOtherNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = true;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  ScriptedNavigator::Reset({
      {5.0e-9, kOtherNavIndex, true},
      {5.0e-9, kOtherNavIndex, true},
  });

  const double moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, 4.0, 1.0, position, direction,
                                                            currentState, nextState, hitSurfaceIndex, propagated,
                                                            safetyCache, 10, itersDone, 0, false);

  EXPECT_EQ(moved, 0.0);
  EXPECT_FALSE(propagated);
  EXPECT_TRUE(nextState.HasSamePathAsOther(currentState));
  EXPECT_GE(ScriptedNavigator::stepCalls, 2);
}

// Chord check outside the geometry safety. There, navigation uses the chord in
// place of the arc, so, as in Geant4's G4ChordFinder, a chord is accepted while
// its distance from the arc is below deltaChord, and an arc whose chord is
// farther away is retried shorter. On the circle of the recording driver the
// propagator's distance estimate is exact.

namespace {

constexpr double kCircleRadius = RecordingCircularPropagatorDriver::kRadius;

double CircleChordDistanceForArc(double arc)
{
  return kCircleRadius * (1.0 - std::cos(0.5 * arc / kCircleRadius));
}

double CircleChordDistanceForChord(double chord)
{
  return kCircleRadius - std::sqrt(kCircleRadius * kCircleRadius - 0.25 * chord * chord);
}

double CircleArcForChordDistance(double distance)
{
  return 2.0 * kCircleRadius * std::acos(1.0 - distance / kCircleRadius);
}

// ComputeSafeLength on that circle, sqrt(2 deltaChord R) = 2 mm.
double CircleSafeLength()
{
  return std::sqrt(2.0 * fieldConstants::deltaChord * kCircleRadius);
}

struct PropagationResult {
  double moved    = 0.0;
  bool propagated = false;
};

// Propagates along the circle of RecordingCircularPropagatorDriver, starting at the origin with the given cached
// safety. Later safety refreshes return refreshedSafety.
PropagationResult PropagateOnCircle(double physicsStep, double safeLength, double cachedSafety, double refreshedSafety)
{
  using Propagator =
      fieldPropagatorRungeKutta<DummyField, RecordingCircularPropagatorDriver, double, FiniteSafetyNavigator>;
  RecordingCircularPropagatorDriver::Reset();
  FiniteSafetyNavigator::Reset(refreshedSafety, /*boundaryDist=*/-1.0, /*boundaryCall=*/-1);

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  const auto currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, cachedSafety);

  PropagationResult result;
  result.moved = Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, physicsStep, safeLength, position,
                                                      direction, currentState, nextState, hitSurfaceIndex,
                                                      result.propagated, safetyCache, 10, itersDone, 0, false);
  return result;
}

} // namespace

// Geant4 accepts any chord closer than deltaChord to its arc. So does the
// propagator: such an arc is navigated as requested, without a retry.
TEST(FieldPropagatorRungeKuttaNavigation, AcceptsChordCloserThanDeltaChordToItsArc)
{
  const double arc = CircleArcForChordDistance(0.9 * fieldConstants::deltaChord);

  const auto result = PropagateOnCircle(/*physicsStep=*/arc, SafeLengthForArc(arc), /*cachedSafety=*/0.0,
                                        /*refreshedSafety=*/0.0);

  EXPECT_TRUE(result.propagated);
  EXPECT_DOUBLE_EQ(result.moved, arc);
  EXPECT_EQ(RecordingCircularPropagatorDriver::calls, 1u);
  EXPECT_EQ(FiniteSafetyNavigator::stepCalls, 1);
}

// An arc whose chord is farther than deltaChord from it is retried from the
// same start, as in Geant4: the distance grows with the square of the arc
// length, so the retry requests kChordRetryFraction * arc * sqrt(deltaChord /
// distance). Only accepted chords reach navigation.
TEST(FieldPropagatorRungeKuttaNavigation, RetriesArcWhoseChordIsFartherThanDeltaChord)
{
  using Driver     = RecordingCircularPropagatorDriver;
  using Propagator = fieldPropagatorRungeKutta<DummyField, Driver, double, FiniteSafetyNavigator>;
  const double arc = CircleArcForChordDistance(1.5 * fieldConstants::deltaChord);

  const auto result = PropagateOnCircle(/*physicsStep=*/arc, SafeLengthForArc(arc), /*cachedSafety=*/0.0,
                                        /*refreshedSafety=*/0.0);

  EXPECT_TRUE(result.propagated);
  EXPECT_NEAR(result.moved, arc, 1.0e-12);
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[0], arc);
  EXPECT_NEAR(Driver::requestedSteps[1], Propagator::kChordRetryFraction * arc * std::sqrt(1.0 / 1.5), 1.0e-12);
  EXPECT_LT(CircleChordDistanceForArc(Driver::requestedSteps[1]), fieldConstants::deltaChord);
  // The retried arc and the rest of the step.
  EXPECT_EQ(Driver::calls, 3u);
  ASSERT_EQ(FiniteSafetyNavigator::stepCalls, 2);
  for (int i = 0; i < FiniteSafetyNavigator::stepCalls; ++i) {
    EXPECT_LT(CircleChordDistanceForChord(FiniteSafetyNavigator::chordLengths[i]), fieldConstants::deltaChord);
  }
}

// Like the first arc, a retry may extend to the geometry safety: an arc within
// the safety needs neither a chord check nor navigation. Here the 6 mm arc
// leaves the 4.5 mm safety and its chord is 0.56 mm from it. The shortened arc
// would be 3.94 mm, so the retry takes the 4.5 mm safety instead.
TEST(FieldPropagatorRungeKuttaNavigation, RetriesTooCurvedArcAtLongerGeometrySafety)
{
  using Driver = RecordingCircularPropagatorDriver;

  const auto result = PropagateOnCircle(/*physicsStep=*/6.0, SafeLengthForArc(6.0), /*cachedSafety=*/4.5,
                                        /*refreshedSafety=*/0.0);

  EXPECT_TRUE(result.propagated);
  EXPECT_NEAR(result.moved, 6.0, 1.0e-12);
  EXPECT_EQ(Driver::calls, 3u);
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[0], 6.0);
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[1], 4.5);
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[2], 1.5);
  // Only the last arc, beyond the safety, is navigated.
  EXPECT_EQ(FiniteSafetyNavigator::stepCalls, 1);
}

// The safety is computed at most once per chord start. A retry starts from the
// same point, so it reuses the refreshed value. Here the first arc stays within
// the initial 10 mm safety; the second needs a refresh and one retry, and the
// third starts from a new point.
TEST(FieldPropagatorRungeKuttaNavigation, RefreshesSafetyOncePerChordStart)
{
  using Driver = RecordingCircularPropagatorDriver;

  const auto result = PropagateOnCircle(/*physicsStep=*/16.0, SafeLengthForArc(6.0), /*cachedSafety=*/10.0,
                                        /*refreshedSafety=*/0.0);

  EXPECT_TRUE(result.propagated);
  EXPECT_NEAR(result.moved, 16.0, 1.0e-12);
  ASSERT_EQ(Driver::calls, 4u);
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[0], 10.0);
  EXPECT_DOUBLE_EQ(Driver::requestedSteps[1], 6.0);
  EXPECT_LT(Driver::requestedSteps[2], 6.0);
  EXPECT_EQ(FiniteSafetyNavigator::stepCalls, 2);
  EXPECT_EQ(FiniteSafetyNavigator::safetyCalls, 2);
}

namespace {

// Bz rises linearly along x from 0.1 T at x = 0 to 4 T at x = 100 mm and stays constant beyond.
struct RisingField {
  static constexpr double kStartField = 0.1 * copcore::units::tesla;
  static constexpr double kEndField   = 4.0 * copcore::units::tesla;
  static constexpr double kRampLength = 100.0 * copcore::units::millimeter;

  template <typename Real_t>
  vecgeom::Vector3D<Real_t> Evaluate(Real_t x, Real_t, Real_t) const
  {
    const double fraction = std::clamp(double(x) / kRampLength, 0.0, 1.0);
    return {Real_t(0.), Real_t(0.), Real_t(kStartField + fraction * (kEndField - kStartField))};
  }

  template <typename Real_t>
  vecgeom::Vector3D<Real_t> Evaluate(const vecgeom::Vector3D<Real_t> &position) const
  {
    return Evaluate(position[0], position[1], position[2]);
  }
};

} // namespace

// Where the chord check matters: the arc length is predicted from the field at
// the start of the step, and a track that moves into a stronger field bends
// more than predicted. Here a 50 MeV electron starts in 0.1 T and enters a
// field that rises to 4 T within 100 mm. Without the check, the predicted arc
// is navigated as one chord that lies about 0.4 mm from the trajectory. With
// it, every navigated chord lies within deltaChord of a densely integrated
// reference trajectory.
TEST(FieldPropagatorRungeKuttaNavigation, ChordsOfTrackEnteringStrongerFieldStayWithinDeltaChord)
{
  using copcore::units::MeV;
  using Equation   = MagneticFieldEquation<RisingField>;
  using Stepper    = DormandPrinceRK45<Equation, RisingField, kNvar, double>;
  using Driver     = RkIntegrationDriver<Stepper, double, int, Equation, RisingField>;
  using Propagator = fieldPropagatorRungeKutta<RisingField, Driver, double, FiniteSafetyNavigator>;

  const RisingField field;
  constexpr int charge                           = -1;
  const double mass                              = copcore::units::kElectronMassC2;
  const double momentumMag                       = 50.0 * MeV;
  const double kinE                              = std::sqrt(momentumMag * momentumMag + mass * mass) - mass;
  const vecgeom::Vector3D<double> start          = {0.0, 0.0, 0.0};
  const vecgeom::Vector3D<double> startDirection = {1.0, 0.0, 0.0};

  vecgeom::Vector3D<double> momentum   = momentumMag * startDirection;
  vecgeom::Vector3D<double> startField = field.Evaluate(start);
  const double safeLength              = Propagator::ComputeSafeLength(momentum, startField, charge);
  const double physicsStep             = safeLength;

  FiniteSafetyNavigator::Reset(/*safetyValue=*/0.0, /*boundaryDist=*/-1.0, /*boundaryCall=*/-1);
  vecgeom::Vector3D<double> position  = start;
  vecgeom::Vector3D<double> direction = startDirection;
  const auto currentState             = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  const double moved = Propagator::ComputeStepAndNextVolume(
      field, kinE, mass, charge, physicsStep, safeLength, position, direction, currentState, nextState, hitSurfaceIndex,
      propagated, safetyCache, 10, itersDone, 0, false);

  EXPECT_TRUE(propagated);
  EXPECT_NEAR(moved, physicsStep, 1.0e-9 * physicsStep);
  ASSERT_LE(FiniteSafetyNavigator::stepCalls, FiniteSafetyNavigator::kMaxRecordedChords);

  // Reference trajectory from the same start, integrated in 0.05 mm pieces.
  std::vector<vecgeom::Vector3D<double>> reference{start};
  vecgeom::Vector3D<double> referencePosition = start;
  vecgeom::Vector3D<double> referenceMomentum = momentumMag * startDirection;
  double dydx[kNvar];
  double lastGoodStep = 0.0;
  int driverIters     = 0;
  for (double done = 0.0; done < physicsStep;) {
    const double piece = std::min(0.05, physicsStep - done);
    done += Driver::Advance(referencePosition, referenceMomentum, charge, piece, field, dydx, lastGoodStep, 30,
                            driverIters);
    reference.push_back(referencePosition);
  }

  // Each chord covers the reference points that project onto it.
  for (int i = 0; i < FiniteSafetyNavigator::stepCalls; ++i) {
    SCOPED_TRACE(i);
    const auto &chordStart     = FiniteSafetyNavigator::chordStarts[i];
    const auto &chordDirection = FiniteSafetyNavigator::chordDirections[i];
    const double chordLength   = FiniteSafetyNavigator::chordLengths[i];
    double distance            = 0.0;
    for (const auto &point : reference) {
      const vecgeom::Vector3D<double> offset = point - chordStart;
      const double along                     = offset.Dot(chordDirection);
      if (along < 0.0 || along > chordLength) continue;
      distance = std::max(distance, (offset - along * chordDirection).Length());
    }
    EXPECT_LT(distance, fieldConstants::deltaChord);
  }
}

namespace {

// Navigator for the half-space n.r < d, whose boundary is the plane n.r = d. Steps are exact, so the crossing found
// on a chord is the chord's true intersection with the plane. The safety is zero unless exactSafety is set, so every
// chord is navigated.
struct PlaneNavigator {
  static constexpr double kBoundaryPush = 1.0e-8;
  inline static vecgeom::Vector3D<double> normal{1.0, 0.0, 0.0};
  inline static double offset       = 0.0;
  inline static bool hasSecondPlane = false; ///< a second plane n2.r = d2 bounds the half-space as well
  inline static vecgeom::Vector3D<double> normal2{1.0, 0.0, 0.0};
  inline static double offset2   = 0.0;
  inline static int stepCalls    = 0;
  inline static bool normalKnown = true;  ///< whether CrossedSurfaceNormal gives the plane's normal
  inline static bool exactSafety = false; ///< whether ComputeSafety gives the distance to the planes

  static void Reset(const vecgeom::Vector3D<double> &n, double d, bool withNormal = true)
  {
    normal         = n;
    offset         = d;
    hasSecondPlane = false;
    stepCalls      = 0;
    normalKnown    = withNormal;
    exactSafety    = false;
  }

  static void AddPlane(const vecgeom::Vector3D<double> &n, double d)
  {
    normal2        = n;
    offset2        = d;
    hasSecondPlane = true;
  }

  // Distance along the direction to the plane n.r = d, if it is met within the step; -1 otherwise.
  static double DistanceToPlane(const vecgeom::Vector3D<double> &n, double d, const vecgeom::Vector3D<double> &position,
                                const vecgeom::Vector3D<double> &direction, double step)
  {
    const double approach = n.Dot(direction);
    if (approach <= 0.0) return -1.0;
    const double distance = (d - n.Dot(position)) / approach;
    return (distance >= 0.0 && distance < step) ? distance : -1.0;
  }

  static double ComputeSafety(const vecgeom::Vector3D<double> &position, const vecgeom::NavigationState &, double)
  {
    if (!exactSafety) return 0.0;
    double safety = offset - normal.Dot(position);
    if (hasSecondPlane) safety = std::min(safety, offset2 - normal2.Dot(position));
    return std::max(safety, 0.0);
  }

  // The normal of the plane that the crossing lies on, unless normalKnown is false: the propagator then refines at
  // the chord fraction.
  static bool CrossedSurfaceNormal(const vecgeom::Vector3D<double> &crossing, const vecgeom::NavigationState &,
                                   const vecgeom::NavigationState &, vecgeom::Vector3D<double> &crossedNormal)
  {
    const bool second =
        hasSecondPlane && std::abs(normal2.Dot(crossing) - offset2) < std::abs(normal.Dot(crossing) - offset);
    crossedNormal = second ? normal2 : normal;
    return normalKnown;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState)
  {
    ++stepCalls;
    double distance = DistanceToPlane(normal, offset, position, direction, step);
    if (hasSecondPlane) {
      const double distance2 = DistanceToPlane(normal2, offset2, position, direction, step);
      if (distance2 >= 0.0 && (distance < 0.0 || distance2 < distance)) distance = distance2;
    }
    if (distance >= 0.0) {
      nextState = MakeState(kDaughterNavIndex, true);
      return distance;
    }
    currentState.CopyTo(&nextState);
    nextState.SetBoundaryState(false);
    return step + 1.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState, long &hitSurfaceIndex)
  {
    hitSurfaceIndex = 0;
    return ComputeStepAndNextVolume(position, direction, step, currentState, nextState);
  }
};

struct PlaneCrossingResult {
  double moved    = 0.0;
  bool propagated = false;
  vecgeom::Vector3D<double> position;
  vecgeom::Vector3D<double> direction;
  vecgeom::NavigationState nextState;
};

// Propagates from the origin along +x on the circle of RecordingCircularPropagatorDriver (radius 8 mm, bending
// towards +y) towards the plane n.r = d.
PlaneCrossingResult CrossPlaneOnCircle(const vecgeom::Vector3D<double> &n, double d, double safeLength,
                                       int maxIterations, double physicsStep = 10.0, bool startOnBoundary = false,
                                       bool normalKnown = true)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, RecordingCircularPropagatorDriver, double, PlaneNavigator>;
  RecordingCircularPropagatorDriver::Reset();
  PlaneNavigator::Reset(n, d, normalKnown);

  PlaneCrossingResult result;
  result.position         = {0.0, 0.0, 0.0};
  result.direction        = {1.0, 0.0, 0.0};
  const auto currentState = MakeState(kParentNavIndex, startOnBoundary);
  long hitSurfaceIndex    = -1;
  int itersDone           = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(result.position, 0.0);
  result.moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, physicsStep, safeLength, result.position, result.direction, currentState,
      result.nextState, hitSurfaceIndex, result.propagated, safetyCache, maxIterations, itersDone, 0, false);
  return result;
}

PlaneCrossingResult CrossPlaneOnCircle(double planeX, double safeLength, int maxIterations)
{
  return CrossPlaneOnCircle({1.0, 0.0, 0.0}, planeX, safeLength, maxIterations);
}

// Point of the circle of RecordingCircularPropagatorDriver, from the origin along +x, at the turning angle phi.
vecgeom::Vector3D<double> CirclePoint(double phi)
{
  return {kCircleRadius * std::sin(phi), kCircleRadius * (1.0 - std::cos(phi)), 0.0};
}

// First point where that circle crosses the plane n.r = d, found by bisection on the turning angle.
vecgeom::Vector3D<double> CircleCrossing(const vecgeom::Vector3D<double> &n, double d)
{
  double lo = 0.0, hi = 0.0;
  while (n.Dot(CirclePoint(hi)) < d)
    hi += 1.0e-3;
  lo = hi - 1.0e-3;
  for (int i = 0; i < 100; ++i) {
    const double mid                        = 0.5 * (lo + hi);
    (n.Dot(CirclePoint(mid)) < d ? lo : hi) = mid;
  }
  return CirclePoint(0.5 * (lo + hi));
}

vecgeom::Vector3D<double> CircleCrossing(double planeX)
{
  return CircleCrossing({1.0, 0.0, 0.0}, planeX);
}

// Distance of a point from that circle.
double DistanceFromCircle(const vecgeom::Vector3D<double> &point)
{
  return std::abs((point - vecgeom::Vector3D<double>{0.0, kCircleRadius, 0.0}).Length() - kCircleRadius);
}

// Plane normal to the track at the arc length s along that circle, with 2 mm chords and a 20 mm physics step. The
// chords end at multiples of 2 mm, so the plane is met by the chord over [floor(s / 2) * 2, +2 mm]. A plane at
// 1.5 mm into a chord is met 3/4 along it, about 0.05 mm from the track. Without the plane's normal, the refined arc
// ends about 2 um short of the plane (as the arc up to the chord's crossing fraction is shorter than the arc up to
// the plane), so the crossing needs a further chord after the refined one.
PlaneCrossingResult CrossNormalPlaneOnCircle(double s, bool normalKnown = true)
{
  const double phi = s / kCircleRadius;
  const vecgeom::Vector3D<double> n{std::cos(phi), std::sin(phi), 0.0};
  return CrossPlaneOnCircle(n, n.Dot(CirclePoint(phi)), SafeLengthForArc(2.0), /*maxIterations=*/10,
                            /*physicsStep=*/20.0, /*startOnBoundary=*/false, normalKnown);
}

} // namespace

// The plane at 17.5 mm is met on the ninth of ten passes. A refinement there would leave only the tenth pass for the
// refined arc, which can end short of the plane, and the call would end without a boundary, short of it. A refinement
// therefore needs two passes left: the crossing is accepted unrefined, on the plane, as without refinement.
TEST(FieldPropagatorRungeKuttaNavigation, AcceptsUnrefinedCrossingWhenRefinedArcCouldNotReachTheSurface)
{
  constexpr double s = 17.5;
  const vecgeom::Vector3D<double> n{std::cos(s / kCircleRadius), std::sin(s / kCircleRadius), 0.0};

  const auto result = CrossNormalPlaneOnCircle(s);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  EXPECT_EQ(result.nextState.GetNavIndex(), kDaughterNavIndex);
  EXPECT_EQ(RecordingCircularPropagatorDriver::calls, 9u);
  EXPECT_EQ(PlaneNavigator::stepCalls, 9);
  EXPECT_NEAR(n.Dot(result.position), n.Dot(CirclePoint(s / kCircleRadius)), 1.0e-10);
  const double offTrack = DistanceFromCircle(result.position);
  EXPECT_GT(offTrack, fieldConstants::deltaIntersection);
  EXPECT_LT(offTrack, fieldConstants::deltaChord);
}

// The same plane one chord earlier, at 15.5 mm, is met on the eighth pass, three quarters along the chord. The refined
// arc is aimed at the plane's crossing with the track, 1.5 mm along the arc, and a few micrometres beyond it
// (HermiteAimedArc): the refined chord meets the plane near its end, within deltaIntersection of the track.
TEST(FieldPropagatorRungeKuttaNavigation, AimsTheRefinedArcAtTheSurface)
{
  constexpr double s = 15.5;
  const vecgeom::Vector3D<double> n{std::cos(s / kCircleRadius), std::sin(s / kCircleRadius), 0.0};

  const auto result = CrossNormalPlaneOnCircle(s);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  ASSERT_EQ(RecordingCircularPropagatorDriver::calls, 9u);
  EXPECT_GT(RecordingCircularPropagatorDriver::requestedSteps[8], 1.5);
  EXPECT_LT(RecordingCircularPropagatorDriver::requestedSteps[8], 1.51);
  EXPECT_NEAR(n.Dot(result.position), n.Dot(CirclePoint(s / kCircleRadius)), 1.0e-10);
  EXPECT_LE(DistanceFromCircle(result.position), fieldConstants::deltaIntersection);
}

// Without the plane's normal, the refinement on the ninth pass integrates the arc up to the chord's crossing fraction,
// which ends short of the plane. The tenth pass, reserved for this, meets the plane near the start of its chord, within
// deltaIntersection of the track.
TEST(FieldPropagatorRungeKuttaNavigation, RefinedArcEndingShortOfTheSurfaceReachesItWithTheReservedPass)
{
  constexpr double s = 15.5;
  const vecgeom::Vector3D<double> n{std::cos(s / kCircleRadius), std::sin(s / kCircleRadius), 0.0};

  const auto result = CrossNormalPlaneOnCircle(s, /*normalKnown=*/false);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  ASSERT_EQ(RecordingCircularPropagatorDriver::calls, 10u);
  EXPECT_EQ(PlaneNavigator::stepCalls, 10);
  EXPECT_LT(RecordingCircularPropagatorDriver::requestedSteps[8], 1.5);
  EXPECT_NEAR(n.Dot(result.position), n.Dot(CirclePoint(s / kCircleRadius)), 1.0e-10);
  EXPECT_LE(DistanceFromCircle(result.position), fieldConstants::deltaIntersection);
}

namespace {

// Propagates from the origin along +x on the circle of TightCircularPropagatorDriver (bending towards +y) towards the
// plane n.r = d, with 10 iterations.
PlaneCrossingResult CrossPlaneOnTightCircle(double radius, const vecgeom::Vector3D<double> &n, double d,
                                            double physicsStep, double safeLength, bool normalKnown,
                                            bool exactSafety = false)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, TightCircularPropagatorDriver, double, PlaneNavigator>;
  TightCircularPropagatorDriver::Reset(radius);
  PlaneNavigator::Reset(n, d, normalKnown);
  PlaneNavigator::exactSafety = exactSafety;

  PlaneCrossingResult result;
  result.position         = {0.0, 0.0, 0.0};
  result.direction        = {1.0, 0.0, 0.0};
  const auto currentState = MakeState(kParentNavIndex, false);
  long hitSurfaceIndex    = -1;
  int itersDone           = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(result.position, 0.0);
  result.moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, physicsStep, safeLength, result.position, result.direction, currentState,
      result.nextState, hitSurfaceIndex, result.propagated, safetyCache, /*max_iterations=*/10, itersDone, 0, false);
  return result;
}

} // namespace

// A large-angle chord: the first arc, 0.566 mm on a circle of radius 0.2 mm, turns by 162 degrees, and its chord meets
// the plane cos(2.84) x + sin(2.84) y = 0.052 mm, which the track crosses at 0.561 mm, just before the arc's end, on
// its way back: it leaves its start away from the plane. The Hermite curve of so large an arc is coarse, and an aim
// landed a few micrometres past the crossing. As the track leaves its start away from the plane, the curve's distance
// from the plane is not monotonic, and no refinement is aimed: the chord fraction refines the arc exactly as without
// the plane's normal, and the crossing is found within deltaIntersection of the track.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotAimWhereTheTrackLeavesItsStartAwayFromThePlane)
{
  constexpr double radius = 0.2;
  const vecgeom::Vector3D<double> n{std::cos(2.84), std::sin(2.84), 0.0};
  constexpr double d     = 0.052;
  const auto circlePoint = [](double phi) {
    return vecgeom::Vector3D<double>{radius * std::sin(phi), radius * (1.0 - std::cos(phi)), 0.0};
  };
  // Arc length to the track's first crossing with the plane, by bisection on the turning angle
  double lo = 0.0, hi = 1.0e-3;
  while (n.Dot(circlePoint(hi)) < d) {
    lo = hi;
    hi += 1.0e-3;
  }
  for (int i = 0; i < 100; ++i) {
    const double mid                        = 0.5 * (lo + hi);
    (n.Dot(circlePoint(mid)) < d ? lo : hi) = mid;
  }
  const double crossingArc = radius * 0.5 * (lo + hi);

  // A 1 mm physics step and the safe length 0.316 mm: arcs of 0.566 mm, which turn by 162 degrees
  const auto withoutAim           = CrossPlaneOnTightCircle(radius, n, d, 1.0, 0.316227766, /*normalKnown=*/false);
  const unsigned int callsWithout = TightCircularPropagatorDriver::calls;
  const auto withAim              = CrossPlaneOnTightCircle(radius, n, d, 1.0, 0.316227766, /*normalKnown=*/true);
  const unsigned int callsWith    = TightCircularPropagatorDriver::calls;

  for (const auto &result : {withoutAim, withAim}) {
    EXPECT_TRUE(result.propagated);
    EXPECT_TRUE(result.nextState.IsOnBoundary());
    EXPECT_NEAR(n.Dot(result.position), d, 1.0e-10);
    EXPECT_LE(std::abs((result.position - vecgeom::Vector3D<double>{0.0, radius, 0.0}).Length() - radius),
              fieldConstants::deltaIntersection);
    EXPECT_NEAR(result.moved, crossingArc, fieldConstants::deltaIntersection);
  }
  EXPECT_EQ(callsWith, callsWithout);
  EXPECT_EQ(withAim.moved, withoutAim.moved);
}

// The step length to a crossing is the arc length, not the distance along the chord. On a circle of radius 1 mm, the
// first arc, 1.26 mm, turns by 1.26 rad, and its chord meets the plane cos(1) x + sin(1) y = sin(1) mm, which the track
// crosses after 1 mm. The aimed refinement ends just past the plane, and its chord meets it near its end, within
// deltaIntersection of the track. That chord is 0.959 mm long: taken as the step length, it would be 4 % short.
TEST(FieldPropagatorRungeKuttaNavigation, ReturnsTheArcLengthToAnAimedCrossing)
{
  constexpr double radius      = 1.0;
  constexpr double crossingArc = 1.0;
  const vecgeom::Vector3D<double> n{std::cos(1.0), std::sin(1.0), 0.0};
  const double d = std::sin(1.0);

  // A 2 mm physics step and the safe length sqrt(1/2) mm
  const auto withoutAim = CrossPlaneOnTightCircle(radius, n, d, 2.0, std::sqrt(0.5), /*normalKnown=*/false);
  const auto withAim    = CrossPlaneOnTightCircle(radius, n, d, 2.0, std::sqrt(0.5), /*normalKnown=*/true);
  // The first arc and the aimed one, which is accepted
  EXPECT_EQ(TightCircularPropagatorDriver::calls, 2u);

  for (const auto &result : {withoutAim, withAim}) {
    EXPECT_TRUE(result.propagated);
    EXPECT_TRUE(result.nextState.IsOnBoundary());
    EXPECT_NEAR(n.Dot(result.position), d, 1.0e-10);
    EXPECT_LE(std::abs((result.position - vecgeom::Vector3D<double>{0.0, radius, 0.0}).Length() - radius),
              fieldConstants::deltaIntersection);
    EXPECT_NEAR(result.moved, crossingArc, fieldConstants::deltaIntersection);
  }
}

// A track whose bending reverses: its first arc, 1.005 mm, crosses the plane y = 0.01148 mm three times, at x = 0.05,
// 0.7 and 0.82 mm, and its chord meets the plane once. The Hermite curve of the arc crosses the plane three times as
// well. Newton's method from the chord's crossing fraction finds the last crossing, and an arc aimed there would end
// past it, with a chord meeting the plane there: the track would move through the volume beyond the plane without
// entering it. As the curve's distance from the plane is not monotonic, its refinement is not aimed: the chord
// fraction refines the arc, and the step ends at the first crossing.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotAimWhereTheCurveCrossesThePlaneThreeTimes)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, SCurvePropagatorDriver, double, PlaneNavigator>;
  const vecgeom::Vector3D<double> n{0.0, 1.0, 0.0};
  constexpr double d = 0.01148;
  PlaneNavigator::Reset(n, d, /*withNormal=*/true);
  SCurvePropagatorDriver::calls = 0;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction = vecgeom::Vector3D<double>{1.0, 0.26, 0.0}.Unit();
  const auto currentState             = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);
  const double moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, /*physicsStep=*/1.004609, /*safeLength=*/0.662669, position, direction, currentState,
      nextState, hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_NEAR(position[1], d, 1.0e-10);
  // At the first crossing, x = 0.05 mm, where the track meets the plane at 11 degrees: a point on the plane within
  // deltaIntersection of the track lies within about 5 deltaIntersection of it along x
  EXPECT_NEAR(position[0], 0.05, 5.0 * fieldConstants::deltaIntersection);
  EXPECT_NEAR(moved, SCurvePropagatorDriver::ArcLength(0.0, 0.05), 5.0 * fieldConstants::deltaIntersection);
  // The first arc and three refinements (an aim at the first crossing would need one)
  EXPECT_EQ(SCurvePropagatorDriver::calls, 4u);
}

// The same track towards the plane y = 0.005 mm, which it crosses once, at x = 0.0202 mm, as its lowest point after the
// bend, at x = 0.77 mm, lies above the plane at y = 0.0105 mm. The Hermite curve of the first arc turns twice as well,
// and crosses the plane once. Its distance from the plane is not monotonic, so the first refinement is not aimed: the
// chord fraction refines the arc. The refined arc approaches the plane monotonically, and its refinement is aimed.
TEST(FieldPropagatorRungeKuttaNavigation, AimsOnlyAtArcsThatApproachThePlaneMonotonically)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, SCurvePropagatorDriver, double, PlaneNavigator>;
  const vecgeom::Vector3D<double> n{0.0, 1.0, 0.0};
  constexpr double d = 0.005;
  // The crossing, by bisection
  double lo = 0.0, hi = 0.3;
  for (int i = 0; i < 100; ++i) {
    const double mid                               = 0.5 * (lo + hi);
    (SCurvePropagatorDriver::Y(mid) < d ? lo : hi) = mid;
  }
  const double crossingX = 0.5 * (lo + hi);

  for (const bool normalKnown : {false, true}) {
    PlaneNavigator::Reset(n, d, normalKnown);
    SCurvePropagatorDriver::calls       = 0;
    vecgeom::Vector3D<double> position  = {0.0, 0.0, 0.0};
    vecgeom::Vector3D<double> direction = vecgeom::Vector3D<double>{1.0, 0.26, 0.0}.Unit();
    const auto currentState             = MakeState(kParentNavIndex, false);
    vecgeom::NavigationState nextState;
    long hitSurfaceIndex = -1;
    bool propagated      = false;
    int itersDone        = 0;
    SafetyCache safetyCache;
    safetyCache.Refresh(position, 0.0);
    const double moved = Propagator::ComputeStepAndNextVolume(
        DummyField{}, 10.0, 1.0, 1, /*physicsStep=*/1.004609, /*safeLength=*/0.662669, position, direction,
        currentState, nextState, hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

    EXPECT_TRUE(propagated);
    EXPECT_TRUE(nextState.IsOnBoundary());
    EXPECT_NEAR(position[1], d, 1.0e-10);
    EXPECT_NEAR(position[0], crossingX, 5.0 * fieldConstants::deltaIntersection);
    EXPECT_NEAR(moved, SCurvePropagatorDriver::ArcLength(0.0, crossingX), 5.0 * fieldConstants::deltaIntersection);
    if (normalKnown) {
      // The first arc, its refinement at the chord fraction and the aimed one (an aim at the first arc would need one
      // refinement)
      EXPECT_EQ(SCurvePropagatorDriver::calls, 3u);
    }
  }
}

// A layer 37 um thick between two parallel planes, and the track on the circle of radius 8 mm. It starts inside the
// layer, heads towards its near face A and leaves through it after 0.16 mm. It comes back through A at 2.40 mm and
// leaves through the far face B at 2.64 mm. Its first arc, 2.8 mm, ends beyond B, and its chord crosses B only. The
// track leaves its start away from B: an aim at B would end the step on B, 2.5 mm past the exit through A, with the
// track outside the layer in between. As the curve's distance from B is not monotonic, the refinement is not aimed:
// the chord fraction refines the arc to 0.88 mm, which ends outside A. Its chord meets A, which the track heads
// towards, the next refinement is aimed at A, and the step ends where the track leaves through A.
TEST(FieldPropagatorRungeKuttaNavigation, LeavesAThinLayerThroughTheFaceThatItsChordDoesNotCross)
{
  constexpr double kExitA = 0.02, kReentryA = 0.30, kExitB = 0.33; // turning angles on the circle
  const auto a = CirclePoint(kExitA), b = CirclePoint(kReentryA);
  // Unit normal of A, pointing out of the layer and away from the circle's centre
  vecgeom::Vector3D<double> nA{b[1] - a[1], a[0] - b[0], 0.0};
  nA = nA.Unit();
  if (nA[1] > 0.0) nA = -1.0 * nA;
  const double dA = nA.Dot(a), dB = nA.Dot(CirclePoint(kExitB));
  ASSERT_LT(dB, 0.0); // the start, at the origin, lies inside the layer, dB < nA.r < dA
  ASSERT_GT(dA, 0.0);

  using Propagator = fieldPropagatorRungeKutta<DummyField, RecordingCircularPropagatorDriver, double, PlaneNavigator>;
  RecordingCircularPropagatorDriver::Reset();
  PlaneNavigator::Reset(nA, dA, /*withNormal=*/true);
  PlaneNavigator::AddPlane(-1.0 * nA, -dB);
  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  const auto currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);
  const double moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, /*physicsStep=*/20.0, SafeLengthForArc(2.8), position, direction, currentState,
      nextState, hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_NEAR(nA.Dot(position), dA, 1.0e-10);
  EXPECT_LE(DistanceFromCircle(position), fieldConstants::deltaIntersection);
  EXPECT_NEAR(moved, kExitA * kCircleRadius, 5.0 * fieldConstants::deltaIntersection);
}

// The track on a circle of radius 0.2 mm starts 10 um from the plane, leaves it, and turns back to cross it after
// 0.384 mm. Its first arc, 0.566 mm, turns by 162 degrees, and its chord meets the plane 5 % along. As the track leaves
// its start away from the plane, the curve's distance from the plane is not monotonic, and the refinement is not
// aimed: the chord fraction refines the arc to 0.031 mm, which ends short of the plane. The next arc ends where the
// first did; its chord meets the plane 16 % along, with the track again heading away from it, and this refinement is
// not aimed either, although the navigator gives the exact safety, the distance to the plane. With the plane's normal,
// the call runs exactly as without it.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotAimWhereTheTrackTurnsBackToThePlaneItLeft)
{
  constexpr double radius = 0.2, beta = 2.5, d = 0.01;
  const vecgeom::Vector3D<double> n{std::cos(beta), std::sin(beta), 0.0};

  const auto withoutAim           = CrossPlaneOnTightCircle(radius, n, d, 1.0, 0.316227766, /*normalKnown=*/false,
                                                            /*exactSafety=*/true);
  const unsigned int callsWithout = TightCircularPropagatorDriver::calls;
  const auto withAim              = CrossPlaneOnTightCircle(radius, n, d, 1.0, 0.316227766, /*normalKnown=*/true,
                                                            /*exactSafety=*/true);
  const unsigned int callsWith    = TightCircularPropagatorDriver::calls;

  EXPECT_TRUE(withAim.propagated);
  EXPECT_TRUE(withAim.nextState.IsOnBoundary());
  EXPECT_NEAR(n.Dot(withAim.position), d, 1.0e-10);
  // The first refinement, at the chord fraction 0.054 of the first arc
  EXPECT_NEAR(TightCircularPropagatorDriver::requestedSteps[1], 0.0543 * 0.565685, 1.0e-4);
  EXPECT_EQ(callsWith, callsWithout);
  EXPECT_EQ(withAim.moved, withoutAim.moved);
  EXPECT_EQ((withAim.position - withoutAim.position).Mag(), 0.0);
}

// A crossing in the middle of an arc of 0.6 mm on a circle of radius 1 mm, by a plane whose normal makes 0.4725 rad
// with the track there. The chord's crossing fraction is close to the curve's, and Newton's method converges in its
// first step. A further step only adds rounding errors. When one of them left the bracket of the crossing, it was
// replaced by the middle of the bracket, and the aim ended 8 um short of the plane, which cost three more arcs.
// Newton's method stops once it has converged, and the aimed arc is accepted.
TEST(FieldPropagatorRungeKuttaNavigation, StopsNewtonsMethodOnceTheAimHasConverged)
{
  constexpr double radius = 1.0, arc = 0.6, crossingArc = 0.3, angle = 0.4725;
  constexpr double phi = crossingArc / radius;
  const vecgeom::Vector3D<double> t{std::cos(phi), std::sin(phi), 0.0};
  const vecgeom::Vector3D<double> n{t[0] * std::cos(angle) - t[1] * std::sin(angle),
                                    t[0] * std::sin(angle) + t[1] * std::cos(angle), 0.0};
  const double d = n.Dot(vecgeom::Vector3D<double>{radius * std::sin(phi), radius * (1.0 - std::cos(phi)), 0.0});

  // The physics step is the arc, which the safe length does not limit.
  const auto result = CrossPlaneOnTightCircle(radius, n, d, arc, 10.0, /*normalKnown=*/true);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  EXPECT_NEAR(n.Dot(result.position), d, 1.0e-10);
  EXPECT_LE(std::abs((result.position - vecgeom::Vector3D<double>{0.0, radius, 0.0}).Length() - radius),
            fieldConstants::deltaIntersection);
  EXPECT_NEAR(result.moved, crossingArc, fieldConstants::deltaIntersection);
  // The first arc and the aimed one, which is accepted
  EXPECT_EQ(TightCircularPropagatorDriver::calls, 2u);
}

namespace {

// Navigator for the outside of a sphere, the sphere being the daughter. Steps are exact, and the normal at a crossing
// is the sphere's. The safety is zero, so every chord is navigated.
struct SphereNavigator {
  static constexpr double kBoundaryPush = 1.0e-8;
  inline static vecgeom::Vector3D<double> center{0.0, 0.0, 0.0};
  inline static double radius = 1.0;

  static void Reset(const vecgeom::Vector3D<double> &c, double r)
  {
    center = c;
    radius = r;
  }

  static double ComputeSafety(const vecgeom::Vector3D<double> &, const vecgeom::NavigationState &, double)
  {
    return 0.0;
  }

  static bool CrossedSurfaceNormal(const vecgeom::Vector3D<double> &crossing, const vecgeom::NavigationState &,
                                   const vecgeom::NavigationState &, vecgeom::Vector3D<double> &crossedNormal)
  {
    crossedNormal = (crossing - center).Unit();
    return true;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState)
  {
    // Entry into the sphere along the ray: |position + t direction - center| = radius
    const vecgeom::Vector3D<double> rel = position - center;
    const double b = rel.Dot(direction), c = rel.Mag2() - radius * radius;
    const double discriminant = b * b - c;
    if (c > 0.0 && b < 0.0 && discriminant > 0.0) {
      const double distance = -b - std::sqrt(discriminant);
      if (distance < step) {
        nextState = MakeState(kDaughterNavIndex, true);
        return distance;
      }
    }
    currentState.CopyTo(&nextState);
    nextState.SetBoundaryState(false);
    return step + 1.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState, long &hitSurfaceIndex)
  {
    hitSurfaceIndex = 0;
    return ComputeStepAndNextVolume(position, direction, step, currentState, nextState);
  }
};

} // namespace

// A small sphere, radius 0.075 mm, centred 0.038 mm inside a circle of radius 1 mm: the track enters it after 1.018 mm.
// The first arc, 1.265 mm, has its chord meet the sphere. The aim targets the plane tangent to the sphere where the
// chord meets it, which the track crosses after only 0.775 mm, so the aimed arc ends 0.24 mm short of the sphere, and
// its chord meets no surface. A full-sized arc from there, 1.265 mm again, would have a chord passing the sphere, and
// the step would end without a boundary, the track having passed through the sphere. The arc after the aimed one ends
// where the first arc ended instead, and its chord meets the sphere.
TEST(FieldPropagatorRungeKuttaNavigation, KeepsTheCrossingOfACurvedSurfaceAfterAnAimEndingShortOfIt)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, TightCircularPropagatorDriver, double, SphereNavigator>;
  const vecgeom::Vector3D<double> center{0.85, 0.55, 0.0};
  constexpr double sphereRadius = 0.075;
  TightCircularPropagatorDriver::Reset(1.0);
  SphereNavigator::Reset(center, sphereRadius);
  const auto circlePoint = [](double s) { return vecgeom::Vector3D<double>{std::sin(s), 1.0 - std::cos(s), 0.0}; };
  // Arc length to the track's entry into the sphere, by bisection
  double lo = 0.0, hi = 1.0e-3;
  while ((circlePoint(hi) - center).Length() > sphereRadius) {
    lo = hi;
    hi += 1.0e-3;
  }
  for (int i = 0; i < 100; ++i) {
    const double mid                                                = 0.5 * (lo + hi);
    ((circlePoint(mid) - center).Length() > sphereRadius ? lo : hi) = mid;
  }
  const double entryArc = 0.5 * (lo + hi);

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  const auto currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);
  const double moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, /*physicsStep=*/2.5, /*safeLength=*/std::sqrt(0.5), position, direction, currentState,
      nextState, hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  // The aimed arc ends well short of the sphere, and the arc after it ends where the first one did
  const auto &steps = TightCircularPropagatorDriver::requestedSteps;
  ASSERT_GE(TightCircularPropagatorDriver::calls, 3u);
  EXPECT_LT(steps[1], entryArc - 0.2);
  EXPECT_NEAR(steps[1] + steps[2], steps[0], 1.0e-12);

  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_EQ(nextState.GetNavIndex(), kDaughterNavIndex);
  EXPECT_NEAR((position - center).Length(), sphereRadius, 1.0e-10);
  EXPECT_LE(std::abs((position - vecgeom::Vector3D<double>{0.0, 1.0, 0.0}).Length() - 1.0),
            fieldConstants::deltaIntersection);
  EXPECT_NEAR(moved, entryArc, fieldConstants::deltaIntersection);
}

namespace {

// Starts on the circle's start point and propagates towards the plane x = 1.5 mm, which the first 2 mm chord meets
// three quarters along it, about 0.05 mm from the track. A second plane, at 83 degrees to the start direction and by
// default 50 nm ahead along it, stands for the face of an overlapping volume: the first chord turns away from it (by
// 7.2 degrees), but the refined chord, closer to the start direction, meets it 4.4 times as far ahead, at about 0.2 um.
PlaneCrossingResult CrossPlaneNextToOverlappingFace(bool startOnBoundary, double overlapAhead = 5.0e-5)
{
  using Propagator = fieldPropagatorRungeKutta<DummyField, RecordingCircularPropagatorDriver, double, PlaneNavigator>;
  RecordingCircularPropagatorDriver::Reset();
  PlaneNavigator::Reset({1.0, 0.0, 0.0}, 1.5);
  const double overlapAngle = 83.0 * (std::acos(-1.0) / 180.0);
  const vecgeom::Vector3D<double> overlapNormal{std::cos(overlapAngle), -std::sin(overlapAngle), 0.0};
  PlaneNavigator::AddPlane(overlapNormal, overlapNormal.Dot(vecgeom::Vector3D<double>{overlapAhead, 0.0, 0.0}));

  PlaneCrossingResult result;
  result.position         = {0.0, 0.0, 0.0};
  result.direction        = {1.0, 0.0, 0.0};
  const auto currentState = MakeState(kParentNavIndex, startOnBoundary);
  long hitSurfaceIndex    = -1;
  int itersDone           = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(result.position, 0.0);
  result.moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, /*physicsStep=*/10.0,
      // a step that starts on a boundary takes its first arc at safeLength
      startOnBoundary ? 2.0 : SafeLengthForArc(2.0), result.position, result.direction, currentState, result.nextState,
      hitSurfaceIndex, result.propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);
  return result;
}

} // namespace

// Away from a boundary, the refinement finds the face that the first chord missed and ends the step there, a fraction
// of a micrometre ahead. Next to a volume overlap, such steps can shuttle the track between the overlapping volumes.
TEST(FieldPropagatorRungeKuttaNavigation, RefinedChordFindsFaceThatFirstChordMisses)
{
  const auto result = CrossPlaneNextToOverlappingFace(/*startOnBoundary=*/false);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  EXPECT_EQ(RecordingCircularPropagatorDriver::calls, 2u);
  EXPECT_GT(result.moved, 1.0e-4);
  EXPECT_LT(result.moved, 1.0e-3);
}

// In a step that starts on a boundary, the refinement of the first chord meets the face next to the start, in the first
// half of the refined chord: another surface than the one being refined. The first chord is integrated again and its
// crossing accepted as found, so the step reaches the plane x = 1.5 mm, as without refinement.
TEST(FieldPropagatorRungeKuttaNavigation, TakesFirstChordAgainWhenItsRefinementMeetsAnotherSurface)
{
  const auto result = CrossPlaneNextToOverlappingFace(/*startOnBoundary=*/true);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  ASSERT_EQ(RecordingCircularPropagatorDriver::calls, 3u);
  EXPECT_EQ(PlaneNavigator::stepCalls, 3);
  EXPECT_DOUBLE_EQ(RecordingCircularPropagatorDriver::requestedSteps[2],
                   RecordingCircularPropagatorDriver::requestedSteps[0]);
  EXPECT_NEAR(result.position[0], 1.5, 1.0e-12);
  EXPECT_GT(result.moved, 1.0);
}

// The same with the face 0.02 nm ahead, as for volumes that overlap by rounding: the refined chord meets it 0.09 nm
// ahead, within the boundary ambiguity of the navigator, where a crossing would otherwise be taken as a tiny boundary
// step. The first chord is taken again here too, and the step reaches the plane x = 1.5 mm.
TEST(FieldPropagatorRungeKuttaNavigation, TakesFirstChordAgainWhenItsRefinementMeetsAnotherSurfaceWithinAmbiguity)
{
  const auto result = CrossPlaneNextToOverlappingFace(/*startOnBoundary=*/true, /*overlapAhead=*/2.0e-8);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  ASSERT_EQ(RecordingCircularPropagatorDriver::calls, 3u);
  EXPECT_DOUBLE_EQ(RecordingCircularPropagatorDriver::requestedSteps[2],
                   RecordingCircularPropagatorDriver::requestedSteps[0]);
  EXPECT_NEAR(result.position[0], 1.5, 1.0e-12);
  EXPECT_GT(result.moved, 1.0);
}

namespace {

using UniformEquation = MagneticFieldEquation<UniformMagneticField>;
using UniformRkDriver = RkIntegrationDriver<DormandPrinceRK45<UniformEquation, UniformMagneticField, kNvar, double>,
                                            double, int, UniformEquation, UniformMagneticField>;

// The RK driver of the kernels, recording the requested arcs and where each integration ended.
struct RecordingRkDriver {
  inline static std::array<double, 16> requestedSteps{};
  inline static std::array<vecgeom::Vector3D<double>, 16> ends{};
  inline static unsigned int calls = 0;

  static double Advance(vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &momentum, int charge,
                        double step, const UniformMagneticField &field, double dydx[kNvar], double &lastGoodStep,
                        unsigned int maxTrials, int chordIters, double *maxFieldSq)
  {
    const double advanced = UniformRkDriver::Advance(position, momentum, charge, step, field, dydx, lastGoodStep,
                                                     maxTrials, chordIters, maxFieldSq);
    if (calls < ends.size()) {
      requestedSteps[calls] = step;
      ends[calls]           = position;
    }
    ++calls;
    return advanced;
  }
};

} // namespace

namespace {

// Field along z: weak up to z = rampStart, rising linearly to strong at z = rampEnd, strong up to z = fallStart,
// falling linearly to weak at z = fallEnd, weak beyond.
struct RampMagneticField {
  double weak;
  double strong;
  double rampStart = 0.5;
  double rampEnd   = 1.5;
  double fallStart = std::numeric_limits<double>::infinity();
  double fallEnd   = std::numeric_limits<double>::infinity();

  template <typename Real_t>
  Real_t Bz(Real_t z) const
  {
    double fraction = std::clamp((double(z) - rampStart) / (rampEnd - rampStart), 0.0, 1.0);
    if (double(z) > fallStart)
      fraction = std::min(fraction, std::clamp((fallEnd - double(z)) / (fallEnd - fallStart), 0.0, 1.0));
    return Real_t(weak + fraction * (strong - weak));
  }
  template <typename Real_t>
  void Evaluate(const vecgeom::Vector3D<Real_t> &position, vecgeom::Vector3D<Real_t> &fieldValue) const
  {
    fieldValue.Set(0, 0, Bz(position[2]));
  }
  template <typename Real_t>
  vecgeom::Vector3D<Real_t> Evaluate(Real_t, Real_t, Real_t z) const
  {
    return {0, 0, Bz(z)};
  }
  template <typename Real_t>
  vecgeom::Vector3D<Real_t> Evaluate(const vecgeom::Vector3D<Real_t> &position) const
  {
    return {0, 0, Bz(position[2])};
  }
};

using RampEquation = MagneticFieldEquation<RampMagneticField>;
using RampRkDriver = RkIntegrationDriver<DormandPrinceRK45<RampEquation, RampMagneticField, kNvar, double>, double, int,
                                         RampEquation, RampMagneticField>;

// The RK driver of the kernels in the ramp field, recording the requested arcs.
struct RecordingRampRkDriver {
  inline static std::array<double, 16> requestedSteps{};
  inline static unsigned int calls = 0;

  static double Advance(vecgeom::Vector3D<double> &position, vecgeom::Vector3D<double> &momentum, int charge,
                        double step, const RampMagneticField &field, double dydx[kNvar], double &lastGoodStep,
                        unsigned int maxTrials, int chordIters, double *maxFieldSq)
  {
    if (calls < requestedSteps.size()) requestedSteps[calls] = step;
    ++calls;
    return RampRkDriver::Advance(position, momentum, charge, step, field, dydx, lastGoodStep, maxTrials, chordIters,
                                 maxFieldSq);
  }
};

} // namespace

// An electron spirals along z on a helix of radius 0.65 deltaChord in a 3.8 T field, at 0.1 rad to the field. Its step
// starts where the field is six times weaker and, as in the kernels, takes the safe length of the field there. Beyond
// 1.5 mm the field is 3.8 T, and the first arc turns by more than a full turn. Its chord would be farther than
// deltaChord from it, and beyond half a turn the chord distance on this helix grows much more slowly than with the
// square of the arc, so that retries would shorten the arc by only a few per cent each. The turn cap integrates the
// arc again with 0.45 turns at the turning rate of the strong field, the largest that its integration used, and limits
// the next arc to the same length. The chords of these arcs are within deltaChord, and the track moves on.
TEST(FieldPropagatorRungeKuttaNavigation, IntegratesAnArcOfMoreThanHalfATurnAgainWithTheTurnCap)
{
  using Propagator    = fieldPropagatorRungeKutta<RampMagneticField, RecordingRampRkDriver, double, PlaneNavigator>;
  const double strong = float(3.8 * copcore::units::tesla); // as a float field stores it
  const RampMagneticField field{strong / 6.0, strong};
  constexpr int charge  = -1;
  const double mass     = copcore::units::kElectronMassC2;
  const double alpha    = 0.1;
  const double radius   = 0.65 * fieldConstants::deltaChord;
  const double momentum = std::abs(fieldConstants::kB2C) * strong * radius / std::sin(alpha);
  const double kinE     = std::sqrt(momentum * momentum + mass * mass) - mass;
  // The momentum as the propagator computes it from the kinetic energy
  const double momentumMag                       = std::sqrt(kinE * (kinE + 2.0 * mass));
  const vecgeom::Vector3D<double> startDirection = {std::sin(alpha), 0.0, std::cos(alpha)};
  vecgeom::Vector3D<double> momentumVec          = momentumMag * startDirection;
  vecgeom::Vector3D<double> position             = {0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> startField           = field.Evaluate(position);
  const double safeLength                        = Propagator::ComputeSafeLength(momentumVec, startField, charge);
  const double strongTurnRate                    = std::abs(fieldConstants::kB2C) * strong / momentumMag;
  ASSERT_GT(kChordArcFactor * safeLength * strongTurnRate, 2.0 * std::acos(-1.0));
  const double cappedArc = Propagator::kTurnCapFraction * std::acos(-1.0) / strongTurnRate;
  PlaneNavigator::Reset({0.0, 0.0, 1.0}, 1.0e6); // never reached

  RecordingRampRkDriver::calls        = 0;
  vecgeom::Vector3D<double> direction = startDirection;
  const auto currentState             = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);
  const double moved = Propagator::ComputeStepAndNextVolume(
      field, kinE, mass, charge, /*physicsStep=*/100.0, safeLength, position, direction, currentState, nextState,
      hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  ASSERT_GE(RecordingRampRkDriver::calls, 3u);
  EXPECT_DOUBLE_EQ(RecordingRampRkDriver::requestedSteps[0], kChordArcFactor * safeLength);
  EXPECT_NEAR(RecordingRampRkDriver::requestedSteps[1], cappedArc, 1.0e-12 * cappedArc);
  EXPECT_NEAR(RecordingRampRkDriver::requestedSteps[2], cappedArc, 1.0e-12 * cappedArc);
  EXPECT_GT(moved, 2.0 * cappedArc);
  EXPECT_FALSE(nextState.IsOnBoundary());
}

// An electron of 0.1 MeV/c moves along a uniform 4 T field, 0.1 mm from a plane parallel to it. Across the field it
// would circle it 12 times per mm, but along it the track does not bend: its helix has no width, and the turn cap does
// not limit its arcs. The 2 m step takes one arc. Capped with the magnitude of the field alone, the arcs took 0.45
// turns about the field, 0.24 mm: the call ended after 2.1 mm, short of the step, and the track was killed as a looper
// later.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotLimitTheArcsOfATrackMovingAlongTheField)
{
  using Propagator = fieldPropagatorRungeKutta<UniformMagneticField, RecordingRkDriver, double, PlaneNavigator>;
  const UniformMagneticField field(vecgeom::Vector3D<float>(0.f, 0.f, float(4.0 * copcore::units::tesla)));
  constexpr int charge                  = -1;
  const double mass                     = copcore::units::kElectronMassC2;
  const double momentum                 = 0.1 * copcore::units::MeV;
  const double kinE                     = std::sqrt(momentum * momentum + mass * mass) - mass;
  const double physicsStep              = 2.0 * copcore::units::meter;
  vecgeom::Vector3D<double> position    = {0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction   = {0.0, 0.0, 1.0};
  vecgeom::Vector3D<double> momentumVec = std::sqrt(kinE * (kinE + 2.0 * mass)) * direction;
  vecgeom::Vector3D<double> fieldValue  = field.Evaluate(position);
  const double safeLength               = Propagator::ComputeSafeLength(momentumVec, fieldValue, charge);
  PlaneNavigator::Reset({1.0, 0.0, 0.0}, 0.1);
  PlaneNavigator::exactSafety = true;

  RecordingRkDriver::calls = 0;
  const auto currentState  = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, PlaneNavigator::ComputeSafety(position, currentState, physicsStep));
  const double moved = Propagator::ComputeStepAndNextVolume(
      field, kinE, mass, charge, physicsStep, safeLength, position, direction, currentState, nextState, hitSurfaceIndex,
      propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  EXPECT_TRUE(propagated);
  EXPECT_EQ(moved, physicsStep);
  EXPECT_FALSE(nextState.IsOnBoundary());
  EXPECT_EQ(RecordingRkDriver::calls, 1u);
}

// As above in mixed precision, with the float RK driver of the kernels and a field of (1, 1, 1) T: an electron of
// 0.87 MeV/c moves along it, 0.1 mm from a plane parallel to it, and its 2 m step takes the full length in one call.
// The field across the momentum was computed as |B|^2 - (B.p / p)^2, which cancels: its float residual limited the
// arcs with the turn cap, and the call ended after 42 mm.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotLimitTheArcsOfATrackMovingAlongTheFieldInMixedPrecision)
{
  using Field         = UniformMagneticField;
  using AnchoredField = OffsetMagneticField<Field>;
  using Equation      = MagneticFieldEquation<AnchoredField>;
  using Stepper       = DormandPrinceRK45<Equation, AnchoredField, kNvar, float>;
  using Driver        = RkIntegrationDriver<Stepper, float, int, Equation, AnchoredField>;
  using Propagator    = fieldPropagatorRungeKutta<Field, Driver, float, PlaneNavigator>;
  const float tesla   = float(copcore::units::tesla);
  const Field field(vecgeom::Vector3D<float>(tesla, tesla, tesla));
  constexpr int charge                  = -1;
  const double mass                     = copcore::units::kElectronMassC2;
  const double momentum                 = std::sqrt(3.0) * 0.5 * copcore::units::MeV;
  const double kinE                     = std::sqrt(momentum * momentum + mass * mass) - mass;
  const double physicsStep              = 2.0 * copcore::units::meter;
  vecgeom::Vector3D<double> position    = {0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction   = vecgeom::Vector3D<double>{1.0, 1.0, 1.0}.Unit();
  vecgeom::Vector3D<double> momentumVec = std::sqrt(kinE * (kinE + 2.0 * mass)) * direction;
  vecgeom::Vector3D<float> fieldValue   = field.Evaluate(0.f, 0.f, 0.f);
  const double safeLength               = Propagator::ComputeSafeLength(momentumVec, fieldValue, charge);
  PlaneNavigator::Reset(vecgeom::Vector3D<double>{1.0, -1.0, 0.0}.Unit(), 0.1);
  PlaneNavigator::exactSafety = true;

  const auto currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, PlaneNavigator::ComputeSafety(position, currentState, physicsStep));
  const double moved = Propagator::ComputeStepAndNextVolume(
      field, kinE, mass, charge, physicsStep, safeLength, position, direction, currentState, nextState, hitSurfaceIndex,
      propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  EXPECT_TRUE(propagated);
  EXPECT_NEAR(moved, physicsStep, 1.0e-5 * physicsStep);
  EXPECT_FALSE(nextState.IsOnBoundary());
}

// An electron in a uniform 3.8 T field moves across it on a circle of radius 1.3 deltaChord. Its first arc turns by
// 0.99 pi, within the turn cap, and its chord, 1.28 deltaChord from it, is retried. Towards half a turn the chord
// distance grows more slowly than with the square of the arc: the retry, 0.86 pi, is still 1.01 deltaChord from its
// chord. The second retry takes half the arc.
TEST(FieldPropagatorRungeKuttaNavigation, HalvesTheArcWhenARetryIsTooFarAgain)
{
  using Propagator = fieldPropagatorRungeKutta<UniformMagneticField, RecordingRkDriver, double, PlaneNavigator>;
  const UniformMagneticField field(vecgeom::Vector3D<float>(0.f, 0.f, float(3.8 * copcore::units::tesla)));
  const double fieldValue = double(float(3.8 * copcore::units::tesla));
  constexpr int charge    = -1;
  const double mass       = copcore::units::kElectronMassC2;
  const double radius     = 1.3 * fieldConstants::deltaChord;
  const double momentum   = std::abs(fieldConstants::kB2C) * fieldValue * radius;
  const double kinE       = std::sqrt(momentum * momentum + mass * mass) - mass;
  const double pi         = std::acos(-1.0);
  // The first arc outside the geometry safety is kChordArcFactor safeLength.
  const double firstArc   = 0.99 * pi * radius;
  const double safeLength = firstArc / Propagator::kChordArcFactor;
  PlaneNavigator::Reset({0.0, 0.0, 1.0}, 1.0e6); // never reached

  RecordingRkDriver::calls            = 0;
  vecgeom::Vector3D<double> position  = {0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction = {1.0, 0.0, 0.0};
  const auto currentState             = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);
  const double moved = Propagator::ComputeStepAndNextVolume(
      field, kinE, mass, charge, /*physicsStep=*/100.0, safeLength, position, direction, currentState, nextState,
      hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  ASSERT_GE(RecordingRkDriver::calls, 3u);
  EXPECT_NEAR(RecordingRkDriver::requestedSteps[0], firstArc, 1.0e-12 * firstArc);
  EXPECT_NEAR(RecordingRkDriver::requestedSteps[1], 0.86 * pi * radius, 0.01 * pi * radius);
  EXPECT_NEAR(RecordingRkDriver::requestedSteps[2],
              Propagator::kRepeatedRetryFraction * RecordingRkDriver::requestedSteps[1], 1.0e-12);
  EXPECT_GT(moved, 0.0);
  EXPECT_FALSE(nextState.IsOnBoundary());
}

namespace {

// An electron of momentum momentumMag in 3.8 T starts on a boundary, along x. Its first chord meets the plane normal to
// x at three quarters of its length, and the refined chord meets the face of an overlapping volume 50 nm ahead, which
// the first chord turns away from. The first chord is then taken again: the step must end at its crossing of the plane.
void ExpectFirstChordTakenAgainExactly(double momentumMag)
{
  using Propagator = fieldPropagatorRungeKutta<UniformMagneticField, RecordingRkDriver, double, PlaneNavigator>;
  const UniformMagneticField field(vecgeom::Vector3D<float>(0.f, 0.f, float(3.8 * copcore::units::tesla)));
  constexpr int charge                           = -1;
  const double mass                              = copcore::units::kElectronMassC2;
  const double kinE                              = std::sqrt(momentumMag * momentumMag + mass * mass) - mass;
  const vecgeom::Vector3D<double> start          = {0.0, 0.0, 0.0};
  const vecgeom::Vector3D<double> startDirection = {1.0, 0.0, 0.0};
  // The momentum as the propagator computes it from the kinetic energy
  vecgeom::Vector3D<double> momentum   = std::sqrt(kinE * (kinE + 2.0 * mass)) * startDirection;
  vecgeom::Vector3D<double> fieldValue = field.Evaluate(start);
  // The step starts on a boundary, so its first arc is ComputeSafeLength's length, as computed here.
  const double safeLength = Propagator::ComputeSafeLength(momentum, fieldValue, charge);
  const double chordArc   = safeLength;

  // The first chord and the refined chord, integrated as the propagator does.
  double dydx[kNvar];
  double hint                        = 0.0;
  vecgeom::Vector3D<double> firstEnd = start;
  vecgeom::Vector3D<double> firstMom = momentum;
  const double firstArc = UniformRkDriver::Advance(firstEnd, firstMom, charge, chordArc, field, dydx, hint, 30, 0);
  vecgeom::Vector3D<double> refinedEnd = start;
  vecgeom::Vector3D<double> refinedMom = momentum;
  UniformRkDriver::Advance(refinedEnd, refinedMom, charge, 0.75 * firstArc, field, dydx, hint, 30, 1);
  const auto firstChord   = (firstEnd - start).Unit();
  const auto refinedChord = (refinedEnd - start).Unit();

  // The plane normal to the start direction, and the face of the overlapping volume, perpendicular to the mean of the
  // two chord directions.
  const double planeX = 0.75 * firstEnd[0];
  const auto mean     = (firstChord + refinedChord).Unit();
  vecgeom::Vector3D<double> faceNormal{mean[1], -mean[0], 0.0};
  if (faceNormal.Dot(refinedChord) < 0.0) faceNormal = -faceNormal;
  ASSERT_LT(faceNormal.Dot(firstChord), 0.0);
  ASSERT_GT(faceNormal[0], 0.0);
  PlaneNavigator::Reset({1.0, 0.0, 0.0}, planeX);
  PlaneNavigator::AddPlane(faceNormal, faceNormal.Dot(vecgeom::Vector3D<double>{5.0e-5, 0.0, 0.0}));

  RecordingRkDriver::calls            = 0;
  vecgeom::Vector3D<double> position  = start;
  vecgeom::Vector3D<double> direction = startDirection;
  const auto currentState             = MakeState(kParentNavIndex, true);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);
  const double moved = Propagator::ComputeStepAndNextVolume(
      field, kinE, mass, charge, 10.0 * chordArc, safeLength, position, direction, currentState, nextState,
      hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  ASSERT_EQ(RecordingRkDriver::calls, 3u);
  EXPECT_EQ(RecordingRkDriver::requestedSteps[2], RecordingRkDriver::requestedSteps[0]);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(RecordingRkDriver::ends[0][i], firstEnd[i]);
    EXPECT_EQ(RecordingRkDriver::ends[2][i], RecordingRkDriver::ends[0][i]);
  }
  EXPECT_NEAR(position[0], planeX, 1.0e-12);
  EXPECT_GT(moved, 0.5 * planeX);
}

} // namespace

// With the RK driver of the kernels, an electron of 0.1 MeV/c in 3.8 T (radius 0.09 mm) starts on a boundary. Its
// first chord, integrated in several pieces, meets a plane at three quarters of its length, and the refined chord meets
// the face of an overlapping volume 50 nm ahead, which the first chord turns away from. The first chord is then taken
// again. It is integrated with the same arc and step hint as the first time, not with the hint left by the refined arc:
// it ends exactly where it did, and the step ends at its crossing of the plane, as without refinement.
TEST(FieldPropagatorRungeKuttaNavigation, TakesFirstChordAgainExactlyAsFirstIntegrated)
{
  ExpectFirstChordTakenAgainExactly(0.1 * copcore::units::MeV);
}

// As above, on a circle of radius 0.056 mm (64 keV/c): the first arc, the safe length, turns by 0.95 pi, more than
// the 0.45 turns to which the turn cap limits the later arcs of the call. The first chord taken again is not limited:
// it ends exactly where it did.
TEST(FieldPropagatorRungeKuttaNavigation, TakesFirstChordAgainExactlyWhenItTurnsByMoreThanTheTurnCap)
{
  const double fieldValue = double(float(3.8 * copcore::units::tesla));
  const double firstTurn  = 0.95 * std::acos(-1.0);
  // On a circle, the safe length sqrt(2 deltaChord R) turns by sqrt(2 deltaChord / R).
  const double radius = 2.0 * fieldConstants::deltaChord / (firstTurn * firstTurn);
  ExpectFirstChordTakenAgainExactly(std::abs(fieldConstants::kB2C) * fieldValue * radius);
}

// An electron in 3.8 T along z moves on a helix of radius 0.025 mm about the field, with 30 % of its momentum across
// the field: it turns by 12 rad per mm. The helix is narrower than deltaChord, so no chord check shortens its first
// arc, kChordArcFactor safeLength = 0.667 mm, which turns by 8 rad. Along it the track crosses the plane at 0.109 mm,
// leaves it at 0.388 mm and crosses it again at 0.559 mm. The Hermite curve of so long an arc does not follow the
// track: an aim landed past the first two crossings, the aimed chord missed the plane, and the step ended at the third
// crossing. With the turn cap, no arc outside the geometry safety turns by more than half a turn: the first arc is
// integrated again with 0.45 turns, and the step ends at the first crossing.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotAimOnArcsThatTurnByMoreThanHalfATurn)
{
  using Propagator = fieldPropagatorRungeKutta<UniformMagneticField, RecordingRkDriver, double, PlaneNavigator>;
  const UniformMagneticField field(vecgeom::Vector3D<float>(0.f, 0.f, float(3.8 * copcore::units::tesla)));
  const double fieldValue = double(float(3.8 * copcore::units::tesla));
  constexpr int charge    = -1;
  const double mass       = copcore::units::kElectronMassC2;
  constexpr double radius = 0.025, across = 0.3;
  const double momentumMag                       = std::abs(fieldConstants::kB2C) * fieldValue * radius / across;
  const double kinE                              = std::sqrt(momentumMag * momentumMag + mass * mass) - mass;
  const vecgeom::Vector3D<double> start          = {0.0, 0.0, 0.0};
  const vecgeom::Vector3D<double> startDirection = {across, 0.0, std::sqrt(1.0 - across * across)};
  vecgeom::Vector3D<double> momentum             = momentumMag * startDirection;
  vecgeom::Vector3D<double> fieldAtStart         = field.Evaluate(start);
  const double safeLength                        = Propagator::ComputeSafeLength(momentum, fieldAtStart, charge);
  const double firstArc                          = Propagator::kChordArcFactor * safeLength;
  const double turnRate                          = across / radius;
  ASSERT_GT(firstArc * turnRate, 2.0 * std::acos(-1.0));

  // The helix bends towards +y. Arc lengths of its crossings with the plane within the first arc:
  const auto helix = [&](double s) {
    return vecgeom::Vector3D<double>{radius * std::sin(turnRate * s), radius * (1.0 - std::cos(turnRate * s)),
                                     startDirection[2] * s};
  };
  const vecgeom::Vector3D<double> planeNormal = {0.4, 0.9, 0.04717281765};
  const auto n                                = planeNormal.Unit();
  const double d                              = 0.03125 / planeNormal.Mag();
  std::vector<double> crossings;
  for (double s = 0.0; s < firstArc; s += 1.0e-3) {
    double lo = s, hi = s + 1.0e-3;
    const bool below = n.Dot(helix(lo)) < d;
    if ((n.Dot(helix(hi)) < d) == below) continue;
    for (int i = 0; i < 100; ++i) {
      const double mid                             = 0.5 * (lo + hi);
      ((n.Dot(helix(mid)) < d) == below ? lo : hi) = mid;
    }
    crossings.push_back(0.5 * (lo + hi));
  }
  ASSERT_EQ(crossings.size(), 3u);

  PlaneNavigator::Reset(n, d);
  RecordingRkDriver::calls            = 0;
  vecgeom::Vector3D<double> position  = start;
  vecgeom::Vector3D<double> direction = startDirection;
  const auto currentState             = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);
  const double moved = Propagator::ComputeStepAndNextVolume(
      field, kinE, mass, charge, 2.0 * firstArc, safeLength, position, direction, currentState, nextState,
      hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  EXPECT_DOUBLE_EQ(RecordingRkDriver::requestedSteps[0], firstArc);
  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_NEAR(n.Dot(position), d, 1.0e-12);
  EXPECT_NEAR(moved, crossings[0], fieldConstants::deltaIntersection);
}

namespace {

struct RampPlaneSteps {
  std::vector<double> crossings; ///< arc lengths at which the track crosses the plane, from below
  double moved         = 0.0;    ///< by all steps
  bool onBoundary      = false;  ///< the last step ended on the plane
  double planeDistance = 0.0;    ///< of the end position from the plane
};

// An electron that turns about the ramp field at strongRate (rad/mm) where the field is strong starts at the origin
// along (across, 0, sqrt(1 - across^2)) towards the plane planeNormal.r = planeOffset. As in the kernels, it takes
// steps of the propagator, each with the safe length of the field at its start, until one ends on the plane or the
// steps cover physicsStep (at most 10 steps). The field does not change the momentum along z, so after the arc length s
// the track is at z = sqrt(1 - across^2) s, and its direction across the field has turned by the integral of the
// turning rate. The crossings of the plane are found along the track with steps of 1 nm.
RampPlaneSteps StepTowardsPlaneInRampField(const RampMagneticField &field, double strongRate, double across,
                                           const vecgeom::Vector3D<double> &planeNormal, double planeOffset,
                                           double physicsStep)
{
  using Propagator      = fieldPropagatorRungeKutta<RampMagneticField, RecordingRampRkDriver, double, PlaneNavigator>;
  constexpr int charge  = -1;
  const double mass     = copcore::units::kElectronMassC2;
  const double momentum = std::abs(fieldConstants::kB2C) * field.strong / strongRate;
  const double kinE     = std::sqrt(momentum * momentum + mass * mass) - mass;
  const double momentumMag = std::sqrt(kinE * (kinE + 2.0 * mass)); // as the propagator computes it
  const double along       = std::sqrt(1.0 - across * across);
  const auto n             = planeNormal.Unit();
  const double d           = planeOffset / planeNormal.Mag();

  RampPlaneSteps result;
  const auto turnRate = [&](double s) { return std::abs(fieldConstants::kB2C) * field.Bz(along * s) / momentumMag; };
  constexpr double h  = 1.0e-6;
  double phi = 0.0, x = 0.0, y = 0.0, previous = -d;
  for (double s = 0.0; s < physicsStep; s += h) {
    // The helix bends towards +y.
    const double midPhi = phi + 0.5 * h * turnRate(s);
    x += h * across * std::cos(midPhi);
    y += h * across * std::sin(midPhi);
    phi += h * turnRate(s + 0.5 * h);
    const double current = n.Dot(vecgeom::Vector3D<double>{x, y, along * (s + h)}) - d;
    if (previous < 0.0 && current >= 0.0) result.crossings.push_back(s + h * previous / (previous - current));
    previous = current;
  }

  vecgeom::Vector3D<double> position  = {0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction = {across, 0.0, along};
  PlaneNavigator::Reset(n, d);
  RecordingRampRkDriver::calls = 0;
  const auto currentState      = MakeState(kParentNavIndex, false);
  for (int i = 0; i < 10 && !result.onBoundary && result.moved < physicsStep; ++i) {
    vecgeom::Vector3D<double> momentumVec = momentumMag * direction;
    vecgeom::Vector3D<double> fieldValue  = field.Evaluate(position);
    const double safeLength               = Propagator::ComputeSafeLength(momentumVec, fieldValue, charge);
    vecgeom::NavigationState nextState;
    long hitSurfaceIndex = -1;
    bool propagated      = false;
    int itersDone        = 0;
    SafetyCache safetyCache;
    safetyCache.Refresh(position, 0.0);
    result.moved += Propagator::ComputeStepAndNextVolume(
        field, kinE, mass, charge, physicsStep - result.moved, safeLength, position, direction, currentState, nextState,
        hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);
    result.onBoundary = nextState.IsOnBoundary();
  }
  result.planeDistance = n.Dot(position) - d;
  return result;
}

} // namespace

// The track turns about a field along z at 1 rad/mm up to z = 0.15 mm and at 12 rad/mm beyond z = 0.25 mm, with 30 %
// of its momentum across the field: on a helix of radius 0.025 mm there. It crosses the plane at 0.968 mm, leaves it
// and crosses it again at 1.338 mm. A refined arc whose chord missed the plane moved the track into the strong field,
// where the next arc turned by 8 rad. With the turning rate where the step started, 1 rad/mm, the aim applied to that
// arc, and the step ended at 1.263 mm, 0.3 mm past the first crossing. The turn of each arc is bounded with the fields
// that its own integration used, and the track reaches the plane at its first crossing.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotAimWithTheTurningRateOfAnEarlierChordStart)
{
  const double strong = float(3.8 * copcore::units::tesla); // as a float field stores it
  const RampMagneticField field{strong / 12.0, strong, 0.15, 0.25};
  const auto steps = StepTowardsPlaneInRampField(field, /*strongRate=*/12.0, /*across=*/0.3, {-0.88, 0.47, 0.096},
                                                 0.063, /*physicsStep=*/1.5);

  ASSERT_GE(steps.crossings.size(), 2u);
  EXPECT_TRUE(steps.onBoundary);
  EXPECT_NEAR(steps.planeDistance, 0.0, 1.0e-12);
  EXPECT_NEAR(steps.moved, steps.crossings[0], 0.01);
}

// The track turns at 3.3 rad/mm up to z = 0.1 mm and at 21 rad/mm beyond z = 0.23 mm, with 57 % of its momentum across
// the field. Its first arc, 0.92 mm, turns by 3.0 rad at the turning rate of its start, but by about 16 rad along the
// track, which crosses the plane at 0.442 mm and again at 0.646 mm. Aimed with the rate of its start, the arc was
// refined to 0.39 mm, and the step ended at the second crossing. At the largest field that the integration of the arc
// used, at its end, the arc turns by 19 rad. It is integrated again with 0.45 turns at that turning rate (turn cap),
// and the track reaches the plane at its first crossing.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotAimOnArcsIntoAStrongerFieldThatTurnByMoreThanHalfATurn)
{
  const double strong = float(3.8 * copcore::units::tesla); // as a float field stores it
  const RampMagneticField field{strong / 6.4, strong, 0.1, 0.23};
  const auto steps = StepTowardsPlaneInRampField(field, /*strongRate=*/21.0, /*across=*/0.57, {0.15, -0.95, 0.26},
                                                 0.066, /*physicsStep=*/1.43);

  ASSERT_GE(steps.crossings.size(), 2u);
  EXPECT_TRUE(steps.onBoundary);
  EXPECT_NEAR(steps.planeDistance, 0.0, 1.0e-12);
  EXPECT_NEAR(steps.moved, steps.crossings[0], 0.01);
}

// The track turns at 1.85 rad/mm up to z = 0.434 mm, at 12.2 rad/mm from z = 0.467 mm to z = 0.765 mm and again at
// 1.85 rad/mm beyond z = 0.978 mm, with 38.4 % of its momentum across the field. Its first arc, 1.50 mm, ends where the
// field is weak, as it starts, and turns by 2.8 rad at the turning rate of either end, but by 7.5 rad along the track,
// which crosses the plane at 0.506 mm and again at 1.040 mm. Aimed with the rates of its ends, the arc was refined past
// the first crossing, and the step ended at the second one. At the largest field that the integration of the arc used,
// it turns by 18 rad. It is integrated again with 0.45 turns at that turning rate (turn cap), and the track reaches
// the plane at its first crossing.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotAimOnArcsThroughAStrongerFieldThatTurnByMoreThanHalfATurn)
{
  const double strong = float(3.8 * copcore::units::tesla); // as a float field stores it
  const RampMagneticField field{strong / 6.6, strong, 0.434, 0.467, 0.765, 0.978};
  const auto steps = StepTowardsPlaneInRampField(field, /*strongRate=*/12.2, /*across=*/0.384, {0.488, 0.873, 0.016},
                                                 0.163, /*physicsStep=*/2.03);

  ASSERT_GE(steps.crossings.size(), 2u);
  EXPECT_TRUE(steps.onBoundary);
  EXPECT_NEAR(steps.planeDistance, 0.0, 1.0e-12);
  EXPECT_NEAR(steps.moved, steps.crossings[0], 0.01);
}

namespace {

// Field along z that depends on x only. It bends an electron of the given momentum that starts at the origin along the
// curve y(x) = -0.024 x + 0.02475 x^2 + (0.2 / pi) sin(pi x / 2) (mm) onto that curve: Bz(x) = curvature(x) p / |kB2C|,
// positive where the curve bends towards +y. The curvature changes sign at x = 0.46 mm and x = 1.54 mm.
struct BendingBackMagneticField {
  double momentum;

  static double Slope(double x)
  {
    const double pi = std::acos(-1.0);
    return -0.024 + 0.0495 * x + 0.1 * std::cos(0.5 * pi * x);
  }
  static double Curve(double x)
  {
    const double pi = std::acos(-1.0);
    return -0.024 * x + 0.02475 * x * x + (0.2 / pi) * std::sin(0.5 * pi * x);
  }
  template <typename Real_t>
  Real_t Bz(Real_t x) const
  {
    const double pi        = std::acos(-1.0);
    const double slope     = Slope(double(x));
    const double curvature = (0.0495 - 0.05 * pi * std::sin(0.5 * pi * double(x))) / std::pow(1.0 + slope * slope, 1.5);
    return Real_t(curvature * momentum / std::abs(fieldConstants::kB2C));
  }
  template <typename Real_t>
  void Evaluate(const vecgeom::Vector3D<Real_t> &position, vecgeom::Vector3D<Real_t> &fieldValue) const
  {
    fieldValue.Set(0, 0, Bz(position[0]));
  }
  template <typename Real_t>
  vecgeom::Vector3D<Real_t> Evaluate(Real_t x, Real_t, Real_t) const
  {
    return {0, 0, Bz(x)};
  }
  template <typename Real_t>
  vecgeom::Vector3D<Real_t> Evaluate(const vecgeom::Vector3D<Real_t> &position) const
  {
    return {0, 0, Bz(position[0])};
  }
};

using BendingBackEquation = MagneticFieldEquation<BendingBackMagneticField>;
using BendingBackRkDriver =
    RkIntegrationDriver<DormandPrinceRK45<BendingBackEquation, BendingBackMagneticField, kNvar, double>, double, int,
                        BendingBackEquation, BendingBackMagneticField>;

} // namespace

// An electron of 0.1 MeV/c follows the curve of BendingBackMagneticField, whose curvature is positive at both ends of
// the 4.03 mm step and negative in between. It crosses the plane y = 0.055 mm at x = 0.755 mm, goes at most 12 um
// beyond it, comes back across it at x = 1.856 mm, and crosses it again at x = 2.633 mm. The first arc, the whole step,
// turns by at most 0.83 rad, within the turn cap, and the Hermite curve through its ends approaches the plane
// monotonically. Aimed with it, the step ended after 1.96 mm, past the first crossing. The direction of the arc turns
// by 0.19 rad, less than half the bound: the arc bends back, it is refined at the chord fraction, and the step ends at
// the first crossing.
TEST(FieldPropagatorRungeKuttaNavigation, DoesNotAimOnArcsThatBendBack)
{
  using Propagator = fieldPropagatorRungeKutta<BendingBackMagneticField, BendingBackRkDriver, double, PlaneNavigator>;
  constexpr int charge     = -1;
  const double mass        = copcore::units::kElectronMassC2;
  const double momentum    = 0.1 * copcore::units::MeV;
  const double kinE        = std::sqrt(momentum * momentum + mass * mass) - mass;
  const double momentumMag = std::sqrt(kinE * (kinE + 2.0 * mass)); // as the propagator computes it
  const BendingBackMagneticField field{momentumMag};
  constexpr double planeY = 0.055;

  // Arc length along the curve up to its first crossing of the plane, at x in (0.5, 1) mm
  double lo = 0.5, hi = 1.0;
  for (int i = 0; i < 100; ++i) {
    const double mid                                          = 0.5 * (lo + hi);
    (BendingBackMagneticField::Curve(mid) < planeY ? lo : hi) = mid;
  }
  const double crossingX = 0.5 * (lo + hi);
  double crossingArc     = 0.0;
  constexpr int kPieces  = 10000;
  for (int i = 0; i < kPieces; ++i) {
    const double slope = BendingBackMagneticField::Slope((i + 0.5) * crossingX / kPieces);
    crossingArc += std::sqrt(1.0 + slope * slope) * crossingX / kPieces;
  }

  vecgeom::Vector3D<double> position = {0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction =
      vecgeom::Vector3D<double>{1.0, BendingBackMagneticField::Slope(0.0), 0.0}.Unit();
  vecgeom::Vector3D<double> momentumVec = momentumMag * direction;
  vecgeom::Vector3D<double> fieldValue  = field.Evaluate(position);
  const double safeLength               = Propagator::ComputeSafeLength(momentumVec, fieldValue, charge);
  PlaneNavigator::Reset({0.0, 1.0, 0.0}, planeY);
  const auto currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);
  const double moved = Propagator::ComputeStepAndNextVolume(
      field, kinE, mass, charge, /*physicsStep=*/4.027464, safeLength, position, direction, currentState, nextState,
      hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_NEAR(position[1], planeY, 1.0e-12);
  EXPECT_NEAR(position[0], crossingX, 0.01);
  EXPECT_NEAR(moved, crossingArc, 0.01);
}

// Without such a face, the first chord of a step that starts on a boundary is refined as any other: the crossing of the
// plane x = 1.5 mm ends within deltaIntersection of the track.
TEST(FieldPropagatorRungeKuttaNavigation, RefinesFirstChordOfStepStartingOnBoundary)
{
  constexpr double planeX = 1.5;

  // a step that starts on a boundary takes its first arc at safeLength
  const auto result = CrossPlaneOnCircle({1.0, 0.0, 0.0}, planeX, /*safeLength=*/2.0, /*maxIterations=*/10,
                                         /*physicsStep=*/10.0, /*startOnBoundary=*/true);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  EXPECT_GT(RecordingCircularPropagatorDriver::calls, 1u);
  EXPECT_NEAR(result.position[0], planeX, 1.0e-12);
  ExpectVectorNear(result.position, CircleCrossing(planeX), fieldConstants::deltaIntersection);
}

// Later chords of a step that starts on a boundary are refined as usual: the plane normal to the track at 3.5 mm is met
// by the second chord and refined to deltaIntersection.
TEST(FieldPropagatorRungeKuttaNavigation, RefinesLaterChordsOfStepStartingOnBoundary)
{
  constexpr double s = 3.5;
  const double phi   = s / kCircleRadius;
  const vecgeom::Vector3D<double> n{std::cos(phi), std::sin(phi), 0.0};

  // a step that starts on a boundary takes its first arc at safeLength
  const auto result = CrossPlaneOnCircle(n, n.Dot(CirclePoint(phi)), /*safeLength=*/2.0, /*maxIterations=*/10,
                                         /*physicsStep=*/10.0, /*startOnBoundary=*/true);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  EXPECT_GT(RecordingCircularPropagatorDriver::calls, 2u);
  EXPECT_NEAR(n.Dot(result.position), n.Dot(CirclePoint(phi)), 1.0e-10);
  EXPECT_LE(DistanceFromCircle(result.position), fieldConstants::deltaIntersection);
}

// A step that starts on a boundary takes its first arc at safeLength, the later ones kChordArcFactor times longer. Here
// the track leaves a plane at 9.7 degrees and bends back to it, meeting it again 2.72 mm along. An arc of the target
// length (3.58 mm) would end beyond the plane, and its chord, leaving the start at 12.8 degrees to the track, would
// cut back through the plane at the start: a chord artifact, retried with a tenth of the arc. The 2 mm safeLength arc,
// whose chord leaves the start at 7.2 degrees, stays clear of the plane, and the next chord finds the crossing.
TEST(FieldPropagatorRungeKuttaNavigation, StepStartingOnBoundaryTakesItsFirstArcAtSafeLength)
{
  constexpr double phi = 0.17;
  const vecgeom::Vector3D<double> n{-std::sin(phi), std::cos(phi), 0.0};

  const auto result = CrossPlaneOnCircle(n, 0.0, CircleSafeLength(), /*maxIterations=*/10, /*physicsStep=*/10.0,
                                         /*startOnBoundary=*/true);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  ASSERT_GE(RecordingCircularPropagatorDriver::calls, 2u);
  EXPECT_DOUBLE_EQ(RecordingCircularPropagatorDriver::requestedSteps[0], CircleSafeLength());
  EXPECT_DOUBLE_EQ(RecordingCircularPropagatorDriver::requestedSteps[1], kChordArcFactor * CircleSafeLength());
  EXPECT_NEAR(n.Dot(result.position), 0.0, 1.0e-12);
  // How close the crossing is to the track is not checked: at this shallow crossing the refinement limit stops the
  // refinement above deltaIntersection.
}

namespace {

// Reports no boundary on the first chord and a boundary at zero distance on the next one, as a chord that starts on a
// surface does, for example after a refined arc that ended on it.
struct BoundaryAtZeroDistanceOnSecondChordNavigator : NoSurfaceNormal {
  static constexpr double kBoundaryPush = 1.0e-8;
  inline static int stepCalls           = 0;

  static double ComputeSafety(const vecgeom::Vector3D<double> &, const vecgeom::NavigationState &, double)
  {
    return 0.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &, const vecgeom::Vector3D<double> &,
                                         double step, const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState)
  {
    if (++stepCalls == 1) {
      currentState.CopyTo(&nextState);
      nextState.SetBoundaryState(false);
      return step + 1.0;
    }
    nextState = MakeState(kDaughterNavIndex, true);
    return 0.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState, long &hitSurfaceIndex)
  {
    hitSurfaceIndex = 0;
    return ComputeStepAndNextVolume(position, direction, step, currentState, nextState);
  }
};

} // namespace

// Once the track has moved in the call, a boundary ends the step also when the last chord reaches it after a zero
// move: the call reports the step as propagated, with the boundary state.
TEST(FieldPropagatorRungeKuttaNavigation, ReportsPropagatedForBoundaryReachedByZeroMoveAfterProgress)
{
  using Navigator      = BoundaryAtZeroDistanceOnSecondChordNavigator;
  using Propagator     = fieldPropagatorRungeKutta<DummyField, StraightLinePropagatorDriver, double, Navigator>;
  Navigator::stepCalls = 0;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  const auto currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  const double moved = Propagator::ComputeStepAndNextVolume(
      DummyField{}, 10.0, 1.0, 1, /*physicsStep=*/10.0, SafeLengthForArc(2.0), position, direction, currentState,
      nextState, hitSurfaceIndex, propagated, safetyCache, /*maxIterations=*/10, itersDone, 0, false);

  EXPECT_EQ(Navigator::stepCalls, 2);
  EXPECT_DOUBLE_EQ(moved, 2.0);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_TRUE(propagated);
}

// The first chord, 2 mm long, meets the plane at three quarters of its length, where it lies about 0.05 mm from the
// arc. The crossing is refined: the arc is integrated again up to the crossing, until the crossing found on the chord
// is within deltaIntersection of the track. The track ends on the plane at the circle's crossing point, with the
// circle's direction there.
TEST(FieldPropagatorRungeKuttaNavigation, RefinesBoundaryCrossingToDeltaIntersection)
{
  constexpr double planeX   = 1.5;
  constexpr double chordArc = 2.0;

  const auto result = CrossPlaneOnCircle(planeX, SafeLengthForArc(chordArc), /*maxIterations=*/10);

  const auto crossing     = CircleCrossing(planeX);
  const double crossAngle = std::asin(planeX / kCircleRadius);
  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  EXPECT_EQ(result.nextState.GetNavIndex(), kDaughterNavIndex);
  EXPECT_DOUBLE_EQ(RecordingCircularPropagatorDriver::requestedSteps[0], chordArc);
  EXPECT_GT(RecordingCircularPropagatorDriver::calls, 1u);
  EXPECT_LE(RecordingCircularPropagatorDriver::calls, 4u);
  EXPECT_NEAR(result.position[0], planeX, 1.0e-12);
  ExpectVectorNear(result.position, crossing, fieldConstants::deltaIntersection);
  ExpectVectorNear(result.direction, vecgeom::Vector3D<double>{std::cos(crossAngle), std::sin(crossAngle), 0.0},
                   1.0e-3);
  // The refined arcs start at the origin, and the step length is the arc of the circle up to its crossing point, not
  // the final chord, which is shorter by about arc^3 / (24 R^2), here 2.2 um.
  EXPECT_NEAR(result.moved, kCircleRadius * crossAngle, fieldConstants::deltaIntersection);
}

// Near the start of a chord, the chord stays within deltaIntersection of the arc: the crossing is accepted as found,
// with one integration and one navigation.
TEST(FieldPropagatorRungeKuttaNavigation, AcceptsCrossingWithinDeltaIntersectionWithoutRefinement)
{
  constexpr double planeX = 1.0e-3;

  const auto result = CrossPlaneOnCircle(planeX, /*safeLength=*/2.0, /*maxIterations=*/10);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  EXPECT_EQ(RecordingCircularPropagatorDriver::calls, 1u);
  EXPECT_EQ(PlaneNavigator::stepCalls, 1);
  ExpectVectorNear(result.position, CircleCrossing(planeX), fieldConstants::deltaIntersection);
}

// A refinement needs two more passes: the refined arc, and the chord after it in case the refined arc ends short of
// the surface. With a limit of two passes, the crossing found on the first chord is accepted as before: on the plane,
// but about 0.05 mm from the track.
TEST(FieldPropagatorRungeKuttaNavigation, AcceptsUnrefinedCrossingAtIterationLimit)
{
  constexpr double planeX = 1.5;

  const auto result = CrossPlaneOnCircle(planeX, SafeLengthForArc(2.0), /*maxIterations=*/2);

  EXPECT_TRUE(result.propagated);
  EXPECT_TRUE(result.nextState.IsOnBoundary());
  EXPECT_EQ(RecordingCircularPropagatorDriver::calls, 1u);
  EXPECT_NEAR(result.position[0], planeX, 1.0e-12);
  const double offTrack = (result.position - CircleCrossing(planeX)).Length();
  EXPECT_GT(offTrack, 0.02);
  EXPECT_LT(offTrack, fieldConstants::deltaChord);
}

namespace {

// Crosses planes along the first two chords (chordArc each), whose normals make the angle (radians) with the start
// direction, and returns the largest distance of a crossing from the track. Planes whose normal makes a cosine below
// minCosIncidence with the track at the crossing are skipped. Every crossing ends on its plane in the same call, also
// where a refined arc ends short of the plane and the step continues with a new chord.
double CrossPlanesAlongFirstChords(double angle, double chordArc, int &crossings, double minCosIncidence = 0.25)
{
  double worst = 0.0;
  const vecgeom::Vector3D<double> n{std::cos(angle), std::sin(angle), 0.0};
  const vecgeom::Vector3D<double> center{0.0, kCircleRadius, 0.0};
  for (double along = 0.05; along < 2.0 * chordArc - 0.1; along += 0.05) {
    // the plane through the point of the track at the arc length 'along' from the start
    const double phi = along / kCircleRadius;
    const double d   = n.Dot(CirclePoint(phi));
    // A plane that the track meets nearly tangentially can be crossed and recrossed between the ends of one chord,
    // which then misses it, as in Geant4: deltaChord bounds that, not the refinement.
    if (n.Dot(vecgeom::Vector3D<double>{std::cos(phi), std::sin(phi), 0.0}) < minCosIncidence) continue;
    SCOPED_TRACE(::testing::Message() << "angle " << angle << " along " << along);
    const auto result = CrossPlaneOnCircle(n, d, SafeLengthForArc(chordArc), /*maxIterations=*/10);
    ++crossings;
    EXPECT_TRUE(result.propagated);
    EXPECT_TRUE(result.nextState.IsOnBoundary());
    EXPECT_NEAR(n.Dot(result.position), d, 1.0e-12);
    worst = std::max(worst, std::abs((result.position - center).Length() - kCircleRadius));
  }
  return worst;
}

} // namespace

// Planes whose normal is at up to 34 degrees to the start direction: every crossing ends on the plane, within
// deltaIntersection of the track, in one call.
TEST(FieldPropagatorRungeKuttaNavigation, RefinedCrossingsAreWithinDeltaIntersectionAlongTheChord)
{
  int crossings = 0;
  for (double angle : {-0.6, -0.3, 0.0, 0.3, 0.6}) {
    SCOPED_TRACE(angle);
    EXPECT_LE(CrossPlanesAlongFirstChords(angle, /*chordArc=*/2.0, crossings), fieldConstants::deltaIntersection);
  }
  EXPECT_GT(crossings, 300);
}

// Planes whose normal is at 52 or 69 degrees to the start direction, met at down to 15 degrees by the track: each
// refinement gains less there, but within the limits every crossing still ends within deltaIntersection of the track.
// Without refinement the worst crossing is 62 um away.
TEST(FieldPropagatorRungeKuttaNavigation, GrazingCrossingsStayOnThePlaneNearTheTrack)
{
  int crossings = 0;
  for (double angle : {-1.2, -0.9, 0.9, 1.2}) {
    SCOPED_TRACE(angle);
    EXPECT_LE(CrossPlanesAlongFirstChords(angle, /*chordArc=*/2.0, crossings), fieldConstants::deltaIntersection);
  }
  EXPECT_GT(crossings, 100);
}

// Reports a boundary at the middle of every chord.
struct MidChordNavigator : NoSurfaceNormal {
  static constexpr double kBoundaryPush = 0.0;
  inline static int stepCalls           = 0;

  static double ComputeSafety(const vecgeom::Vector3D<double> &, const vecgeom::NavigationState &, double)
  {
    return 0.0;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &, const vecgeom::Vector3D<double> &,
                                         double step, const vecgeom::NavigationState &,
                                         vecgeom::NavigationState &nextState)
  {
    ++stepCalls;
    nextState = MakeState(kDaughterNavIndex, true);
    return 0.5 * step;
  }

  static double ComputeStepAndNextVolume(const vecgeom::Vector3D<double> &position,
                                         const vecgeom::Vector3D<double> &direction, double step,
                                         const vecgeom::NavigationState &currentState,
                                         vecgeom::NavigationState &nextState, long &hitSurfaceIndex)
  {
    hitSurfaceIndex = 0;
    return ComputeStepAndNextVolume(position, direction, step, currentState, nextState);
  }
};

// A boundary reported at the middle of every chord, whatever its length, stays far from the arc: halving the arc
// only quarters the distance. The propagator refines at most kMaxCrossingRefinements times and then accepts the
// crossing on the chord.
TEST(FieldPropagatorRungeKuttaNavigation, LimitsCrossingRefinementsPerCall)
{
  using Driver     = RecordingCircularPropagatorDriver;
  using Propagator = fieldPropagatorRungeKutta<DummyField, Driver, double, MidChordNavigator>;
  Driver::Reset();
  MidChordNavigator::stepCalls = 0;

  vecgeom::Vector3D<double> position{0.0, 0.0, 0.0};
  vecgeom::Vector3D<double> direction{1.0, 0.0, 0.0};
  const auto currentState = MakeState(kParentNavIndex, false);
  vecgeom::NavigationState nextState;
  long hitSurfaceIndex = -1;
  bool propagated      = false;
  int itersDone        = 0;
  SafetyCache safetyCache;
  safetyCache.Refresh(position, 0.0);

  Propagator::ComputeStepAndNextVolume(DummyField{}, 10.0, 1.0, 1, /*physicsStep=*/10.0, /*safeLength=*/2.0, position,
                                       direction, currentState, nextState, hitSurfaceIndex, propagated, safetyCache, 10,
                                       itersDone, 0, false);

  EXPECT_TRUE(propagated);
  EXPECT_TRUE(nextState.IsOnBoundary());
  EXPECT_EQ(Driver::calls, 1u + Propagator::kMaxCrossingRefinements);
  EXPECT_EQ(MidChordNavigator::stepCalls, 1 + Propagator::kMaxCrossingRefinements);
  // Each refinement integrates up to the crossing: half of the previous arc.
  for (int i = 1; i <= Propagator::kMaxCrossingRefinements; ++i) {
    EXPECT_NEAR(Driver::requestedSteps[i], 0.5 * Driver::requestedSteps[i - 1], 1.0e-12);
  }
}

// Chord target. Outside the geometry safety, the propagator integrates arcs kChordArcFactor times the safe length, so
// that on a circle their chords lie 0.8 deltaChord from them.

// On the circle of the recording driver, ComputeSafeLength gives 2 mm, whose chord lies deltaChord / 4 from its arc.
// The propagator integrates arcs kChordArcFactor times longer, whose chords lie 0.8 deltaChord from them, and navigates
// them without a retry: a 20 mm step takes six chords instead of ten.
TEST(FieldPropagatorRungeKuttaNavigation, ArcsOutsideSafetyAimAtEightTenthsOfDeltaChord)
{
  using Driver     = RecordingCircularPropagatorDriver;
  using Propagator = fieldPropagatorRungeKutta<DummyField, Driver, double, FiniteSafetyNavigator>;

  // Momentum and field for which a positive track bends on the driver's circle
  constexpr int charge               = 1;
  const double momentumMag           = 10.0 * copcore::units::MeV;
  vecgeom::Vector3D<double> momentum = {momentumMag, 0.0, 0.0};
  vecgeom::Vector3D<double> field    = {0.0, 0.0, momentumMag / (std::abs(fieldConstants::kB2C) * kCircleRadius)};
  const double safeLength            = Propagator::ComputeSafeLength(momentum, field, charge);
  ASSERT_NEAR(safeLength, CircleSafeLength(), 1.0e-12);
  EXPECT_NEAR(CircleChordDistanceForArc(safeLength), 0.25 * fieldConstants::deltaChord,
              0.01 * fieldConstants::deltaChord);

  const auto result = PropagateOnCircle(/*physicsStep=*/20.0, safeLength, /*cachedSafety=*/0.0,
                                        /*refreshedSafety=*/0.0);

  EXPECT_TRUE(result.propagated);
  EXPECT_NEAR(result.moved, 20.0, 1.0e-12);
  ASSERT_EQ(Driver::calls, 6u);
  ASSERT_EQ(FiniteSafetyNavigator::stepCalls, 6);
  // Five full arcs and the rest of the step
  for (int i = 0; i < 5; ++i) {
    SCOPED_TRACE(i);
    EXPECT_DOUBLE_EQ(Driver::requestedSteps[i], Propagator::kChordArcFactor * safeLength);
    EXPECT_NEAR(CircleChordDistanceForChord(FiniteSafetyNavigator::chordLengths[i]), 0.8 * fieldConstants::deltaChord,
                0.01 * fieldConstants::deltaChord);
  }
}

// A chord at the target meets a surface up to 0.8 deltaChord from the track, 3.2 times farther than a chord of the safe
// length. Refined with the same kMaxCrossingRefinements, its crossings are within deltaIntersection of the track where
// the track meets the surface within 45 degrees of its normal.
TEST(FieldPropagatorRungeKuttaNavigation, RefinedCrossingsOfChordsAtTheTargetAreWithinDeltaIntersection)
{
  const double chordArc = kChordArcFactor * CircleSafeLength();
  int crossings         = 0;
  for (double angle : {-1.2, -0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2}) {
    SCOPED_TRACE(angle);
    EXPECT_LE(CrossPlanesAlongFirstChords(angle, chordArc, crossings, /*minCosIncidence=*/std::sqrt(0.5)),
              fieldConstants::deltaIntersection);
  }
  EXPECT_GT(crossings, 600);
}

// At more oblique crossings, kMaxCrossingRefinements can stop the refinement of such a chord's crossing first, also
// where it does not stop it for a chord of the safe length: with 2 mm chords, every crossing of this sweep ends within
// deltaIntersection. The crossing is then accepted on the plane, a few deltaIntersection from the track instead of up
// to 0.8 deltaChord without refinement.
TEST(FieldPropagatorRungeKuttaNavigation, ObliqueCrossingsOfChordsAtTheTargetStayOnThePlaneNearTheTrack)
{
  const double chordArc = kChordArcFactor * CircleSafeLength();
  int crossings         = 0;
  for (double angle : {-1.2, -0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9, 1.2}) {
    SCOPED_TRACE(angle);
    EXPECT_LE(CrossPlanesAlongFirstChords(angle, chordArc, crossings), 10.0 * fieldConstants::deltaIntersection);
  }
  EXPECT_GT(crossings, 1000);
}
