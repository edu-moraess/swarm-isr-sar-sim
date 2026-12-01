# ADR-018 — Passive forest-flight safety monitoring

- Status: Implemented in Lot 0.2; validation pending
- Date: 2026-12-01

## Context

The forest A* planner checks sampled geometric segments before producing search
waypoints. The point-mass vehicle dynamics can still deviate from those planned
segments. A planned path therefore does not establish that the executed
trajectory clears modeled terrain and tree volumes.

## Decision

Add an independent, passive ForestSafetyMonitor for the optional forest
simulation path. During SEARCH, MissionLoop supplies each drone's previous and
current physical positions after the point-mass integration. The monitor checks
the segment between those positions against the same forest geometry and emits
a hash-chained forest_safety_violation event when a sampled intersection is
detected.

The execution follower uses the existing acceleration-limited braking controller
for forest-enabled SEARCH waypoints, with a 0.25 m waypoint tolerance. This is
intended to reduce corner-cutting and waypoint overshoot; it is not a full
trajectory-tracking controller.

The monitor remains independent of that follower. If a sampled SEARCH segment
violates modeled terrain or tree clearance, MissionLoop records the event and
fails closed: the mission stops in its current phase with completion reason
`forest_safety_violation`. Such a run is not reported as completed.

The monitor:
- does not modify velocity, position, waypoints, or mission phase;
- does not perform automatic braking, redirection, or replanning after a
  violation is detected;
- checks only the optional forest-enabled SEARCH phase in this slice;
- records the sampled segment, drone identifier, sample spacing, and reason;
- exposes a per-run count of detected violating step-segments.

## Geometry and planner corrections

- Generated tree trunks now use the interpolated local terrain elevation as
  their base, preserving compatibility for manually constructed
  TreeObstacle values through a default base elevation of zero.
- A* validates the rounded start and goal grid nodes and the connectors from
  exact endpoints to those nodes.
- The reconstructed path retains and revalidates both endpoint connectors.
- Planner and runtime monitor segment sampling use a maximum spacing of 0.25 m
  in this implementation slice.

## Safety boundary

All segment checks remain sampled approximations. A 0.25 m sample interval
reduces the chance of missing narrow intersections but is not continuous
collision detection, a formal safety proof, or a guarantee for arbitrary
vehicle geometry or time steps.

A detected violation terminates the simulated mission, but does not undo the
intersecting movement or provide automatic recovery. The braking waypoint
follower is a bounded point-mass control behavior, not a certified safety
controller. Dynamic collision avoidance and validated recovery remain future
work; collision avoidance during execution must not be claimed from this lot.

Takeoff, RETURN, LAND, inter-drone separation, and dynamic obstacle motion
remain outside this ADR's scope.

## Validation gates

1. Unit tests for terrain-anchored trunks and local trunk vertical bounds.
2. A* tests for exact start/goal connector clearance.
3. Monitor tests where clear endpoints are connected by an obstructed segment.
4. MissionLoop integration test proving a SEARCH segment violation is logged.
5. Focused tests for braking-mode selection and fail-closed violation handling.
6. Full suite, baseline replay with forest disabled, and deterministic forest
   replay with zero sampled violations in the authorized Colab environment.

No merge is authorized by this ADR.
