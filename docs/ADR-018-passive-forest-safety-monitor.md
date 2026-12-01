# ADR-018 — Passive forest-flight safety monitoring

- Status: Proposed implementation slice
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

The monitor:
- does not modify velocity, position, waypoints, or mission phase;
- does not brake, stop, redirect, or replan a drone;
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

A detected violation is logged but does not trigger automatic containment.
A separate safety-controller design and validated recovery behavior are
required before claiming collision avoidance during execution.

Takeoff, RETURN, LAND, inter-drone separation, and dynamic obstacle motion
remain outside this ADR's scope.

## Validation gates

1. Unit tests for terrain-anchored trunks and local trunk vertical bounds.
2. A* tests for exact start/goal connector clearance.
3. Monitor tests where clear endpoints are connected by an obstructed segment.
4. MissionLoop integration test proving a SEARCH segment violation is logged.
5. Focused tests, full suite, baseline replay with forest disabled, and
   deterministic forest replay in the authorized Colab environment.

No merge is authorized by this ADR.
