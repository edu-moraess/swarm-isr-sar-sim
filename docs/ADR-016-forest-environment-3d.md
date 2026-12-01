# ADR-016: Deterministic 3D forest environment

- Status: Proposed implementation slice
- Date: 2026-12-01

## Context

The current World grid is two-dimensional and the point-mass flight model does
not query tree geometry, terrain clearance, or inter-agent separation. A
cinematic renderer alone would create a misleading impression of obstacle-aware
flight.

## Decision

Introduce an isolated 3D environment geometry layer before connecting it to
flight dynamics. The first implementation provides:
- a deterministic smooth terrain heightfield;
- deterministic tree obstacles represented by trunk and canopy geometry;
- point collision queries with vehicle and terrain clearance;
- sampled segment-clearance queries for route validation;
- seeded generation independent of the existing MissionLoop RNG streams.

The geometry is synthetic and intended for simulation. It is not a geospatial
reconstruction of a real forest.

## Safety and correctness boundaries

This ADR does not claim that MissionLoop avoids obstacles. Integration into
motion control and route planning is a separate implementation slice. The
visualizer must consume the same terrain and tree geometry rather than create
an unrelated decorative forest.

## Validation

The geometry layer must pass deterministic generation, boundary, terrain,
tree, segment-collision, and invalid-input tests before motion integration.
