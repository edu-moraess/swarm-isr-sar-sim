# ADR-017 — Forest-aware 3D route planning

## Status
Proposed implementation on `feat/forest-3d-obstacle-aware-flight`; runtime validation pending.

## Context
The existing mission planner assigns 2D boustrophedon waypoints at a fixed altitude. The point-mass dynamics do not inspect 3D terrain or tree volumes. A visual forest alone would therefore be misleading.

## Decision
- Keep `ForestEnvironment3D` as an optional, deterministic environment model.
- Represent trunks and canopies as collision volumes and expose the same geometry to planning and rendering.
- Add a bounded, deterministic 26-neighbor 3D A* planner with line-of-sight smoothing.
- Integrate the planner only when `MissionLoop(forest_environment=...)` is explicitly supplied. The default mission path remains unchanged.
- Include a small configurable fraction of emergent trees so the nominal 30 m search altitude encounters genuine modeled obstacles and requires detours in selected regions.
- Treat route generation failure as an explicit error; never silently fall back to an unsafe straight line.

## Safety and limitations
- This lot addresses static obstacle-aware search-route generation only.
- It does not yet provide dynamic collision avoidance between drones, verified obstacle-aware takeoff/return/landing, aerodynamic flight, or real-world terrain data.
- Segment clearance is sampled; it is a simulation approximation, not a certified continuous collision proof.
- The forest is procedural synthetic geometry, not a surveyed Atlantic Forest dataset.
- The optional path is not considered validated until Colab tests and a deterministic forest-mission replay pass.

## Validation gates
1. Unit tests for deterministic geometry, blocked endpoints, direct paths, obstacle detours, and segment clearance.
2. Full existing test suite with the forest option omitted; preserve the P2.1.5 baseline event hash.
3. Forest scenario replay: deterministic event hash, no sampled path collision, route completion, and explicit counts for detours and minimum obstacle clearance.
4. Separate follow-up lot for inter-drone separation and takeoff/return/landing safety.
