# SPECTRA-NAV

Defensive, offline-only simulation and signal-analysis subsystem.

## D0 scope

D0 introduces only:
- the isolated `spectra_nav/` Python package;
- immutable, versioned data contracts;
- a feature configuration disabled by default;
- contract-focused tests.

No RF transmission, jammer, spoofer, active interference generation, mission
control, real-world emitter localization, model training, dataset download, or
external dependency is included.

All D0 signal frames and fault scenarios must declare synthetic origin.
Supported synthetic perturbations are limited to additive noise, measurement
dropout, position bias, C/N0 degradation, and packet loss.

## Integration boundary

SPECTRA-NAV does not import `swarm_core`. Existing SAR observations, Gossip
payloads, physical dynamics, mission orchestration, YOLO baselines, and
REAL-03/REAL-04 assets are outside this package and remain untouched.

The feature switch is `SpectraNavConfig(enabled=False)`. D0 does not connect
this switch to MissionLoop.

## Schema policy

All contracts use `schema_version="1.0"`. Contract changes that break
compatibility require a new schema version. Tuples are required for nested
collections so frozen dataclasses cannot retain mutable list payloads.

## Validation

Run from the repository root:

```bash
python -m pytest -q tests/test_spectra_nav_contracts.py
python -m compileall -q spectra_nav
```

D0 tests validate contract shape and isolation only. They do not validate
signal-classification accuracy, GNSS detection performance, EKF consistency,
or navigation resilience.
