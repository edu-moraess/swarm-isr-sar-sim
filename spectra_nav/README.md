# SPECTRA-NAV

Defensive, offline-only simulation and signal-analysis subsystem.

## L1 scope

L1 provides:
- isolated, versioned immutable data contracts;
- a feature configuration disabled by default;
- deterministic synthetic real-valued baseband waveform generation;
- source/frame-keyed random streams that do not depend on call order;
- package discovery for both `src/swarm_core` and the root-level `spectra_nav` package.

The generator creates software test data only. It does not access RF hardware,
transmit signals, model real emitters, or implement active interference.
Generated samples are real-valued baseband waveforms, not captured RF/IQ data.

## Synthetic generator

```python
from spectra_nav import SyntheticSignalConfig, SyntheticSignalGenerator

generator = SyntheticSignalGenerator(seed=42)
frame = generator.generate(
    SyntheticSignalConfig(
        source_id=1,
        frame_index=0,
        timestamp_s=0.0,
        sample_rate_hz=48_000.0,
        sample_count=256,
        signal_frequency_hz=1_000.0,
        amplitude=1.0,
        noise_std=0.02,
    )
)
```

For a fixed seed, source ID, frame index, and configuration, generation is
repeatable in the same NumPy runtime. A frame's random stream is independent
of generation order and of other source/frame keys.

## D0 contract and fault scope

All D0 signal frames and fault scenarios must declare synthetic origin.
Supported synthetic perturbation descriptors are limited to additive noise,
measurement dropout, position bias, C/N0 degradation, and packet loss.
L1 does not implement a fault injection engine; that remains outside this lot.

## Integration boundary

SPECTRA-NAV does not import `swarm_core`. Existing SAR observations, Gossip
payloads, physical dynamics, mission orchestration, YOLO baselines, and
REAL-03/REAL-04 assets remain untouched.

The feature switch is `SpectraNavConfig(enabled=False)`. It is not connected
to MissionLoop.

## Validation

Run from the repository root:

```bash
python -m pytest -q tests/test_spectra_nav_contracts.py tests/test_spectra_nav_synthetic.py
python -m compileall -q spectra_nav
```

These tests validate contracts, synthetic data generation, and deterministic
replay only. They do not validate signal-classification accuracy, GNSS
detection performance, EKF consistency, or navigation resilience.
