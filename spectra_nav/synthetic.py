"""Deterministic, offline-only synthetic waveform generation.

This module creates real-valued baseband samples for software experiments.
It does not access RF hardware, transmit signals, model real emitters, or
perform active interference.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, pi
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.random import Generator

from spectra_nav.contracts import SignalFrame


def _finite(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _non_negative_int(name: str, value: object) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SyntheticSignalConfig:
    """Immutable parameters for one synthetic baseband waveform frame."""

    source_id: int
    timestamp_s: float
    sample_rate_hz: float
    sample_count: int
    signal_frequency_hz: float
    amplitude: float = 1.0
    noise_std: float = 0.0
    center_frequency_hz: float = 0.0
    frame_index: int = 0

    def __post_init__(self) -> None:
        _non_negative_int("source_id", self.source_id)
        _non_negative_int("frame_index", self.frame_index)
        _finite("timestamp_s", self.timestamp_s)
        _finite("sample_rate_hz", self.sample_rate_hz)
        _finite("signal_frequency_hz", self.signal_frequency_hz)
        _finite("amplitude", self.amplitude)
        _finite("noise_std", self.noise_std)
        _finite("center_frequency_hz", self.center_frequency_hz)

        if self.timestamp_s < 0.0:
            raise ValueError("timestamp_s must be non-negative")
        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be positive")
        if type(self.sample_count) is not int or self.sample_count < 1:
            raise ValueError("sample_count must be a positive integer")
        if not 0.0 <= self.signal_frequency_hz <= self.sample_rate_hz / 2.0:
            raise ValueError("signal_frequency_hz must be within the baseband Nyquist interval")
        if self.amplitude < 0.0 or self.noise_std < 0.0 or self.center_frequency_hz < 0.0:
            raise ValueError("amplitude, noise_std and center_frequency_hz must be non-negative")


class SyntheticSignalGenerator:
    """Stateless-by-key generator with isolated deterministic streams.

    A frame's random stream is derived from (root seed, source_id, frame_index),
    so generating another source or frame first cannot perturb its samples.
    """

    def __init__(self, seed: int) -> None:
        _non_negative_int("seed", seed)
        self._seed = seed

    def _rng_for(self, source_id: int, frame_index: int) -> Generator:
        key = f"spectra-nav-synthetic-v1:{self._seed}:{source_id}:{frame_index}".encode("utf-8")
        derived_seed = int.from_bytes(sha256(key).digest()[:16], byteorder="big", signed=False)
        return np.random.default_rng(derived_seed)

    def generate(self, config: SyntheticSignalConfig) -> SignalFrame:
        """Generate one deterministic synthetic sinusoid with optional Gaussian noise."""
        if not isinstance(config, SyntheticSignalConfig):
            raise TypeError("config must be SyntheticSignalConfig")

        rng = self._rng_for(config.source_id, config.frame_index)
        phase_rad = float(rng.uniform(0.0, 2.0 * pi))
        time_s = np.arange(config.sample_count, dtype=np.float64) / config.sample_rate_hz
        waveform = config.amplitude * np.sin(
            2.0 * pi * config.signal_frequency_hz * time_s + phase_rad
        )
        if config.noise_std > 0.0:
            waveform = waveform + rng.normal(0.0, config.noise_std, size=config.sample_count)

        return SignalFrame(
            source_id=config.source_id,
            timestamp_s=config.timestamp_s,
            sample_rate_hz=config.sample_rate_hz,
            center_frequency_hz=config.center_frequency_hz,
            samples=tuple(float(sample) for sample in waveform),
            data_origin="synthetic",
        )
