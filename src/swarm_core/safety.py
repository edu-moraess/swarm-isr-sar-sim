"""Passive runtime monitoring for simulated forest-flight segments."""

from __future__ import annotations

import numpy as np

from swarm_core.environment3d import ForestEnvironment3D


class ForestSafetyMonitor:
    """Detect sampled terrain/tree intersections without changing vehicle control.

    The monitor is deliberately passive: it reports a segment as unsafe but
    never brakes, redirects, or replans a vehicle. Its checks are sampled and
    are not a certified continuous-collision guarantee.
    """

    def __init__(
        self,
        environment: ForestEnvironment3D,
        *,
        vehicle_radius_m: float = 0.6,
        terrain_clearance_m: float = 1.5,
        sample_spacing_m: float = 0.25,
    ) -> None:
        if vehicle_radius_m < 0 or terrain_clearance_m < 0:
            raise ValueError("vehicle radius and terrain clearance must be non-negative")
        if sample_spacing_m <= 0:
            raise ValueError("sample_spacing_m must be positive")
        self.environment = environment
        self.vehicle_radius_m = float(vehicle_radius_m)
        self.terrain_clearance_m = float(terrain_clearance_m)
        self.sample_spacing_m = float(sample_spacing_m)

    def segment_is_safe(
        self,
        start_xyz_m: np.ndarray,
        end_xyz_m: np.ndarray,
    ) -> bool:
        """Return whether the sampled segment clears modeled terrain and trees."""
        return self.environment.segment_is_clear(
            start_xyz_m,
            end_xyz_m,
            vehicle_radius_m=self.vehicle_radius_m,
            terrain_clearance_m=self.terrain_clearance_m,
            sample_spacing_m=self.sample_spacing_m,
        )
