"""Deterministic 3D forest geometry for simulated flight safety.

This module is a geometry layer only: it does not move drones or claim that
the current MissionLoop already performs obstacle avoidance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import default_rng


@dataclass(frozen=True, slots=True)
class TreeObstacle:
    """Vertical cylindrical trunk plus spherical canopy approximation."""

    x_m: float
    y_m: float
    trunk_radius_m: float
    trunk_height_m: float
    canopy_radius_m: float
    canopy_center_z_m: float
    trunk_base_z_m: float = 0.0

    def contains(self, point_xyz_m: np.ndarray, clearance_m: float = 0.0) -> bool:
        x, y, z = (float(v) for v in point_xyz_m)
        radial_xy = float(np.hypot(x - self.x_m, y - self.y_m))
        trunk_hit = (
            radial_xy <= self.trunk_radius_m + clearance_m
            and self.trunk_base_z_m - clearance_m
            <= z
            <= self.trunk_base_z_m + self.trunk_height_m + clearance_m
        )
        canopy_distance = float(
            np.linalg.norm(
                np.array([x - self.x_m, y - self.y_m, z - self.canopy_center_z_m])
            )
        )
        canopy_hit = canopy_distance <= self.canopy_radius_m + clearance_m
        return trunk_hit or canopy_hit


@dataclass(frozen=True, slots=True)
class ForestEnvironment3D:
    """Bounded terrain heightfield and deterministic tree obstacle set."""

    origin_xy_m: tuple[float, float]
    size_xy_m: tuple[float, float]
    resolution_m: float
    terrain_z_m: np.ndarray
    trees: tuple[TreeObstacle, ...]

    @classmethod
    def generate(
        cls,
        *,
        origin_xy_m: tuple[float, float] = (0.0, 0.0),
        size_xy_m: tuple[float, float] = (200.0, 200.0),
        resolution_m: float = 2.0,
        seed: int = 42,
        tree_count: int = 240,
        emergent_fraction: float = 0.08,
    ) -> ForestEnvironment3D:
        if resolution_m <= 0 or min(size_xy_m) <= 0 or tree_count < 0:
            raise ValueError("resolution, area dimensions and tree count must be valid")
        if not 0.0 <= emergent_fraction <= 1.0:
            raise ValueError("emergent_fraction must be in [0, 1]")
        nx = int(np.floor(size_xy_m[0] / resolution_m)) + 1
        ny = int(np.floor(size_xy_m[1] / resolution_m)) + 1
        xs = np.linspace(0.0, size_xy_m[0], nx)
        ys = np.linspace(0.0, size_xy_m[1], ny)
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        # Smooth, deterministic terrain; the visualizer can render this exact mesh.
        terrain = (
            2.8 * np.sin(xx / 31.0) * np.cos(yy / 27.0)
            + 1.2 * np.sin((xx + yy) / 48.0)
        )

        def local_ground_height(x_m: float, y_m: float) -> float:
            gx = x_m / size_xy_m[0] * (nx - 1)
            gy = y_m / size_xy_m[1] * (ny - 1)
            x0, y0 = int(np.floor(gx)), int(np.floor(gy))
            x1, y1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1)
            tx, ty = gx - x0, gy - y0
            return float(
                (1 - ty) * ((1 - tx) * terrain[y0, x0] + tx * terrain[y0, x1])
                + ty * ((1 - tx) * terrain[y1, x0] + tx * terrain[y1, x1])
            )

        rng = default_rng(seed)
        trees: list[TreeObstacle] = []
        margin = 5.0
        for _ in range(tree_count):
            x = float(rng.uniform(margin, max(margin, size_xy_m[0] - margin)))
            y = float(rng.uniform(margin, max(margin, size_xy_m[1] - margin)))
            ox, oy = origin_xy_m
            x_world, y_world = ox + x, oy + y
            local_ground = local_ground_height(x, y)
            is_emergent = bool(rng.random() < emergent_fraction)
            trunk_h = float(rng.uniform(22.0, 32.0) if is_emergent else rng.uniform(5.0, 16.0))
            canopy_r = float(rng.uniform(2.0, 4.5))
            trees.append(
                TreeObstacle(
                    x_m=x_world,
                    y_m=y_world,
                    trunk_radius_m=float(rng.uniform(0.18, 0.42)),
                    trunk_height_m=trunk_h,
                    canopy_radius_m=canopy_r,
                    canopy_center_z_m=local_ground + trunk_h + canopy_r * 0.45,
                    trunk_base_z_m=local_ground,
                )
            )
        terrain = np.asarray(terrain, dtype=np.float64)
        terrain.setflags(write=False)
        return cls(origin_xy_m, size_xy_m, resolution_m, terrain, tuple(trees))

    def terrain_height(self, x_m: float, y_m: float) -> float:
        ox, oy = self.origin_xy_m
        sx, sy = self.size_xy_m
        if not (ox <= x_m <= ox + sx and oy <= y_m <= oy + sy):
            raise ValueError("position is outside the forest environment")
        nx, ny = self.terrain_z_m.shape[1], self.terrain_z_m.shape[0]
        gx = (x_m - ox) / sx * (nx - 1)
        gy = (y_m - oy) / sy * (ny - 1)
        x0, y0 = int(np.floor(gx)), int(np.floor(gy))
        x1, y1 = min(x0 + 1, nx - 1), min(y0 + 1, ny - 1)
        tx, ty = gx - x0, gy - y0
        z00 = self.terrain_z_m[y0, x0]
        z10 = self.terrain_z_m[y0, x1]
        z01 = self.terrain_z_m[y1, x0]
        z11 = self.terrain_z_m[y1, x1]
        return float(
            (1 - ty) * ((1 - tx) * z00 + tx * z10)
            + ty * ((1 - tx) * z01 + tx * z11)
        )

    def collides(
        self,
        point_xyz_m: np.ndarray,
        *,
        vehicle_radius_m: float = 0.6,
        terrain_clearance_m: float = 1.0,
    ) -> bool:
        point = np.asarray(point_xyz_m, dtype=np.float64)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("point_xyz_m must be a finite XYZ vector")
        x, y, z = (float(v) for v in point)
        ox, oy = self.origin_xy_m
        sx, sy = self.size_xy_m
        if not (ox <= x <= ox + sx and oy <= y <= oy + sy):
            return True
        if z <= self.terrain_height(x, y) + terrain_clearance_m:
            return True
        return any(tree.contains(point, vehicle_radius_m) for tree in self.trees)

    def segment_is_clear(
        self,
        start_xyz_m: np.ndarray,
        end_xyz_m: np.ndarray,
        *,
        vehicle_radius_m: float = 0.6,
        terrain_clearance_m: float = 1.0,
        sample_spacing_m: float = 1.0,
    ) -> bool:
        start = np.asarray(start_xyz_m, dtype=np.float64)
        end = np.asarray(end_xyz_m, dtype=np.float64)
        if start.shape != (3,) or end.shape != (3,):
            raise ValueError("segment endpoints must be XYZ vectors")
        if sample_spacing_m <= 0:
            raise ValueError("sample_spacing_m must be positive")
        distance = float(np.linalg.norm(end - start))
        count = max(1, int(np.ceil(distance / sample_spacing_m)))
        for alpha in np.linspace(0.0, 1.0, count + 1):
            point = start + alpha * (end - start)
            if self.collides(
                point,
                vehicle_radius_m=vehicle_radius_m,
                terrain_clearance_m=terrain_clearance_m,
            ):
                return False
        return True
