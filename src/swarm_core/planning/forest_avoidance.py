"""Deterministic 3D A* path planning around synthetic forest obstacles."""

from __future__ import annotations

import heapq
from itertools import count
from typing import TypeAlias

import numpy as np

from swarm_core.environment3d import ForestEnvironment3D

Node: TypeAlias = tuple[int, int, int]


def plan_forest_path(
    environment: ForestEnvironment3D,
    start_xyz_m: np.ndarray,
    goal_xyz_m: np.ndarray,
    *,
    grid_resolution_m: float = 2.0,
    vehicle_radius_m: float = 0.6,
    terrain_clearance_m: float = 1.5,
    max_expansions: int = 250_000,
) -> list[np.ndarray]:
    """Return sampled-clear XYZ waypoints using deterministic 26-neighbor A*.

    The path is represented in world coordinates. A final line-of-sight pass
    removes redundant intermediate nodes while retaining obstacle clearance.
    Raises ValueError for invalid/blocked endpoints and RuntimeError if no path
    is found within the bounded search.
    """
    start = np.asarray(start_xyz_m, dtype=np.float64)
    goal = np.asarray(goal_xyz_m, dtype=np.float64)
    if start.shape != (3,) or goal.shape != (3,):
        raise ValueError("start and goal must be XYZ vectors")
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(goal)):
        raise ValueError("start and goal must contain finite values")
    if grid_resolution_m <= 0 or max_expansions < 1:
        raise ValueError("grid_resolution_m and max_expansions must be positive")
    if environment.collides(
        start,
        vehicle_radius_m=vehicle_radius_m,
        terrain_clearance_m=terrain_clearance_m,
    ):
        raise ValueError("start position is obstructed")
    if environment.collides(
        goal,
        vehicle_radius_m=vehicle_radius_m,
        terrain_clearance_m=terrain_clearance_m,
    ):
        raise ValueError("goal position is obstructed")

    sample_spacing_m = min(0.25, grid_resolution_m / 2.0)
    if environment.segment_is_clear(
        start,
        goal,
        vehicle_radius_m=vehicle_radius_m,
        terrain_clearance_m=terrain_clearance_m,
        sample_spacing_m=sample_spacing_m,
    ):
        return [goal.copy()]

    ox, oy = environment.origin_xy_m
    sx, sy = environment.size_xy_m
    z_min = max(float(np.min(environment.terrain_z_m)) + terrain_clearance_m, 0.0)
    z_max = max(
        float(np.max(environment.terrain_z_m)) + 48.0,
        float(start[2]),
        float(goal[2]),
    )
    origin = np.array([ox, oy, z_min], dtype=np.float64)

    def to_node(point: np.ndarray) -> Node:
        coordinates = np.rint((point - origin) / grid_resolution_m).astype(int)
        return (int(coordinates[0]), int(coordinates[1]), int(coordinates[2]))

    def to_world(node: Node) -> np.ndarray:
        return origin + np.asarray(node, dtype=np.float64) * grid_resolution_m

    def within_search_bounds(point: np.ndarray) -> bool:
        return bool(
            ox <= point[0] <= ox + sx
            and oy <= point[1] <= oy + sy
            and z_min <= point[2] <= z_max
        )

    start_node = to_node(start)
    goal_node = to_node(goal)

    def heuristic(node: Node) -> float:
        delta = np.asarray(node, dtype=np.float64) - np.asarray(
            goal_node, dtype=np.float64
        )
        return float(np.linalg.norm(delta))

    start_node_world = to_world(start_node)
    goal_node_world = to_world(goal_node)

    if not within_search_bounds(start_node_world) or not within_search_bounds(
        goal_node_world
    ):
        raise ValueError("start or goal cannot be represented inside the planning grid")

    if environment.collides(
        start_node_world,
        vehicle_radius_m=vehicle_radius_m,
        terrain_clearance_m=terrain_clearance_m,
    ) or environment.collides(
        goal_node_world,
        vehicle_radius_m=vehicle_radius_m,
        terrain_clearance_m=terrain_clearance_m,
    ):
        raise ValueError("start or goal grid node is obstructed")

    if not environment.segment_is_clear(
        start,
        start_node_world,
        vehicle_radius_m=vehicle_radius_m,
        terrain_clearance_m=terrain_clearance_m,
        sample_spacing_m=sample_spacing_m,
    ) or not environment.segment_is_clear(
        goal_node_world,
        goal,
        vehicle_radius_m=vehicle_radius_m,
        terrain_clearance_m=terrain_clearance_m,
        sample_spacing_m=sample_spacing_m,
    ):
        raise ValueError("start or goal grid connector is obstructed")

    offsets: list[Node] = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) != (0, 0, 0)
    ]
    offsets.sort(key=lambda offset: (sum(value * value for value in offset), offset))

    serial = count()
    frontier: list[tuple[float, int, Node]] = []
    heapq.heappush(frontier, (heuristic(start_node), next(serial), start_node))
    came_from: dict[Node, Node | None] = {start_node: None}
    cost_so_far: dict[Node, float] = {start_node: 0.0}
    expanded = 0

    while frontier and expanded < max_expansions:
        _, _, current = heapq.heappop(frontier)
        if current == goal_node:
            break
        expanded += 1
        current_world = to_world(current)

        for dx, dy, dz in offsets:
            neighbor: Node = (current[0] + dx, current[1] + dy, current[2] + dz)
            candidate_world = to_world(neighbor)
            if not (
                ox <= candidate_world[0] <= ox + sx
                and oy <= candidate_world[1] <= oy + sy
                and z_min <= candidate_world[2] <= z_max
            ):
                continue
            if environment.collides(
                candidate_world,
                vehicle_radius_m=vehicle_radius_m,
                terrain_clearance_m=terrain_clearance_m,
            ):
                continue
            if not environment.segment_is_clear(
                current_world,
                candidate_world,
                vehicle_radius_m=vehicle_radius_m,
                terrain_clearance_m=terrain_clearance_m,
                sample_spacing_m=sample_spacing_m,
            ):
                continue

            step_cost = float(np.linalg.norm(np.asarray((dx, dy, dz), dtype=np.float64)))
            new_cost = cost_so_far[current] + step_cost
            if new_cost < cost_so_far.get(neighbor, float("inf")):
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                priority = new_cost + heuristic(neighbor)
                heapq.heappush(frontier, (priority, next(serial), neighbor))
    else:
        raise RuntimeError(
            f"no collision-free forest path found after {expanded} expansions"
        )

    if goal_node not in came_from:
        raise RuntimeError(
            f"no collision-free forest path found after {expanded} expansions"
        )

    nodes: list[Node] = []
    cursor_node: Node | None = goal_node
    while cursor_node is not None:
        nodes.append(cursor_node)
        cursor_node = came_from[cursor_node]
    nodes.reverse()

    raw = [start.copy(), *(to_world(node) for node in nodes), goal.copy()]
    for segment_start, segment_end in zip(raw, raw[1:], strict=False):
        if not environment.segment_is_clear(
            segment_start,
            segment_end,
            vehicle_radius_m=vehicle_radius_m,
            terrain_clearance_m=terrain_clearance_m,
            sample_spacing_m=sample_spacing_m,
        ):
            raise RuntimeError("A* path contains an obstructed endpoint connector")

    # Greedy string-pulling; each retained segment is checked against the
    # same geometry used by the planner and the runtime monitor.
    smoothed = [raw[0]]
    anchor_index = 0
    while anchor_index < len(raw) - 1:
        candidate_index = len(raw) - 1
        while candidate_index > anchor_index + 1 and not environment.segment_is_clear(
            raw[anchor_index],
            raw[candidate_index],
            vehicle_radius_m=vehicle_radius_m,
            terrain_clearance_m=terrain_clearance_m,
            sample_spacing_m=sample_spacing_m,
        ):
            candidate_index -= 1
        smoothed.append(raw[candidate_index])
        anchor_index = candidate_index

    return [point.copy() for point in smoothed[1:]]
