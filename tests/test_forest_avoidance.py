import numpy as np
import pytest

from swarm_core.environment3d import ForestEnvironment3D, TreeObstacle
from swarm_core.planning.forest_avoidance import plan_forest_path


def test_planner_uses_direct_path_when_clear() -> None:
    forest = ForestEnvironment3D.generate(tree_count=0)
    start = np.array([20.0, 20.0, 30.0])
    goal = np.array([80.0, 20.0, 30.0])
    path = plan_forest_path(forest, start, goal)
    assert len(path) == 1
    assert np.array_equal(path[-1], goal)


def test_planner_routes_around_tree_canopy() -> None:
    base = ForestEnvironment3D.generate(tree_count=0)
    tree = TreeObstacle(50.0, 50.0, 0.4, 18.0, 5.0, 22.0)
    forest = ForestEnvironment3D(
        base.origin_xy_m,
        base.size_xy_m,
        base.resolution_m,
        base.terrain_z_m,
        (tree,),
    )
    start = np.array([30.0, 50.0, 22.0])
    goal = np.array([70.0, 50.0, 22.0])
    path = plan_forest_path(forest, start, goal, grid_resolution_m=2.0)
    points = [start] + path
    assert len(path) > 1
    assert all(
        forest.segment_is_clear(a, b, terrain_clearance_m=1.5, sample_spacing_m=0.25)
        for a, b in zip(points, points[1:], strict=False)
    )
    assert any(abs(float(point[1]) - 50.0) > 5.0 or point[2] > 28.0 for point in path)


def test_planner_rejects_obstructed_start() -> None:
    forest = ForestEnvironment3D.generate(tree_count=0)
    start = np.array([30.0, 30.0, forest.terrain_height(30.0, 30.0)])
    goal = np.array([60.0, 30.0, 30.0])
    with pytest.raises(ValueError, match="start position"):
        plan_forest_path(forest, start, goal)


def test_planner_is_deterministic() -> None:
    base = ForestEnvironment3D.generate(tree_count=0)
    tree = TreeObstacle(50.0, 50.0, 0.4, 18.0, 5.0, 22.0)
    forest = ForestEnvironment3D(
        base.origin_xy_m,
        base.size_xy_m,
        base.resolution_m,
        base.terrain_z_m,
        (tree,),
    )
    start = np.array([30.0, 50.0, 22.0])
    goal = np.array([70.0, 50.0, 22.0])
    first = plan_forest_path(forest, start, goal)
    second = plan_forest_path(forest, start, goal)
    assert len(first) == len(second)
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_planned_path_includes_safe_start_and_goal_connectors() -> None:
    base = ForestEnvironment3D.generate(tree_count=0)
    tree = TreeObstacle(50.0, 50.0, 0.4, 18.0, 5.0, 22.0)
    forest = ForestEnvironment3D(
        base.origin_xy_m,
        base.size_xy_m,
        base.resolution_m,
        base.terrain_z_m,
        (tree,),
    )
    start = np.array([30.3, 50.2, 22.3])
    goal = np.array([70.4, 50.1, 22.2])
    path = plan_forest_path(forest, start, goal, grid_resolution_m=2.0)
    points = [start] + path
    assert np.array_equal(path[-1], goal)
    assert all(
        forest.segment_is_clear(
            first, second, terrain_clearance_m=1.5, sample_spacing_m=0.25
        )
        for first, second in zip(points, points[1:], strict=False)
    )
