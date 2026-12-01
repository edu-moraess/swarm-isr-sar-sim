import numpy as np
import pytest

from swarm_core.environment3d import ForestEnvironment3D, TreeObstacle


def test_forest_generation_is_deterministic() -> None:
    first = ForestEnvironment3D.generate(seed=17, tree_count=12)
    second = ForestEnvironment3D.generate(seed=17, tree_count=12)
    assert first.terrain_z_m.shape == second.terrain_z_m.shape
    assert np.array_equal(first.terrain_z_m, second.terrain_z_m)
    assert first.trees == second.trees


def test_terrain_height_is_bounded_and_interpolated() -> None:
    forest = ForestEnvironment3D.generate(tree_count=0)
    z = forest.terrain_height(50.0, 75.0)
    assert -5.0 < z < 5.0
    with pytest.raises(ValueError):
        forest.terrain_height(-1.0, 10.0)


def test_tree_obstacle_detects_trunk_and_canopy() -> None:
    tree = TreeObstacle(10.0, 10.0, 0.3, 8.0, 3.0, 9.0)
    assert tree.contains(np.array([10.0, 10.0, 4.0]))
    assert tree.contains(np.array([12.0, 10.0, 9.0]))
    assert not tree.contains(np.array([20.0, 20.0, 20.0]))


def test_environment_detects_outside_terrain_and_tree_collision() -> None:
    forest = ForestEnvironment3D.generate(seed=3, tree_count=0)
    ground = forest.terrain_height(30.0, 30.0)
    assert forest.collides(np.array([30.0, 30.0, ground + 0.5]))
    assert not forest.collides(np.array([30.0, 30.0, ground + 5.0]))
    assert forest.collides(np.array([-1.0, 30.0, 20.0]))


def test_segment_clearance_detects_intermediate_collision() -> None:
    forest = ForestEnvironment3D.generate(tree_count=0)
    z = forest.terrain_height(100.0, 100.0) + 0.5
    start = np.array([90.0, 100.0, z])
    end = np.array([110.0, 100.0, z])
    assert not forest.segment_is_clear(start, end)


def test_invalid_geometry_inputs_are_rejected() -> None:
    with pytest.raises(ValueError):
        ForestEnvironment3D.generate(resolution_m=0)
    forest = ForestEnvironment3D.generate(tree_count=0)
    with pytest.raises(ValueError):
        forest.collides(np.array([1.0, 2.0]))


def test_generated_tree_trunk_is_anchored_to_local_terrain() -> None:
    forest = ForestEnvironment3D.generate(seed=23, tree_count=8)
    for tree in forest.trees:
        assert tree.trunk_base_z_m == pytest.approx(
            forest.terrain_height(tree.x_m, tree.y_m)
        )


def test_tree_trunk_uses_local_base_elevation() -> None:
    tree = TreeObstacle(10.0, 10.0, 0.3, 8.0, 2.0, 10.0, trunk_base_z_m=5.0)
    assert not tree.contains(np.array([10.0, 10.0, 4.5]))
    assert tree.contains(np.array([10.0, 10.0, 5.5]))
    assert tree.contains(np.array([10.0, 10.0, 12.5]))
    assert not tree.contains(np.array([10.0, 10.0, 13.5]))
