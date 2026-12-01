import numpy as np

from swarm_core.environment3d import ForestEnvironment3D, TreeObstacle
from swarm_core.safety import ForestSafetyMonitor


def test_monitor_detects_obstacle_crossed_between_clear_endpoints() -> None:
    base = ForestEnvironment3D.generate(tree_count=0)
    ground = base.terrain_height(50.0, 50.0)
    tree = TreeObstacle(50.0, 50.0, 0.4, 18.0, 5.0, 22.0, trunk_base_z_m=ground)
    forest = ForestEnvironment3D(
        base.origin_xy_m, base.size_xy_m, base.resolution_m,
        base.terrain_z_m, (tree,),
    )
    monitor = ForestSafetyMonitor(forest, sample_spacing_m=0.25)
    start = np.array([30.0, 50.0, 22.0])
    end = np.array([70.0, 50.0, 22.0])

    assert not forest.collides(start, terrain_clearance_m=1.5)
    assert not forest.collides(end, terrain_clearance_m=1.5)
    assert not monitor.segment_is_safe(start, end)


def test_monitor_accepts_clear_segment() -> None:
    forest = ForestEnvironment3D.generate(tree_count=0)
    monitor = ForestSafetyMonitor(forest, sample_spacing_m=0.25)
    assert monitor.segment_is_safe(
        np.array([20.0, 20.0, 40.0]), np.array([80.0, 20.0, 40.0])
    )
