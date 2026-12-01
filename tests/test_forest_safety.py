import numpy as np

from swarm_core import mission as mission_module
from swarm_core.config import MissionConfig, PerceptionConfig, SwarmConfig
from swarm_core.environment3d import ForestEnvironment3D, TreeObstacle
from swarm_core.messages import MissionPhase
from swarm_core.mission import MissionLoop
from swarm_core.safety import ForestSafetyMonitor


def test_monitor_detects_obstacle_crossed_between_clear_endpoints() -> None:
    base = ForestEnvironment3D.generate(tree_count=0)
    ground = base.terrain_height(50.0, 50.0)
    tree = TreeObstacle(50.0, 50.0, 0.4, 18.0, 5.0, 22.0, trunk_base_z_m=ground)
    forest = ForestEnvironment3D(
        base.origin_xy_m,
        base.size_xy_m,
        base.resolution_m,
        base.terrain_z_m,
        (tree,),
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
    assert monitor.segment_is_safe(np.array([20.0, 20.0, 40.0]), np.array([80.0, 20.0, 40.0]))


def test_mission_loop_logs_passive_search_segment_violation(monkeypatch) -> None:
    base = ForestEnvironment3D.generate(tree_count=0)
    ground = base.terrain_height(50.0, 50.0)
    tree = TreeObstacle(50.0, 50.0, 0.4, 18.0, 5.0, 22.0, trunk_base_z_m=ground)
    forest = ForestEnvironment3D(
        base.origin_xy_m,
        base.size_xy_m,
        base.resolution_m,
        base.terrain_z_m,
        (tree,),
    )
    loop = MissionLoop(
        MissionConfig(),
        SwarmConfig(n_drones=1),
        PerceptionConfig(),
        forest_environment=forest,
    )
    loop.start()
    drone = loop.drones[0]
    loop.fsm.phase = MissionPhase.SEARCH
    drone.phase = MissionPhase.SEARCH
    drone.position = np.array([44.1, 50.0, 22.0])
    drone.gps_pos = drone.position.copy()
    drone.velocity = np.array([10.0, 0.0, 0.0])
    drone.waypoints = [np.array([100.0, 50.0, 22.0])]
    drone.wp_idx = 0
    original_step_drone = mission_module.step_drone
    observed_braking: list[bool] = []

    def capture_step_drone(*args, **kwargs):
        observed_braking.append(bool(kwargs["braking"]))
        original_step_drone(*args, **kwargs)

    monkeypatch.setattr(mission_module, "step_drone", capture_step_drone)
    monkeypatch.setattr(loop.world, "wind_velocity", lambda: np.zeros(2))

    result = loop.step()

    assert observed_braking == [True]
    assert result.forest_safety_violation_count == 1
    assert result.completion_reason == "forest_safety_violation"
    assert not result.completed
    assert loop.finished
    assert any(event.kind == "forest_safety_violation" for event in loop.events.events)
    assert any(
        event.kind == "mission_stopped"
        and event.payload.get("reason") == "forest_safety_violation"
        for event in loop.events.events
    )
    stopped_step = result.steps
    assert loop.step().steps == stopped_step
