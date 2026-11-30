"""Cinematic visual-only replay of real SWARM ISR/SAR simulator trajectories.

Searchlight cones are a visual metaphor for a scanning spotlight. They are not
RF beams, sensor footprints, target detections, or changes to mission dynamics.
The mission trajectory and separated landing pads remain those of MissionLoop.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from swarm_core.config import load_full
from swarm_core.mission import MissionLoop

BG = "#030812"
PANEL = "#081522"
GRID = "#14283A"
TEXT = "#EAF4FF"
MUTED = "#8AA4BA"
CYAN = "#54DDF5"
AMBER = "#FFC45C"
PALETTE = ["#54DDF5", "#FFC45C", "#9C91FF", "#66E0B5", "#FF936E",
           "#70A8FF", "#E58BFA", "#C8E879", "#FF7FA8", "#B7D7EA"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-dir", type=Path, default=Path("config"))
    p.add_argument("--output-dir", type=Path, default=Path("swarm_cinematic_v3"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--network-profile", default="clean")
    p.add_argument("--frames", type=int, default=720)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--beam-range-m", type=float, default=34.0)
    p.add_argument("--beam-radius-m", type=float, default=8.0)
    return p.parse_args()


def cone_faces(origin, direction, length, radius, phase):
    """Return translucent triangular faces for one animated searchlight cone."""
    d = np.asarray(direction, dtype=float)
    d /= max(float(np.linalg.norm(d)), 1e-9)
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(d, helper))) > 0.92:
        helper = np.array([0.0, 1.0, 0.0])
    u = np.cross(d, helper)
    u /= max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(d, u)
    tip = np.asarray(origin, dtype=float)
    center = tip + d * length
    ring = [
        center + radius * (math.cos(phase + k * 2 * math.pi / 12) * u
                           + math.sin(phase + k * 2 * math.pi / 12) * v)
        for k in range(12)
    ]
    return [[tip, ring[k], ring[(k + 1) % len(ring)]] for k in range(len(ring))], center


def main():
    args = parse_args()
    if args.frames < 2 or args.fps < 1:
        raise ValueError("frames must be >= 2 and fps >= 1")
    if args.beam_range_m <= 0 or args.beam_radius_m <= 0:
        raise ValueError("beam dimensions must be positive")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg missing; in Colab run: !apt-get -qq install -y ffmpeg")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_full(
        mission_path=args.config_dir / "mission.yaml",
        swarm_path=args.config_dir / "swarm.yaml",
        perception_path=args.config_dir / "perception.yaml",
        network_path=args.config_dir / "network.yaml",
    )
    mission_cfg = cfg.mission.model_copy(update={"seed": args.seed})
    loop = MissionLoop(
        mission=mission_cfg, swarm=cfg.swarm, perception=cfg.perception,
        network=cfg.network, network_profile=args.network_profile,
    )

    ids = sorted(drone.id for drone in loop.drones)
    tracks = {i: {"t": [], "xyz": [], "phase": [], "battery": []} for i in ids}
    mission = {"t": [], "phase": [], "coverage": [], "separation": []}

    def record():
        positions = {d.id: np.asarray(d.position, dtype=float).copy() for d in loop.drones}
        for d in loop.drones:
            tracks[d.id]["t"].append(float(loop.clock.t))
            tracks[d.id]["xyz"].append(positions[d.id])
            tracks[d.id]["phase"].append(loop.fsm.phase.name)
            tracks[d.id]["battery"].append(float(d.battery_pct))
        if len(positions) > 1:
            pts = np.stack(list(positions.values()))
            delta = pts[:, None, :2] - pts[None, :, :2]
            dist = np.sqrt(np.sum(delta * delta, axis=2))
            dist[dist == 0] = np.inf
            separation = float(np.min(dist))
        else:
            separation = float("nan")
        mission["t"].append(float(loop.clock.t))
        mission["phase"].append(loop.fsm.phase.name)
        mission["coverage"].append(float(loop._coverage_pct()))
        mission["separation"].append(separation)

    loop.start()
    record()
    max_steps = max(1, math.ceil(mission_cfg.time_limit_s / loop.clock.dt))
    while not loop.finished and loop.clock.step < max_steps:
        loop.step()
        record()

    result = loop.result()
    times = np.asarray(mission["t"], dtype=float)
    sample_ids = np.linspace(0, len(times) - 1, min(args.frames, len(times)), dtype=int)
    area = mission_cfg.area.size_m
    base = np.asarray(mission_cfg.base, dtype=float)
    landing = {d.id: np.asarray(loop.landing_positions[d.id], dtype=float)
               for d in loop.drones if d.id in loop.landing_positions}

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    ax = fig.add_axes([0.035, 0.09, 0.70, 0.80], projection="3d")
    ax.set_facecolor(BG)
    ax.view_init(elev=34, azim=-55)
    ax.set_proj_type("persp")
    ax.set_xlim(0, float(area[0]))
    ax.set_ylim(0, float(area[1]))
    ax.set_zlim(-1, float(cfg.swarm.search_alt_m) + 14)
    ax.set_box_aspect((1, 1, 0.42))
    ax.set_xlabel("EAST  /  m", color=MUTED, labelpad=8)
    ax.set_ylabel("NORTH  /  m", color=MUTED, labelpad=8)
    ax.set_zlabel("ALTITUDE  /  m", color=MUTED, labelpad=8)
    ax.tick_params(colors=MUTED, labelsize=7)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.015, 0.035, 0.06, 1))
        axis.pane.set_edgecolor(GRID)
    ax.grid(color=GRID, alpha=0.30)

    # Sparse terrain reference, not a terrain/elevation model.
    gx = np.linspace(0, float(area[0]), 7)
    gy = np.linspace(0, float(area[1]), 7)
    for x in gx:
        ax.plot([x, x], [0, area[1]], [0, 0], color=GRID, lw=0.45, alpha=0.55)
    for y in gy:
        ax.plot([0, area[0]], [y, y], [0, 0], color=GRID, lw=0.45, alpha=0.55)

    ax.scatter([base[0]], [base[1]], [0], marker="*", s=240, color=AMBER,
               edgecolors=TEXT, linewidths=0.8, depthshade=False)
    ax.text(base[0], base[1], 2.0, "  BASE / RETURN ZONE", color=AMBER, fontsize=8)
    if landing:
        pads = np.stack(list(landing.values()))
        ax.scatter(pads[:, 0], pads[:, 1], pads[:, 2], marker="s", s=48,
                   facecolors="none", edgecolors="#65D9A7", linewidths=1.3)

    trails, markers, beams, heads = {}, {}, {}, {}
    for idx, drone_id in enumerate(ids):
        color = PALETTE[idx % len(PALETTE)]
        trails[drone_id], = ax.plot([], [], [], color=color, lw=1.7, alpha=0.82)
        markers[drone_id] = ax.scatter([], [], [], s=68, color=color,
                                       edgecolors=TEXT, linewidths=0.65, depthshade=False)
        beams[drone_id] = Poly3DCollection([], facecolors=color, edgecolors=color,
                                           linewidths=0.18, alpha=0.105)
        ax.add_collection3d(beams[drone_id])
        heads[drone_id], = ax.plot([], [], [], color=color, lw=1.15, alpha=0.8)

    fig.text(0.045, 0.955, "SWARM  /  AUTONOMOUS SEARCH REPLAY",
             color=TEXT, fontsize=16, fontweight="bold")
    fig.text(0.045, 0.925,
             f"{mission_cfg.mission_id}   •   SEED {args.seed}   •   VISUALIZATION LAYER",
             color=MUTED, fontsize=8)

    panel = fig.add_axes([0.765, 0.13, 0.205, 0.73], facecolor=PANEL)
    panel.set_xticks([]); panel.set_yticks([])
    for s in panel.spines.values():
        s.set_color(GRID)
    panel_text = panel.text(0.08, 0.94, "", transform=panel.transAxes,
                            va="top", color=TEXT, fontsize=9,
                            family="DejaVu Sans Mono", linespacing=1.65)
    fig.text(0.77, 0.08,
             "SEARCHLIGHTS ARE VISUAL ONLY\n"
             "No RF / sensor footprint / target detection\n"
             "Landing pads remain physically separated",
             color=MUTED, fontsize=7)

    def update(frame_no):
        sample = int(sample_ids[frame_no])
        t = float(times[sample])
        phase = mission["phase"][sample]
        searching = phase == "SEARCH"
        for idx, drone_id in enumerate(ids):
            xyz = np.asarray(tracks[drone_id]["xyz"], dtype=float)
            xyz_now = xyz[sample]
            trails[drone_id].set_data_3d(xyz[:sample + 1, 0],
                                         xyz[:sample + 1, 1],
                                         xyz[:sample + 1, 2])
            markers[drone_id]._offsets3d = ([xyz_now[0]], [xyz_now[1]], [xyz_now[2]])

            # The scanning direction is an artistic animation, not a sensor model.
            angle = 0.72 * t + idx * (2 * math.pi / len(ids))
            direction = np.array([math.cos(angle), math.sin(angle), -1.55])
            if searching and xyz_now[2] > 1.0:
                faces, center = cone_faces(
                    xyz_now, direction, args.beam_range_m, args.beam_radius_m,
                    angle * 0.18
                )
                beams[drone_id].set_verts(faces)
                beams[drone_id].set_alpha(0.13)
                heads[drone_id].set_data_3d(
                    [xyz_now[0], center[0]], [xyz_now[1], center[1]],
                    [xyz_now[2], max(0.0, center[2])]
                )
            else:
                beams[drone_id].set_verts([])
                heads[drone_id].set_data_3d([], [], [])

        coverage = float(mission["coverage"][sample])
        sep = float(mission["separation"][sample])
        batteries = [tracks[d]["battery"][sample] for d in ids]
        panel_text.set_text(
            "MISSION STATUS\n"
            "──────────────────\n"
            f"PHASE     {phase}\n"
            f"TIME      {t:7.1f} s\n"
            f"FRAME     {frame_no + 1:4d}/{len(sample_ids)}\n\n"
            "AIR VEHICLES\n"
            "──────────────────\n"
            f"ACTIVE    {len(ids):7d}\n"
            f"MEAN SOC  {np.mean(batteries):6.2f}%\n\n"
            "SEARCH AREA\n"
            "──────────────────\n"
            f"COVERAGE  {coverage:6.2f}%\n"
            f"MIN SEP   {sep:7.3f} m\n\n"
            "SEQUENCE\n"
            "──────────────────\n"
            "01  DEPLOY\n"
            "02  DISTRIBUTE\n"
            "03  SWEEP / SEARCH\n"
            "04  RETURN TO BASE ZONE\n"
            "05  SEPARATED LANDING"
        )
        return [*trails.values(), *markers.values(), *beams.values(),
                *heads.values(), panel_text]

    anim = FuncAnimation(fig, update, frames=len(sample_ids),
                         interval=1000 / args.fps, blit=False, repeat=False)
    video = args.output_dir / "swarm_cinematic_search_v3.mp4"
    writer = FFMpegWriter(
        fps=args.fps, codec="libx264", bitrate=7000,
        metadata={"title": "SWARM Cinematic Search Replay V3"},
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    anim.save(video, writer=writer, dpi=120)
    plt.close(fig)

    summary = {
        "visualization": "cinematic_search_replay_v3",
        "visual_only_searchlight_layer": True,
        "mission_id": mission_cfg.mission_id,
        "seed": args.seed,
        "phase": result.phase.name,
        "completed": result.completed,
        "completion_reason": result.completion_reason,
        "steps": result.steps,
        "simulated_time_s": result.simulated_time_s,
        "coverage_pct": result.coverage_pct,
        "event_chain_valid": result.event_chain_valid,
        "event_sha256": result.event_sha256,
        "landing_positions_xyz_m": {str(k): v.tolist() for k, v in landing.items()},
        "interpretation_limits": [
            "Trajectories come from the real MissionLoop run in this script.",
            "Searchlight cones are decorative visualization, not sensor or RF simulation.",
            "The drones return to the common base zone but use separated landing pads.",
            "No mission dynamics, route planning, sensor, network, or landing logic is modified.",
        ],
    }
    summary_path = args.output_dir / "swarm_cinematic_search_v3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("VIDEO:", video, "| bytes:", video.stat().st_size)
    print("SUMMARY:", summary_path)
    print("MISSION:", result.phase.name, result.completion_reason,
          "| coverage:", f"{result.coverage_pct:.2f}%",
          "| event chain:", result.event_chain_valid)
    print("EVENT SHA256:", result.event_sha256)
    print("VISUAL ONLY: searchlight cones do not represent sensing or RF.")
    return 0 if result.completed and result.event_chain_valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
