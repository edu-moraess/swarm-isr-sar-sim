"""Slow, top-down visual replay of real SWARM ISR/SAR MissionLoop trajectories.

Search sectors are a visual metaphor only. They do not represent sensor footprints,
RF energy, target detections, or changes to mission dynamics.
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
from matplotlib.patches import Wedge

from swarm_core.config import load_full
from swarm_core.drone import min_separation
from swarm_core.mission import MissionLoop

BG = "#050B14"
FIELD = "#091522"
TEXT = "#EAF3FA"
MUTED = "#8197AA"
BORDER = "#294255"
AMBER = "#F2B85B"
PALETTE = [
    "#46D7E8", "#6FA8FF", "#62D6B0", "#F2B85B", "#A99BFF",
    "#F18F78", "#8BD6E8", "#D5A6F5", "#B9D77A", "#F08FAE",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=Path("config"))
    parser.add_argument("--output-dir", type=Path, default=Path("swarm_cinematic_v3"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--network-profile", default="clean")
    parser.add_argument("--frames", type=int, default=1440,
                        help="Output frames; 1440 at 24 fps produces a 60-second replay.")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--beam-range-m", type=float, default=30.0)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.frames < 2 or args.fps < 1:
        raise ValueError("frames must be >= 2 and fps >= 1")
    if args.beam_range_m <= 0:
        raise ValueError("beam range must be positive")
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
    tracks = {drone_id: {"xyz": [], "battery": []} for drone_id in ids}
    timeline = {"t": [], "phase": [], "coverage": [], "separation": []}

    def record():
        for drone in loop.drones:
            tracks[drone.id]["xyz"].append(np.asarray(drone.position, dtype=float).copy())
            tracks[drone.id]["battery"].append(float(drone.battery_pct))
        timeline["t"].append(float(loop.clock.t))
        timeline["phase"].append(loop.fsm.phase.name)
        timeline["coverage"].append(float(loop._coverage_pct()))
        timeline["separation"].append(float(min_separation(loop.drones)))

    loop.start()
    record()
    max_steps = max(1, math.ceil(mission_cfg.time_limit_s / loop.clock.dt))
    while not loop.finished and loop.clock.step < max_steps:
        loop.step()
        record()

    result = loop.result()
    times = np.asarray(timeline["t"], dtype=float)
    sample_ids = np.linspace(0, len(times) - 1, min(args.frames, len(times)), dtype=int)
    area = np.asarray(mission_cfg.area.size_m, dtype=float)
    base = np.asarray(mission_cfg.base, dtype=float)
    landing = {
        drone.id: np.asarray(loop.landing_positions[drone.id], dtype=float)
        for drone in loop.drones if drone.id in loop.landing_positions
    }

    # A top-down geospatial canvas makes the real route spread legible without 3D grid clutter.
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    ax = fig.add_axes([0.055, 0.105, 0.70, 0.78])
    ax.set_facecolor(FIELD)
    margin_x = max(float(area[0]) * 0.045, 6.0)
    margin_y = max(float(area[1]) * 0.045, 6.0)
    ax.set_xlim(-margin_x, float(area[0]) + margin_x)
    ax.set_ylim(-margin_y, float(area[1]) + margin_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.0)

    # No coordinate grid: only the operating-area boundary and base reference remain.
    ax.plot(
        [0, area[0], area[0], 0, 0],
        [0, 0, area[1], area[1], 0],
        color="#38566C", linewidth=1.15, alpha=0.75,
    )
    ax.scatter([base[0]], [base[1]], marker="*", s=330, color=AMBER,
               edgecolors="#FFF1D6", linewidths=1.0, zorder=8)
    ax.text(base[0] + 4, base[1] + 4, "BASE / RETURN ZONE",
            color=AMBER, fontsize=9, weight="bold", zorder=9)

    if landing:
        pads = np.stack(list(landing.values()))
        ax.scatter(pads[:, 0], pads[:, 1], marker="s", s=45,
                   facecolors="none", edgecolors="#9AB6C8",
                   linewidths=0.9, alpha=0.65, zorder=4)

    trails, glow, points, beams = {}, {}, {}, {}
    for index, drone_id in enumerate(ids):
        color = PALETTE[index % len(PALETTE)]
        trails[drone_id], = ax.plot([], [], color=color, linewidth=1.0,
                                    alpha=0.24, solid_capstyle="round", zorder=3)
        glow[drone_id] = ax.scatter([], [], s=210, color=color, alpha=0.12,
                                    linewidths=0, zorder=5)
        points[drone_id] = ax.scatter([], [], s=48, color=color,
                                      edgecolors="#F4FAFF", linewidths=0.65,
                                      zorder=7)
        beams[drone_id] = Wedge(
            (0, 0), args.beam_range_m, 0, 28,
            facecolor=color, edgecolor="none", alpha=0.075, zorder=2,
        )
        beams[drone_id].set_visible(False)
        ax.add_patch(beams[drone_id])

    fig.text(0.055, 0.955, "SWARM  /  AUTONOMOUS SEARCH",
             color=TEXT, fontsize=17, weight="bold")
    fig.text(0.057, 0.925,
             f"{mission_cfg.mission_id}   •   SEED {args.seed}   •   TOP-DOWN REPLAY",
             color=MUTED, fontsize=8)

    panel = fig.add_axes([0.785, 0.16, 0.185, 0.68], facecolor="#081522")
    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_color(BORDER)
    panel_text = panel.text(
        0.08, 0.94, "", transform=panel.transAxes, va="top",
        color=TEXT, fontsize=9, family="DejaVu Sans Mono", linespacing=1.75,
    )
    fig.text(
        0.79, 0.095,
        "SEARCH SECTORS ARE VISUAL ONLY\n"
        "No RF / sensing / target detection\n"
        "Landing pads remain separated",
        color=MUTED, fontsize=7,
    )

    def update(frame_no):
        sample = int(sample_ids[frame_no])
        t = float(times[sample])
        phase = timeline["phase"][sample]
        searching = phase == "SEARCH"
        for index, drone_id in enumerate(ids):
            xyz = np.asarray(tracks[drone_id]["xyz"], dtype=float)
            xy = xyz[sample, :2]
            # Keep a short, subdued breadcrumb rather than drawing the entire route over the map.
            trail_start = max(0, sample - 180)
            trail = xyz[trail_start:sample + 1, :2]
            trails[drone_id].set_data(trail[:, 0], trail[:, 1])
            glow[drone_id].set_offsets([xy])
            points[drone_id].set_offsets([xy])

            if searching and xyz[sample, 2] > 1.0:
                angle = (math.degrees(0.32 * t) + index * (360.0 / len(ids))) % 360.0
                beams[drone_id].set_center((float(xy[0]), float(xy[1])))
                beams[drone_id].set_theta1(angle - 17.0)
                beams[drone_id].set_theta2(angle + 17.0)
                beams[drone_id].set_radius(args.beam_range_m)
                beams[drone_id].set_visible(True)
            else:
                beams[drone_id].set_visible(False)

        batteries = [tracks[drone_id]["battery"][sample] for drone_id in ids]
        panel_text.set_text(
            "MISSION STATUS\n"
            "────────────────\n"
            f"PHASE     {phase}\n"
            f"TIME      {t:7.1f} s\n"
            f"FRAME     {frame_no + 1:4d}/{len(sample_ids)}\n\n"
            "AIR VEHICLES\n"
            "────────────────\n"
            f"ACTIVE    {len(ids):7d}\n"
            f"MEAN SOC  {np.mean(batteries):6.2f}%\n\n"
            "SEARCH AREA\n"
            "────────────────\n"
            f"COVERAGE  {timeline['coverage'][sample]:6.2f}%\n"
            f"MIN SEP   {timeline['separation'][sample]:7.3f} m\n\n"
            "SEQUENCE\n"
            "────────────────\n"
            "01  DEPLOY\n"
            "02  SPREAD / SEARCH\n"
            "03  RETURN TO BASE\n"
            "04  SEPARATED LANDING"
        )
        return [
            *trails.values(), *glow.values(), *points.values(),
            *beams.values(), panel_text,
        ]

    animation = FuncAnimation(
        fig, update, frames=len(sample_ids),
        interval=1000 / args.fps, blit=False, repeat=False,
    )
    video = args.output_dir / "swarm_cinematic_search_v3.mp4"
    writer = FFMpegWriter(
        fps=args.fps, codec="libx264", bitrate=7000,
        metadata={"title": "SWARM Slow Search Replay V4"},
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    animation.save(video, writer=writer, dpi=120)
    plt.close(fig)

    summary = {
        "visualization": "cinematic_search_replay_v4",
        "visual_only_search_sectors": True,
        "playback_frames": len(sample_ids),
        "playback_fps": args.fps,
        "playback_duration_s": len(sample_ids) / args.fps,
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
        "landing_positions_xyz_m": {str(key): value.tolist() for key, value in landing.items()},
        "interpretation_limits": [
            "Displayed positions are captured from the real MissionLoop execution.",
            "Top-down rendering changes presentation only, not simulated positions.",
            "Search sectors are decorative, not sensor footprints or RF simulation.",
            "Drones return to the shared base zone using separated landing pads.",
            "No mission dynamics, route planning, sensors, network, or landing logic is modified.",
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
    print("PLAYBACK:", f"{len(sample_ids) / args.fps:.1f}s at {args.fps} fps")
    print("VISUAL ONLY: search sectors do not represent sensing or RF.")
    return 0 if result.completed and result.event_chain_valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
