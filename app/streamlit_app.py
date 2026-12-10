"""Interactive Streamlit dashboard for the deterministic SWARM MissionLoop."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swarm_core.config import load_full  # noqa: E402
from swarm_core.drone import min_separation  # noqa: E402
from swarm_core.mission import MissionLoop  # noqa: E402

PALETTE = [
    "#46D7E8", "#6FA8FF", "#62D6B0", "#F2B85B", "#A99BFF",
    "#F18F78", "#8BD6E8", "#D5A6F5", "#B9D77A", "#F08FAE",
]
BG = "#07111D"
PANEL = "#0D1B2A"
MUTED = "#9BB0C2"


st.set_page_config(
    page_title="SWARM ISR/SAR | Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False, ttl=3600)
def run_mission(seed: int, sample_every: int) -> dict:
    """Run the real MissionLoop once and cache sampled telemetry for replay."""
    cfg = load_full(
        mission_path=ROOT / "config" / "mission.yaml",
        swarm_path=ROOT / "config" / "swarm.yaml",
        perception_path=ROOT / "config" / "perception.yaml",
        network_path=ROOT / "config" / "network.yaml",
    )
    mission_cfg = cfg.mission.model_copy(update={"seed": seed})
    loop = MissionLoop(
        mission=mission_cfg,
        swarm=cfg.swarm,
        perception=cfg.perception,
        network=cfg.network,
        network_profile="clean",
    )

    tracks = {
        drone.id: {"x": [], "y": [], "z": [], "battery": []}
        for drone in loop.drones
    }
    timeline = {"time": [], "phase": [], "coverage": [], "separation": []}

    def capture() -> None:
        for drone in loop.drones:
            tracks[drone.id]["x"].append(float(drone.position[0]))
            tracks[drone.id]["y"].append(float(drone.position[1]))
            tracks[drone.id]["z"].append(float(drone.position[2]))
            tracks[drone.id]["battery"].append(float(drone.battery_pct))
        timeline["time"].append(float(loop.clock.t))
        timeline["phase"].append(loop.fsm.phase.name)
        timeline["coverage"].append(float(loop._coverage_pct()))
        timeline["separation"].append(float(min_separation(loop.drones)))

    loop.start()
    capture()
    max_steps = max(1, math.ceil(mission_cfg.time_limit_s / loop.clock.dt))
    while not loop.finished and loop.clock.step < max_steps:
        loop.advance()
        if loop.clock.step % sample_every == 0 or loop.finished:
            capture()

    result = loop.result()
    return {
        "tracks": tracks,
        "timeline": timeline,
        "drone_ids": sorted(tracks),
        "area": [float(v) for v in mission_cfg.area.size_m],
        "base": [float(v) for v in mission_cfg.base[:2]],
        "seed": seed,
        "sample_every": sample_every,
        "dt": float(loop.clock.dt),
        "steps": result.steps,
        "simulated_time_s": result.simulated_time_s,
        "phase": result.phase.name,
        "completed": result.completed,
        "completion_reason": result.completion_reason,
        "coverage_pct": result.coverage_pct,
        "event_count": result.event_count,
        "event_sha256": result.event_sha256,
        "event_chain_valid": result.event_chain_valid,
        "network_send_count": result.network_send_count,
        "network_drop_count": result.network_drop_count,
    }


def build_figure(data: dict, selected: str, frame_index: int) -> go.Figure:
    ids = data["drone_ids"] if selected == "All drones" else [int(selected)]
    tracks = data["tracks"]
    timeline = data["timeline"]
    n_frames = len(timeline["time"])
    frame_index = max(0, min(frame_index, n_frames - 1))
    area_x, area_y = data["area"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[data["base"][0]], y=[data["base"][1]],
        mode="markers+text", text=["BASE"], textposition="top right",
        marker={"symbol": "star", "size": 18, "color": "#F2B85B",
                "line": {"color": "#FFF1D6", "width": 1}},
        name="Base", hovertemplate="Base<extra></extra>",
    ))

    trace_indices: list[int] = []
    frame_data: list[list[go.Scatter]] = [[] for _ in range(n_frames)]
    for drone_id in ids:
        series = tracks[drone_id]
        color = PALETTE[(drone_id - 1) % len(PALETTE)]
        x_now, y_now = series["x"][frame_index], series["y"][frame_index]
        trail_start = max(0, frame_index - 35)

        trail_idx = len(fig.data)
        fig.add_trace(go.Scatter(
            x=series["x"][trail_start:frame_index + 1],
            y=series["y"][trail_start:frame_index + 1],
            mode="lines", line={"color": color, "width": 2},
            opacity=0.65, name=f"DRONE-{drone_id:02d} trail",
            hoverinfo="skip",
        ))
        trace_indices.append(trail_idx)

        marker_idx = len(fig.data)
        fig.add_trace(go.Scatter(
            x=[x_now], y=[y_now], mode="markers+text",
            text=[f"D{drone_id:02d}"], textposition="top center",
            marker={"size": 13, "color": color,
                    "line": {"color": "#F4FAFF", "width": 1}},
            name=f"DRONE-{drone_id:02d}",
            customdata=[[series["z"][frame_index], series["battery"][frame_index]]],
            hovertemplate=(
                f"<b>DRONE-{drone_id:02d}</b><br>"
                "X: %{x:.1f} m<br>Y: %{y:.1f} m<br>"
                "Altitude: %{customdata[0]:.1f} m<br>"
                "Battery: %{customdata[1]:.1f}%<extra></extra>"
            ),
        ))
        trace_indices.append(marker_idx)

        for frame_no in range(n_frames):
            start = max(0, frame_no - 35)
            frame_data[frame_no].append(go.Scatter(
                x=series["x"][start:frame_no + 1],
                y=series["y"][start:frame_no + 1],
            ))
            frame_data[frame_no].append(go.Scatter(
                x=[series["x"][frame_no]], y=[series["y"][frame_no]],
                customdata=[[series["z"][frame_no], series["battery"][frame_no]]],
            ))

    frames = [
        go.Frame(data=frame_data[i], traces=trace_indices, name=str(i))
        for i in range(n_frames)
    ]
    fig.frames = frames

    slider_steps = [
        {
            "args": [[str(i)], {"mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0}}],
            "label": f"{timeline['time'][i]:.0f}s",
            "method": "animate",
        }
        for i in range(0, n_frames, max(1, n_frames // 24))
    ]
    if not slider_steps or slider_steps[-1]["args"][0][0] != str(n_frames - 1):
        slider_steps.append({
            "args": [[str(n_frames - 1)], {"mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0}}],
            "label": f"{timeline['time'][-1]:.0f}s",
            "method": "animate",
        })

    play_button = {
        "label": "▶ Play",
        "method": "animate",
        "args": [
            None,
            {
                "fromcurrent": True,
                "frame": {"duration": 80, "redraw": True},
                "transition": {"duration": 0},
            },
        ],
    }
    pause_button = {
        "label": "Ⅱ Pause",
        "method": "animate",
        "args": [
            [None],
            {
                "mode": "immediate",
                "frame": {"duration": 0, "redraw": False},
                "transition": {"duration": 0},
            },
        ],
    }

    # The Plotly slider contains sampled steps, not one step per telemetry frame.
    active_slider_step = min(
        len(slider_steps) - 1,
        round(frame_index / max(1, n_frames - 1) * (len(slider_steps) - 1)),
    )

    fig.update_layout(
        height=640,
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font={"color": "#EAF3FA", "family": "Inter, sans-serif"},
        margin={"l": 20, "r": 20, "t": 35, "b": 75},
        xaxis={"range": [-8, area_x + 8], "title": "Leste / X (m)",
               "gridcolor": "#203447", "zeroline": False},
        yaxis={"range": [-8, area_y + 8], "title": "Norte / Y (m)",
               "gridcolor": "#203447", "zeroline": False,
               "scaleanchor": "x", "scaleratio": 1},
        legend={"orientation": "h", "y": -0.18},
        showlegend=True,
        updatemenus=[{
            "type": "buttons",
            "direction": "left",
            "x": 0.0,
            "y": 1.12,
            "showactive": False,
            "buttons": [play_button, pause_button],
        }],
        sliders=[{
            "active": active_slider_step,
            "x": 0.08,
            "y": -0.08,
            "len": 0.90,
            "currentvalue": {"prefix": "Tempo simulado: "},
            "steps": slider_steps,
        }],
    )
    fig.add_shape(
        type="rect", x0=0, y0=0, x1=area_x, y1=area_y,
        line={"color": "#52738A", "width": 2},
        fillcolor="rgba(0,0,0,0)", layer="below",
    )
    return fig


st.markdown(
    """
    <div style="padding: 0.4rem 0 0.7rem 0">
      <div style="font-size:0.78rem;letter-spacing:.18em;color:#62D6B0;font-weight:700">
        ARQTECH LABS / AUTONOMOUS SYSTEMS
      </div>
      <h1 style="margin:.2rem 0;color:#EAF3FA">SWARM ISR/SAR</h1>
      <div style="color:#9BB0C2">Interactive Mission Control · Tier A deterministic simulation</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Mission controls")
    seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
    sample_every = st.select_slider(
        "Telemetry sampling",
        options=[5, 10, 20, 40],
        value=10,
        help="Smaller intervals create smoother playback and use more memory.",
    )
    if st.button("Run / regenerate mission", type="primary", use_container_width=True):
        run_mission.clear()
        st.rerun()
    st.caption("The mission runs from the actual Python MissionLoop. Playback is a read-only view.")

with st.spinner("Executing deterministic mission and collecting drone telemetry..."):
    mission = run_mission(int(seed), int(sample_every))

timeline = mission["timeline"]
n_frames = len(timeline["time"])
selected_frame = st.slider(
    "Scrub mission timeline",
    min_value=0,
    max_value=max(0, n_frames - 1),
    value=0,
    help="This slider updates the telemetry panel. Use Play/Pause on the map for continuous replay.",
)
selected_drone = st.selectbox(
    "Drone focus",
    ["All drones", *[str(i) for i in mission["drone_ids"]]],
    format_func=lambda value: value if value == "All drones" else f"DRONE-{int(value):02d}",
)
frame = selected_frame

c1, c2, c3, c4 = st.columns(4)
c1.metric("AIR VEHICLES", len(mission["drone_ids"]))
c2.metric("MISSION PHASE", timeline["phase"][frame])
c3.metric("AREA OBSERVED", f"{timeline['coverage'][frame]:.1f}%")
c4.metric("SIMULATION TIME", f"{timeline['time'][frame]:.1f} s")

fig = build_figure(mission, selected_drone, frame)
st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})

st.subheader("Individual aircraft telemetry")
rows = []
for drone_id in mission["drone_ids"]:
    if selected_drone != "All drones" and drone_id != int(selected_drone):
        continue
    item = mission["tracks"][drone_id]
    rows.append({
        "Drone": f"DRONE-{drone_id:02d}",
        "X (m)": round(item["x"][frame], 2),
        "Y (m)": round(item["y"][frame], 2),
        "Altitude (m)": round(item["z"][frame], 2),
        "Battery (%)": round(item["battery"][frame], 1),
    })
st.dataframe(rows, use_container_width=True, hide_index=True)

with st.expander("Mission integrity and execution details"):
    left, right = st.columns(2)
    left.write({
        "Mission phase": mission["phase"],
        "Completed": mission["completed"],
        "Completion reason": mission["completion_reason"],
        "Simulation steps": mission["steps"],
        "Simulated time (s)": mission["simulated_time_s"],
        "Network sends": mission["network_send_count"],
        "Network drops": mission["network_drop_count"],
    })
    right.write({
        "Event count": mission["event_count"],
        "Event chain valid": mission["event_chain_valid"],
        "Event SHA-256": mission["event_sha256"],
        "Final observed area (%)": round(mission["coverage_pct"], 2),
    })

st.caption(
    "Research simulation only. Positions and trajectories come from MissionLoop. "
    "The map is a top-down projection; no real aircraft, live telemetry, RF sensing, "
    "target detection, or collision-avoidance guarantee is represented. "
    "The display does not modify mission dynamics."
)
