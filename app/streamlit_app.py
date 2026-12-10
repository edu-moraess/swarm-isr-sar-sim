"""SWARM ISR/SAR Mission Analytics dashboard v2."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
GRID = "#203447"
MUTED = "#9BB0C2"
PHASES = ["TAKEOFF", "SEARCH", "RETURN", "LAND", "COMPLETE"]

st.set_page_config(
    page_title="SWARM ISR/SAR | Mission Analytics",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def style(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font={"color": "#EAF3FA", "family": "Inter, sans-serif"},
        margin={"l": 48, "r": 22, "t": 38, "b": 48},
        legend={"orientation": "h", "y": 1.12, "x": 0},
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, title_font={"color": MUTED})
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_font={"color": MUTED})
    return fig


@st.cache_data(show_spinner=False, ttl=3600)
def run_mission(seed: int, sample_every: int) -> dict:
    """Execute the deterministic mission once and cache its sampled replay data."""
    cfg = load_full(
        mission_path=ROOT / "config" / "mission.yaml",
        swarm_path=ROOT / "config" / "swarm.yaml",
        perception_path=ROOT / "config" / "perception.yaml",
        network_path=ROOT / "config" / "network.yaml",
    )
    mission_config = cfg.mission.model_copy(update={"seed": seed})
    loop = MissionLoop(
        mission=mission_config,
        swarm=cfg.swarm,
        perception=cfg.perception,
        network=cfg.network,
        network_profile="clean",
    )

    drone_ids = sorted(drone.id for drone in loop.drones)
    tracks = {
        drone_id: {
            key: []
            for key in ("x", "y", "z", "battery", "distance", "speed")
        }
        for drone_id in drone_ids
    }
    distance = {drone_id: 0.0 for drone_id in drone_ids}
    previous_positions = {
        drone.id: drone.position.copy() for drone in loop.drones
    }
    timeline = {
        key: []
        for key in (
            "time", "phase", "coverage", "separation",
            "sends", "drops", "loss_pct", "partition",
        )
    }
    masks = []
    free_mask = (loop.world.grid == 0).reshape(
        loop.world.height,
        loop.world.width,
    )
    free_count = max(1, int(free_mask.sum()))

    def capture() -> None:
        for drone in loop.drones:
            position = drone.position.copy()
            series = tracks[drone.id]
            values = (
                ("x", position[0]),
                ("y", position[1]),
                ("z", position[2]),
                ("battery", drone.battery_pct),
                ("distance", distance[drone.id]),
                ("speed", np.linalg.norm(drone.velocity[:2])),
            )
            for key, value in values:
                series[key].append(float(value))

        observed = np.zeros(loop.world.n_cells, dtype=bool)
        if loop.observed_cells:
            observed[np.fromiter(loop.observed_cells, dtype=int)] = True
        masks.append(observed.reshape(loop.world.height, loop.world.width))

        observed_free = int(np.count_nonzero(masks[-1] & free_mask))
        sends = loop.network.send_count
        drops = loop.network.drop_count
        values = {
            "time": loop.clock.t,
            "phase": loop.fsm.phase.name,
            "coverage": 100.0 * observed_free / free_count,
            "separation": min_separation(loop.drones),
            "sends": sends,
            "drops": drops,
            "loss_pct": 100.0 * drops / sends if sends else 0.0,
            "partition": bool(loop.network.partition_active),
        }
        for key, value in values.items():
            timeline[key].append(value)

    loop.start()
    capture()
    time_limit_steps = max(
        1,
        math.ceil(mission_config.time_limit_s / loop.clock.dt),
    )
    while not loop.finished and loop.clock.step < time_limit_steps:
        loop.advance()
        for drone in loop.drones:
            position = drone.position.copy()
            distance[drone.id] += float(
                np.linalg.norm(position[:2] - previous_positions[drone.id][:2])
            )
            previous_positions[drone.id] = position
        if loop.clock.step % sample_every == 0 or loop.finished:
            capture()

    if not loop.finished:
        loop.stop("time_limit")
        capture()

    result = loop.result()
    return {
        "tracks": tracks,
        "timeline": timeline,
        "masks": masks,
        "free": free_mask,
        "ids": drone_ids,
        "area": list(map(float, mission_config.area.size_m)),
        "origin": list(map(float, mission_config.area.origin)),
        "cell": float(mission_config.area.cell_m),
        "base": list(map(float, mission_config.base[:2])),
        "comm_range": float(cfg.swarm.comm_range_m),
        "seed": seed,
        "sample_every": sample_every,
        "steps": result.steps,
        "duration": result.simulated_time_s,
        "phase": result.phase.name,
        "completed": result.completed,
        "reason": result.completion_reason,
        "coverage_final": result.coverage_pct,
        "event_count": result.event_count,
        "event_sha": result.event_sha256,
        "chain_valid": result.event_chain_valid,
        "network_sends": result.network_send_count,
        "network_drops": result.network_drop_count,
    }


def _map_frame_data(data: dict, frame_index: int, drone_ids: list[int]) -> list:
    """Build Plotly frame traces for the grid and selected drone trajectories."""
    tracks = data["tracks"]
    free_mask = data["free"]
    observed_mask = data["masks"][frame_index]
    grid = np.where(~free_mask, -1.0, np.where(observed_mask, 1.0, 0.0))
    frame_data = [go.Heatmap(z=grid)]

    for drone_id in drone_ids:
        series = tracks[drone_id]
        start = max(0, frame_index - 45)
        frame_data.append(
            go.Scatter(
                x=series["x"][start : frame_index + 1],
                y=series["y"][start : frame_index + 1],
            )
        )
        frame_data.append(
            go.Scatter(
                x=[series["x"][frame_index]],
                y=[series["y"][frame_index]],
                customdata=[[
                    series["z"][frame_index],
                    series["battery"][frame_index],
                ]],
            )
        )
    return frame_data


def map_figure(data: dict, index: int, selected: str) -> go.Figure:
    timeline = data["timeline"]
    tracks = data["tracks"]
    drone_ids = data["ids"] if selected == "All drones" else [int(selected)]
    frame_count = len(timeline["time"])
    index = max(0, min(index, frame_count - 1))
    origin_x, origin_y = data["origin"]
    area_x, area_y = data["area"]
    cell = data["cell"]

    grid = np.where(
        ~data["free"],
        -1.0,
        np.where(data["masks"][index], 1.0, 0.0),
    )
    x_centers = origin_x + (np.arange(grid.shape[1]) + 0.5) * cell
    y_centers = origin_y + (np.arange(grid.shape[0]) + 0.5) * cell

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=grid,
            x=x_centers,
            y=y_centers,
            zmin=-1,
            zmax=1,
            colorscale=[
                [0.0, "#263443"], [0.32, "#263443"],
                [0.33, "#10283A"], [0.66, "#10283A"],
                [0.67, "#1C9C83"], [1.0, "#1C9C83"],
            ],
            colorbar={
                "title": "Cell",
                "tickvals": [-1, 0, 1],
                "ticktext": ["Blocked", "Unobserved", "Observed"],
            },
            hovertemplate="X %{x:.1f} m<br>Y %{y:.1f} m<extra></extra>",
            name="Grid",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[data["base"][0]],
            y=[data["base"][1]],
            mode="markers+text",
            text=["BASE"],
            textposition="top right",
            marker={"symbol": "star", "size": 17, "color": "#F2B85B"},
            name="Base",
        )
    )

    animated_trace_indices = [0]
    for drone_id in drone_ids:
        series = tracks[drone_id]
        color = PALETTE[(drone_id - 1) % len(PALETTE)]
        start = max(0, index - 45)

        trail_index = len(fig.data)
        fig.add_trace(
            go.Scatter(
                x=series["x"][start : index + 1],
                y=series["y"][start : index + 1],
                mode="lines",
                line={"color": color, "width": 2.5},
                name=f"D{drone_id:02d} path",
                hoverinfo="skip",
            )
        )
        marker_index = len(fig.data)
        fig.add_trace(
            go.Scatter(
                x=[series["x"][index]],
                y=[series["y"][index]],
                mode="markers+text",
                text=[f"D{drone_id:02d}"],
                textposition="top center",
                marker={
                    "size": 12,
                    "color": color,
                    "line": {"color": "#F4FAFF", "width": 1},
                },
                customdata=[[
                    series["z"][index],
                    series["battery"][index],
                ]],
                hovertemplate=(
                    f"<b>D{drone_id:02d}</b><br>"
                    "X %{x:.1f} m<br>Y %{y:.1f} m"
                    "<br>Altitude %{customdata[0]:.1f} m"
                    "<br>Battery %{customdata[1]:.1f}%<extra></extra>"
                ),
                name=f"Drone {drone_id:02d}",
            )
        )
        animated_trace_indices.extend([trail_index, marker_index])

    frame_indices = np.unique(
        np.linspace(0, frame_count - 1, num=min(frame_count, 120), dtype=int)
    ).tolist()
    fig.frames = [
        go.Frame(
            data=_map_frame_data(data, frame_index, drone_ids),
            traces=animated_trace_indices,
            name=str(frame_index),
        )
        for frame_index in frame_indices
    ]

    slider_steps = [
        {
            "args": [
                [str(frame_index)],
                {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                },
            ],
            "label": f"{timeline['time'][frame_index]:.0f}s",
            "method": "animate",
        }
        for frame_index in frame_indices
    ]
    active_step = min(
        range(len(frame_indices)),
        key=lambda position: abs(frame_indices[position] - index),
    )
    fig.update_layout(
        height=610,
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font={"color": "#EAF3FA"},
        margin={"l": 20, "r": 20, "t": 48, "b": 70},
        xaxis={
            "title": "X / East (m)",
            "range": [origin_x - 5, origin_x + area_x + 5],
            "gridcolor": GRID,
        },
        yaxis={
            "title": "Y / North (m)",
            "range": [origin_y - 5, origin_y + area_y + 5],
            "gridcolor": GRID,
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        legend={"orientation": "h", "y": -0.12},
        updatemenus=[{
            "type": "buttons",
            "direction": "left",
            "x": 0.0,
            "y": 1.13,
            "showactive": False,
            "buttons": [
                {
                    "label": "▶ Play",
                    "method": "animate",
                    "args": [
                        None,
                        {
                            "fromcurrent": True,
                            "frame": {"duration": 90, "redraw": True},
                            "transition": {"duration": 0},
                        },
                    ],
                },
                {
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
                },
            ],
        }],
        sliders=[{
            "active": active_step,
            "x": 0.08,
            "y": -0.08,
            "len": 0.9,
            "currentvalue": {"prefix": "Replay frame: "},
            "steps": slider_steps,
        }],
    )
    fig.add_shape(
        type="rect",
        x0=origin_x,
        y0=origin_y,
        x1=origin_x + area_x,
        y1=origin_y + area_y,
        line={"color": "#52738A", "width": 2},
        fillcolor="rgba(0,0,0,0)",
        layer="below",
    )
    return fig


def overview(data: dict) -> tuple[go.Figure, go.Figure]:
    timeline = data["timeline"]
    coverage = go.Figure(
        go.Scatter(
            x=timeline["time"],
            y=timeline["coverage"],
            mode="lines",
            line={"color": "#62D6B0", "width": 3},
            fill="tozeroy",
            fillcolor="rgba(98,214,176,.12)",
            name="Observed free area",
        )
    )
    coverage.update_yaxes(title="Observed free cells (%)", range=[0, 100])
    style(coverage)

    phase = go.Figure(
        go.Scatter(
            x=timeline["time"],
            y=[
                PHASES.index(value) if value in PHASES else -1
                for value in timeline["phase"]
            ],
            customdata=timeline["phase"],
            mode="lines",
            line={"shape": "hv", "color": "#6FA8FF", "width": 3},
            name="Phase",
            hovertemplate="Time %{x:.1f}s<br>Phase %{customdata}<extra></extra>",
        )
    )
    phase.update_yaxes(
        title="Mission state",
        tickmode="array",
        tickvals=list(range(len(PHASES))),
        ticktext=PHASES,
    )
    style(phase)
    return coverage, phase


def fleet(data: dict, selected: str) -> tuple[go.Figure, go.Figure]:
    drone_ids = data["ids"] if selected == "All drones" else [int(selected)]
    times = data["timeline"]["time"]
    battery = go.Figure()
    distance = go.Figure()

    for drone_id in drone_ids:
        series = data["tracks"][drone_id]
        color = PALETTE[(drone_id - 1) % len(PALETTE)]
        battery.add_trace(
            go.Scatter(
                x=times,
                y=series["battery"],
                mode="lines",
                line={"color": color, "width": 2},
                name=f"D{drone_id:02d}",
            )
        )
        distance.add_trace(
            go.Scatter(
                x=times,
                y=series["distance"],
                mode="lines",
                line={"color": color, "width": 2},
                name=f"D{drone_id:02d}",
            )
        )

    battery.update_yaxes(title="Remaining battery (%)", range=[0, 100])
    distance.update_yaxes(
        title="Cumulative horizontal distance (m)",
        rangemode="tozero",
    )
    style(battery)
    style(distance)
    return battery, distance


def coordination(data: dict) -> tuple[go.Figure, go.Figure]:
    timeline = data["timeline"]
    separation = go.Figure(
        go.Scatter(
            x=timeline["time"],
            y=timeline["separation"],
            mode="lines",
            line={"color": "#F2B85B", "width": 2.5},
            name="Minimum pairwise separation",
        )
    )
    separation.update_yaxes(
        title="Minimum horizontal separation (m)",
        rangemode="tozero",
    )
    style(separation)

    network = make_subplots(specs=[[{"secondary_y": True}]])
    network.add_trace(
        go.Scatter(
            x=timeline["time"],
            y=timeline["sends"],
            name="Packets sent",
            line={"color": "#46D7E8", "width": 2},
        ),
        secondary_y=False,
    )
    network.add_trace(
        go.Scatter(
            x=timeline["time"],
            y=timeline["drops"],
            name="Packets dropped",
            line={"color": "#F18F78", "width": 2},
        ),
        secondary_y=False,
    )
    network.add_trace(
        go.Scatter(
            x=timeline["time"],
            y=timeline["loss_pct"],
            name="Cumulative drop rate",
            line={"color": "#A99BFF", "width": 2, "dash": "dot"},
        ),
        secondary_y=True,
    )
    network.update_yaxes(title_text="Packets (cumulative)", secondary_y=False)
    network.update_yaxes(
        title_text="Drop rate (%)",
        range=[0, 100],
        secondary_y=True,
    )
    style(network)
    return separation, network


st.markdown(
    """
    <div style="padding:.35rem 0 .8rem">
    <div style="font-size:.76rem;letter-spacing:.18em;color:#62D6B0;font-weight:700">
    ARQTECH LABS / AUTONOMOUS SYSTEMS</div>
    <h1 style="margin:.2rem 0;color:#EAF3FA">SWARM ISR/SAR</h1>
    <div style="color:#9BB0C2">Mission Analytics · Deterministic simulation · Dashboard v2</div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Mission controls")
    seed = st.number_input("Random seed", 0, 999999, 42, 1)
    sample = st.select_slider(
        "Telemetry sampling",
        options=[5, 10, 20, 40],
        value=10,
    )
    start_clicked = st.button(
        "Start mission",
        type="primary",
        use_container_width=True,
    )
    restart_clicked = st.button(
        "Restart / regenerate",
        use_container_width=True,
    )
    st.caption(
        "Start executes the complete deterministic simulation before replay. "
        "This is not live telemetry."
    )

if "mission_data" not in st.session_state:
    st.session_state.mission_data = None

if restart_clicked:
    st.session_state.mission_data = None
    run_mission.clear()

if start_clicked or restart_clicked:
    with st.spinner("Running deterministic mission and collecting analytics..."):
        st.session_state.mission_data = run_mission(int(seed), int(sample))

mission = st.session_state.mission_data
if mission is None:
    st.info(
        "Configure a seed and sampling interval in the sidebar, "
        "then click **Start mission**."
    )
    st.stop()

timeline = mission["timeline"]
sample_count = len(timeline["time"])
index = st.slider(
    "Mission replay position",
    0,
    max(0, sample_count - 1),
    0,
    help="Synchronizes the map and analytical panels at the selected sample.",
)
selected = st.selectbox(
    "Fleet filter",
    ["All drones", *[str(drone_id) for drone_id in mission["ids"]]],
    format_func=lambda value: (
        value if value == "All drones" else f"DRONE-{int(value):02d}"
    ),
)
mean_battery = float(
    np.mean([series["battery"][index] for series in mission["tracks"].values()])
)
kpis = st.columns(5)
labels = ["FLEET", "MISSION STATE", "OBSERVED AREA", "MEAN BATTERY", "ELAPSED"]
values = [
    len(mission["ids"]),
    timeline["phase"][index],
    f"{timeline['coverage'][index]:.1f}%",
    f"{mean_battery:.1f}%",
    f"{timeline['time'][index]:.1f} s",
]
for column, label, value in zip(kpis, labels, values, strict=True):
    column.metric(label, value)

tab_overview, tab_spatial, tab_fleet, tab_coordination, tab_integrity = st.tabs(
    [
        "Mission overview",
        "Spatial intelligence",
        "Fleet analytics",
        "Swarm coordination",
        "Execution & integrity",
    ]
)

with tab_overview:
    left, right = st.columns(2)
    coverage_figure, phase_figure = overview(mission)
    with left:
        st.markdown("#### Coverage progression")
        st.plotly_chart(coverage_figure, use_container_width=True)
    with right:
        st.markdown("#### Mission state timeline")
        st.plotly_chart(phase_figure, use_container_width=True)
    st.caption(
        "Coverage = free grid cells with at least one simulated observation; "
        "it is not target-detection accuracy."
    )

with tab_spatial:
    st.markdown("#### Search area and observed-cell map")
    st.plotly_chart(
        map_figure(mission, index, selected),
        use_container_width=True,
        config={"displaylogo": False},
    )
    st.caption(
        f"Grid resolution: {mission['cell']:.1f} m/cell · "
        "Green: observed · Blue: unobserved free cells · Gray: blocked."
    )
    st.caption(
        "Drone markers show the simulator's ground-truth state, not the noisy "
        "GPS-reported estimate. Play/Pause animates this map; the shared replay "
        "slider synchronizes the analytical panels."
    )

with tab_fleet:
    left, right = st.columns(2)
    battery_figure, distance_figure = fleet(mission, selected)
    with left:
        st.markdown("#### Battery profile")
        st.plotly_chart(battery_figure, use_container_width=True)
    with right:
        st.markdown("#### Cumulative distance")
        st.plotly_chart(distance_figure, use_container_width=True)

    rows = []
    for drone_id, series in mission["tracks"].items():
        if selected != "All drones" and drone_id != int(selected):
            continue
        rows.append(
            {
                "Drone": f"D{drone_id:02d}",
                "Altitude (m)": round(series["z"][index], 2),
                "Battery (%)": round(series["battery"][index], 1),
                "Distance (m)": round(series["distance"][index], 1),
                "Horizontal speed (m/s)": round(series["speed"][index], 2),
            }
        )
    st.markdown("#### Current aircraft state")
    st.dataframe(rows, use_container_width=True, hide_index=True)

with tab_coordination:
    left, right = st.columns(2)
    separation_figure, network_figure = coordination(mission)
    with left:
        st.markdown("#### Pairwise spatial separation")
        st.plotly_chart(separation_figure, use_container_width=True)
    with right:
        st.markdown("#### Simulated network traffic")
        st.plotly_chart(network_figure, use_container_width=True)
    st.caption(
        "Separation is minimum horizontal distance among pairs. Network counters "
        "are simulator sends/drops; no radio-range enforcement or collision-avoidance "
        "guarantee is implied."
    )
    if any(timeline["partition"]):
        st.info("A network partition interval was active in this run.")
    else:
        st.caption("No network partition was active in the selected clean profile.")

with tab_integrity:
    left, right = st.columns(2)
    with left:
        st.markdown("#### Mission execution")
        st.write(
            {
                "Completed": mission["completed"],
                "Completion reason": mission["reason"],
                "Final phase": mission["phase"],
                "Steps": mission["steps"],
                "Simulated duration (s)": round(mission["duration"], 2),
                "Telemetry samples": sample_count,
                "Seed": mission["seed"],
                "Sampling steps": mission["sample_every"],
            }
        )
    with right:
        st.markdown("#### Event-chain integrity")
        st.write(
            {
                "Event count": mission["event_count"],
                "Chain valid": mission["chain_valid"],
                "Event SHA-256": mission["event_sha"],
                "Network sends": mission["network_sends"],
                "Network drops": mission["network_drops"],
                "Final observed area (%)": round(mission["coverage_final"], 2),
            }
        )

    total_distance = sum(
        series["distance"][-1] for series in mission["tracks"].values()
    )
    st.metric(
        "Aggregate horizontal distance",
        f"{total_distance:,.1f} m",
        help="Sum of per-drone cumulative horizontal distances integrated at every simulation step.",
    )

st.caption(
    "Research simulation only. No real aircraft, live telemetry, RF sensing, "
    "target detection, or collision-avoidance guarantee is represented. "
    "Dashboard is read-only and does not modify mission dynamics."
)
