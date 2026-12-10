"""SWARM ISR/SAR Mission Analytics dashboard v2."""
from __future__ import annotations
import math, sys
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swarm_core.config import load_full
from swarm_core.drone import min_separation
from swarm_core.mission import MissionLoop

PALETTE = ["#46D7E8","#6FA8FF","#62D6B0","#F2B85B","#A99BFF",
           "#F18F78","#8BD6E8","#D5A6F5","#B9D77A","#F08FAE"]
BG, PANEL, GRID, MUTED = "#07111D", "#0D1B2A", "#203447", "#9BB0C2"
PHASES = ["TAKEOFF","SEARCH","RETURN","LAND","COMPLETE"]
st.set_page_config(page_title="SWARM ISR/SAR | Mission Analytics",
                   page_icon="🛰️", layout="wide", initial_sidebar_state="expanded")

def style(fig, height=340):
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=PANEL,
        font={"color":"#EAF3FA","family":"Inter, sans-serif"},
        margin={"l":48,"r":22,"t":38,"b":48},
        legend={"orientation":"h","y":1.12,"x":0}, hovermode="x unified")
    fig.update_xaxes(gridcolor=GRID, zeroline=False, title_font={"color":MUTED})
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_font={"color":MUTED})
    return fig

@st.cache_data(show_spinner=False, ttl=3600)
def run_mission(seed: int, sample_every: int) -> dict:
    cfg = load_full(mission_path=ROOT/"config"/"mission.yaml",
        swarm_path=ROOT/"config"/"swarm.yaml",
        perception_path=ROOT/"config"/"perception.yaml",
        network_path=ROOT/"config"/"network.yaml")
    mc = cfg.mission.model_copy(update={"seed":seed})
    loop = MissionLoop(mission=mc, swarm=cfg.swarm, perception=cfg.perception,
                       network=cfg.network, network_profile="clean")
    ids = sorted(d.id for d in loop.drones)
    tracks = {i:{k:[] for k in ("x","y","z","battery","distance","speed")} for i in ids}
    dist = {i:0.0 for i in ids}
    prev = {d.id:d.position.copy() for d in loop.drones}
    tl = {k:[] for k in ("time","phase","coverage","separation","sends",
                         "drops","loss_pct","partition")}
    masks=[]
    free=(loop.world.grid==0).reshape(loop.world.height,loop.world.width)
    free_count=max(1,int(free.sum()))
    def capture():
        for d in loop.drones:
            p=d.position.copy()
            s=tracks[d.id]
            for key,val in (("x",p[0]),("y",p[1]),("z",p[2]),
                ("battery",d.battery_pct),("distance",dist[d.id]),
                ("speed",np.linalg.norm(d.velocity[:2]))):
                s[key].append(float(val))
        obs=np.zeros(loop.world.n_cells,dtype=bool)
        if loop.observed_cells: obs[np.fromiter(loop.observed_cells,dtype=int)]=True
        masks.append(obs.reshape(loop.world.height,loop.world.width))
        observed=int(np.count_nonzero(masks[-1]&free))
        sends,drops=loop.network.send_count,loop.network.drop_count
        vals={"time":loop.clock.t,"phase":loop.fsm.phase.name,
              "coverage":100*observed/free_count,
              "separation":min_separation(loop.drones),"sends":sends,
              "drops":drops,"loss_pct":100*drops/sends if sends else 0,
              "partition":bool(loop.network.partition_active)}
        for k,v in vals.items(): tl[k].append(float(v) if k!="phase" and k!="partition" else v)
    loop.start(); capture()
    limit=max(1,math.ceil(mc.time_limit_s/loop.clock.dt))
    while not loop.finished and loop.clock.step<limit:
        loop.advance()
        for d in loop.drones:
            p=d.position.copy()
            dist[d.id]+=float(np.linalg.norm(p[:2]-prev[d.id][:2]))
            prev[d.id]=p
        if loop.clock.step%sample_every==0 or loop.finished: capture()
    result=loop.result()
    return {"tracks":tracks,"timeline":tl,"masks":masks,"free":free,
        "ids":ids,"area":list(map(float,mc.area.size_m)),
        "origin":list(map(float,mc.area.origin)),"cell":float(mc.area.cell_m),
        "base":list(map(float,mc.base[:2])),"comm_range":float(cfg.swarm.comm_range_m),
        "seed":seed,"sample_every":sample_every,"steps":result.steps,
        "duration":result.simulated_time_s,"phase":result.phase.name,
        "completed":result.completed,"reason":result.completion_reason,
        "coverage_final":result.coverage_pct,"event_count":result.event_count,
        "event_sha":result.event_sha256,"chain_valid":result.event_chain_valid,
        "network_sends":result.network_send_count,"network_drops":result.network_drop_count}

def map_figure(data, idx, selected):
    tl, tracks=data["timeline"],data["tracks"]
    ids=data["ids"] if selected=="All drones" else [int(selected)]
    idx=max(0,min(idx,len(tl["time"])-1))
    ox,oy=data["origin"]; ax,ay=data["area"]; cell=data["cell"]
    z=np.where(~data["free"],-1.0,np.where(data["masks"][idx],1.0,0.0))
    fig=go.Figure()
    fig.add_trace(go.Heatmap(z=z,
        x=ox+(np.arange(z.shape[1])+.5)*cell,
        y=oy+(np.arange(z.shape[0])+.5)*cell,zmin=-1,zmax=1,
        colorscale=[[0,"#263443"],[.32,"#263443"],[.33,"#10283A"],
                    [.66,"#10283A"],[.67,"#1C9C83"],[1,"#1C9C83"]],
        colorbar={"title":"Cell","tickvals":[-1,0,1],
                  "ticktext":["Blocked","Unobserved","Observed"]},
        hovertemplate="X %{x:.1f} m<br>Y %{y:.1f} m<extra></extra>",name="Grid"))
    fig.add_trace(go.Scatter(x=[data["base"][0]],y=[data["base"][1]],
        mode="markers+text",text=["BASE"],textposition="top right",
        marker={"symbol":"star","size":17,"color":"#F2B85B"},name="Base"))
    for i in ids:
        s=tracks[i]; color=PALETTE[(i-1)%len(PALETTE)]; start=max(0,idx-45)
        fig.add_trace(go.Scatter(x=s["x"][start:idx+1],y=s["y"][start:idx+1],
            mode="lines",line={"color":color,"width":2.5},name=f"D{i:02d} path",
            hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[s["x"][idx]],y=[s["y"][idx]],
            mode="markers+text",text=[f"D{i:02d}"],textposition="top center",
            marker={"size":12,"color":color,"line":{"color":"#F4FAFF","width":1}},
            customdata=[[s["z"][idx],s["battery"][idx]]],
            hovertemplate=f"<b>D{i:02d}</b><br>X %{{x:.1f}} m<br>Y %{{y:.1f}} m"
              "<br>Altitude %{customdata[0]:.1f} m<br>Battery %{customdata[1]:.1f}%<extra></extra>",
            name=f"Drone {i:02d}"))
    fig.update_layout(height=610,paper_bgcolor=BG,plot_bgcolor=PANEL,
        font={"color":"#EAF3FA"},margin={"l":20,"r":20,"t":28,"b":42},
        xaxis={"title":"X / East (m)","range":[ox-5,ox+ax+5],"gridcolor":GRID},
        yaxis={"title":"Y / North (m)","range":[oy-5,oy+ay+5],"gridcolor":GRID,
               "scaleanchor":"x","scaleratio":1},
        legend={"orientation":"h","y":-0.12})
    return fig

def overview(data):
    t=data["timeline"]
    c=go.Figure(go.Scatter(x=t["time"],y=t["coverage"],mode="lines",
        line={"color":"#62D6B0","width":3},fill="tozeroy",
        fillcolor="rgba(98,214,176,.12)",name="Observed free area"))
    c.update_yaxes(title="Observed free cells (%)",range=[0,100]); style(c)
    p=go.Figure(go.Scatter(x=t["time"],
        y=[PHASES.index(x) if x in PHASES else -1 for x in t["phase"]],
        customdata=t["phase"],mode="lines",
        line={"shape":"hv","color":"#6FA8FF","width":3},name="Phase",
        hovertemplate="Time %{x:.1f}s<br>Phase %{customdata}<extra></extra>"))
    p.update_yaxes(title="Mission state",tickmode="array",
        tickvals=list(range(len(PHASES))),ticktext=PHASES); style(p)
    return c,p

def fleet(data, selected):
    ids=data["ids"] if selected=="All drones" else [int(selected)]
    times=data["timeline"]["time"]; b=go.Figure(); d=go.Figure()
    for i in ids:
        s=data["tracks"][i]; color=PALETTE[(i-1)%len(PALETTE)]
        b.add_trace(go.Scatter(x=times,y=s["battery"],mode="lines",
            line={"color":color,"width":2},name=f"D{i:02d}"))
        d.add_trace(go.Scatter(x=times,y=s["distance"],mode="lines",
            line={"color":color,"width":2},name=f"D{i:02d}"))
    b.update_yaxes(title="Remaining battery (%)",range=[0,100])
    d.update_yaxes(title="Cumulative horizontal distance (m)",rangemode="tozero")
    style(b); style(d); return b,d

def coordination(data):
    t=data["timeline"]
    s=go.Figure(go.Scatter(x=t["time"],y=t["separation"],mode="lines",
        line={"color":"#F2B85B","width":2.5},name="Minimum pairwise separation"))
    s.update_yaxes(title="Minimum horizontal separation (m)",rangemode="tozero"); style(s)
    n=make_subplots(specs=[[{"secondary_y":True}]])
    n.add_trace(go.Scatter(x=t["time"],y=t["sends"],name="Packets sent",
        line={"color":"#46D7E8","width":2}),secondary_y=False)
    n.add_trace(go.Scatter(x=t["time"],y=t["drops"],name="Packets dropped",
        line={"color":"#F18F78","width":2}),secondary_y=False)
    n.add_trace(go.Scatter(x=t["time"],y=t["loss_pct"],name="Cumulative drop rate",
        line={"color":"#A99BFF","width":2,"dash":"dot"}),secondary_y=True)
    n.update_yaxes(title_text="Packets (cumulative)",secondary_y=False)
    n.update_yaxes(title_text="Drop rate (%)",range=[0,100],secondary_y=True)
    style(n); return s,n

st.markdown("""
<div style="padding:.35rem 0 .8rem">
<div style="font-size:.76rem;letter-spacing:.18em;color:#62D6B0;font-weight:700">
ARQTECH LABS / AUTONOMOUS SYSTEMS</div>
<h1 style="margin:.2rem 0;color:#EAF3FA">SWARM ISR/SAR</h1>
<div style="color:#9BB0C2">Mission Analytics · Deterministic simulation · Dashboard v2</div>
</div>""",unsafe_allow_html=True)
with st.sidebar:
    st.header("Mission controls")
    seed=st.number_input("Random seed",0,999999,42,1)
    sample=st.select_slider("Telemetry sampling",options=[5,10,20,40],value=10)
    start_clicked = st.button("Start mission",type="primary",use_container_width=True)
    restart_clicked = st.button("Restart / regenerate",use_container_width=True)
    st.caption("A missão só começa quando você aciona Start. Replay e métricas são somente leitura.")

if "mission_data" not in st.session_state:
    st.session_state.mission_data = None

if restart_clicked:
    st.session_state.mission_data = None
    run_mission.clear()

if start_clicked or restart_clicked:
    with st.spinner("Running deterministic mission and collecting analytics..."):
        st.session_state.mission_data = run_mission(int(seed),int(sample))

mission = st.session_state.mission_data
if mission is None:
    st.info("Configure a seed e a amostragem na barra lateral. Clique em **Start mission** para iniciar a simulação.")
    st.stop()

tl=mission["timeline"]; count=len(tl["time"])
idx=st.slider("Mission replay position",0,max(0,count-1),0,
              help="Synchronizes map and current-state indicators.")
selected=st.selectbox("Fleet filter",["All drones",*[str(i) for i in mission["ids"]]],
    format_func=lambda v:v if v=="All drones" else f"DRONE-{int(v):02d}")
mean_battery=float(np.mean([s["battery"][idx] for s in mission["tracks"].values()]))
k=st.columns(5)
for col,label,value in zip(k,["FLEET","MISSION STATE","OBSERVED AREA","MEAN BATTERY","ELAPSED"],
    [len(mission["ids"]),tl["phase"][idx],f'{tl["coverage"][idx]:.1f}%',
     f"{mean_battery:.1f}%",f'{tl["time"][idx]:.1f} s']):
    col.metric(label,value)

t_over,t_spatial,t_fleet,t_coord,t_integrity=st.tabs([
    "Mission overview","Spatial intelligence","Fleet analytics",
    "Swarm coordination","Execution & integrity"])
with t_over:
    left,right=st.columns(2); c,p=overview(mission)
    with left: st.markdown("#### Coverage progression"); st.plotly_chart(c,use_container_width=True)
    with right: st.markdown("#### Mission state timeline"); st.plotly_chart(p,use_container_width=True)
    st.caption("Coverage = free grid cells with at least one simulated observation; not target-detection accuracy.")
with t_spatial:
    st.markdown("#### Search area and observed-cell map")
    st.plotly_chart(map_figure(mission,idx,selected),use_container_width=True,
                    config={"displaylogo":False})
    st.caption(f"Grid resolution: {mission['cell']:.1f} m/cell · Green: observed · Blue: unobserved free cells · Gray: blocked.")
with t_fleet:
    left,right=st.columns(2); b,d=fleet(mission,selected)
    with left: st.markdown("#### Battery profile"); st.plotly_chart(b,use_container_width=True)
    with right: st.markdown("#### Cumulative distance"); st.plotly_chart(d,use_container_width=True)
    rows=[]
    for i,s in mission["tracks"].items():
        if selected!="All drones" and i!=int(selected): continue
        rows.append({"Drone":f"D{i:02d}","Altitude (m)":round(s["z"][idx],2),
          "Battery (%)":round(s["battery"][idx],1),"Distance (m)":round(s["distance"][idx],1),
          "Horizontal speed (m/s)":round(s["speed"][idx],2)})
    st.markdown("#### Current aircraft state")
    st.dataframe(rows,use_container_width=True,hide_index=True)
with t_coord:
    left,right=st.columns(2); s,n=coordination(mission)
    with left: st.markdown("#### Pairwise spatial separation"); st.plotly_chart(s,use_container_width=True)
    with right: st.markdown("#### Simulated network traffic"); st.plotly_chart(n,use_container_width=True)
    st.caption("Separation is minimum horizontal distance among pairs. Network counters are simulator sends/drops; no radio-range enforcement or collision-avoidance guarantee is implied.")
    if any(tl["partition"]): st.info("A network partition interval was active in this run.")
    else: st.caption("No network partition was active in the selected clean profile.")
with t_integrity:
    a,b=st.columns(2)
    with a:
        st.markdown("#### Mission execution")
        st.write({"Completed":mission["completed"],"Completion reason":mission["reason"],
          "Final phase":mission["phase"],"Steps":mission["steps"],
          "Simulated duration (s)":round(mission["duration"],2),
          "Telemetry samples":count,"Seed":mission["seed"],"Sampling steps":mission["sample_every"]})
    with b:
        st.markdown("#### Event-chain integrity")
        st.write({"Event count":mission["event_count"],"Chain valid":mission["chain_valid"],
          "Event SHA-256":mission["event_sha"],"Network sends":mission["network_sends"],
          "Network drops":mission["network_drops"],
          "Final observed area (%)":round(mission["coverage_final"],2)})
    total_distance=sum(s["distance"][-1] for s in mission["tracks"].values())
    st.metric("Aggregate horizontal distance",f"{total_distance:,.1f} m",
      help="Sum of per-drone cumulative horizontal distances from sampled positions.")
st.caption("Research simulation only. No real aircraft, live telemetry, RF sensing, target detection, or collision-avoidance guarantee is represented. Dashboard is read-only and does not modify mission dynamics.")
