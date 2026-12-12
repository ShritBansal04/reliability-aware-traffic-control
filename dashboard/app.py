"""Streamlit dashboard. Run from the project folder:   streamlit run dashboard/app.py

Every number shown here is read from real outputs: experiment folders in results/,
training logs in models/, or a simulation started from the Simulation page.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
import subprocess

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from controllers import CONTROLLERS, make_controller  # noqa: E402
from simulation.config import load_config  # noqa: E402

RESULTS, MODELS = ROOT / "results", ROOT / "models"
MODE_COLORS = {"DQN": "#2b8cbe", "MAX_PRESSURE": "#e6550d", "FIXED_TIME": "#756bb1"}
METRICS = ["avg_waiting_time", "avg_queue", "max_lane_queue", "throughput", "avg_travel_time", "total_waiting_time"]

st.set_page_config(page_title="Reliability-Aware Traffic Signal Control", layout="wide")
cfg = load_config()


def ensure_sumo_network():
    from simulation.sumo_utils import NET_FILE
    import subprocess

    if NET_FILE.exists():
        return

    st.info("SUMO network not found. Building it now...")

    result = subprocess.run(
        [sys.executable, str(ROOT / "sumo" / "build_network.py")],
        cwd=ROOT,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        st.error("Failed to build SUMO network.")
        st.code(result.stdout + "\n" + result.stderr)
        st.stop()

    if not NET_FILE.exists():
        st.error("Network generation completed, but the file was not created.")
        st.stop()


def experiment_runs() -> list[Path]:
    return sorted([p for p in RESULTS.glob("*") if (p / "summary.csv").exists()],
                  key=lambda p: p.stat().st_mtime, reverse=True)


def model_dirs() -> list[Path]:
    return sorted([p for p in MODELS.glob("*") if (p / "training_log.csv").exists()])


def pick_run(key: str) -> Path | None:
    runs = experiment_runs()
    if not runs:
        st.info("No experiment results yet. Run `python -m evaluation.run_experiments` first.")
        return None
    return st.selectbox("Experiment run", runs, format_func=lambda p: p.name, key=key)


def mode_timeline(tl: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    if "mode" in tl:
        t = tl["time"].tolist()
        ends = t[1:] + [t[-1] + tl["duration"].iloc[-1]]
        start, cur = t[0], tl["mode"].iloc[0]
        for i in range(1, len(t) + 1):
            if i == len(t) or tl["mode"].iloc[i] != cur:
                fig.add_vrect(x0=start, x1=ends[i - 1], fillcolor=MODE_COLORS.get(cur, "grey"),
                              opacity=0.2, line_width=0)
                if i < len(t):
                    start, cur = t[i], tl["mode"].iloc[i]
    fig.add_trace(go.Scatter(x=tl["time"], y=tl["mean_queue"], name="queue", line=dict(color="black", width=1)))
    if tl["fault_active"].any():
        ft = tl.loc[tl["fault_active"], "time"]
        for x in (ft.min(), ft.max()):
            fig.add_vline(x=x, line_dash="dash", line_color="red")
    fig.update_layout(title=title, xaxis_title="Simulation time (s)", yaxis_title="Halted vehicles", height=380)
    return fig


# ------------------------------------------------------------------ pages
def page_overview():
    st.title("Reliability-Aware Adaptive Traffic Signal Control")
    st.markdown(
        "**Research question:** can reliability-aware switching between a DQN controller and a "
        "Max-Pressure controller reduce performance degradation under unfamiliar traffic or unreliable "
        "inputs, while keeping DQN performance under normal conditions?")
    st.graphviz_chart("""
    digraph {
      rankdir=LR; node [shape=box, style=rounded];
      SUMO [label="SUMO\\n4-way intersection"]; TraCI [label="Python + TraCI\\nenvironment"];
      FI [label="Fault injection\\n(experiments only)"]; MON [label="Reliability monitor"];
      DQN [label="DQN"]; MP [label="Max-Pressure\\nfallback"]; FT [label="Fixed-time\\nlast resort"];
      SAFE [label="Safety layer\\nmin green, yellow, all-red"];
      SUMO -> TraCI -> FI -> MON; MON -> DQN [label="reliable"]; MON -> MP [label="unreliable"];
      MON -> FT [label="too little data"]; DQN -> SAFE; MP -> SAFE; FT -> SAFE; SAFE -> SUMO;
    }""")
    st.subheader("Controllers")
    st.table(pd.DataFrame({
        "Controller": ["Fixed-time", "Queue-aware", "Max-Pressure", "DQN", "Hybrid"],
        "How it chooses the green phase": [
            "Cycles through phases with fixed green times",
            "Phase with the most stopped vehicles",
            "Phase with the highest upstream-minus-downstream pressure",
            "Learned Q-values from lane counts, queues, speeds, phase",
            "DQN when data is reliable, Max-Pressure (or fixed-time) otherwise"]}))
    runs = experiment_runs()
    if runs:
        df = pd.read_csv(runs[0] / "summary.csv")
        st.subheader(f"Latest experiment: {runs[0].name}")
        st.dataframe(df.pivot_table(index="controller", columns="scenario", values="avg_waiting_time").round(1))
        st.caption("Average waiting time (s/vehicle), mean over seeds.")


def page_simulation():
    st.title("Run a simulation")
    c1, c2, c3, c4 = st.columns(4)
    scenarios = list(cfg["scenarios"]) + [f"fault_{f}" for f in cfg["faults"]["types"]]
    scenario = c1.selectbox("Scenario", scenarios)
    controller = c2.selectbox("Controller", CONTROLLERS)
    horizon = c3.number_input("Duration (s)", 300, 7200, 1800, step=300)
    seed = c4.number_input("Seed", 0, 99999, 42)
    model = None
    if controller in ("dqn", "hybrid"):
        cands = sorted(MODELS.rglob("*.pt"))
        if not cands:
            st.warning("No trained model found in models/. Train one with `python -m rl.train`.")
            return
        model = st.selectbox("DQN checkpoint", cands, format_func=lambda p: str(p.relative_to(ROOT)))
    gui = st.checkbox("Open SUMO-GUI as well (slower)")
    if not st.button("Start simulation", type="primary"):
        return

    ensure_sumo_network()
    
    from evaluation.metrics import run_episode

    chart, status, rows = st.empty(), st.empty(), []

    def update(row):
        rows.append(row)
        if len(rows) % 10 == 0:
            df = pd.DataFrame(rows)
            chart.line_chart(df.set_index("time")["mean_queue"])
            msg = f"t = {row['time']:.0f}s | phase {row['action']} | queue {row['mean_queue']:.1f}"
            if "mode" in row:
                msg += f" | mode {row['mode']} | {row['reliability']} {row['reasons']}"
            status.write(msg)

    with st.spinner("Simulating..."):
        summary, tl, events = run_episode(cfg, make_controller(controller, cfg, str(model) if model else None),
                                          scenario, int(seed), RESULTS / "dashboard_runs", horizon=int(horizon),
                                          gui=gui, callback=update)
    out = RESULTS / "dashboard_runs" / "timelines"
    out.mkdir(parents=True, exist_ok=True)
    tl.to_csv(out / f"{controller}_{scenario}_{seed}.csv", index=False)
    st.success("Finished")
    st.plotly_chart(mode_timeline(tl, "Queue over time"), width="stretch")
    st.json({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()})
    if events:
        st.dataframe(pd.DataFrame(events))


def page_training():
    st.title("DQN training")
    dirs = model_dirs()
    if not dirs:
        st.info("No training logs yet. Run `python -m rl.train`.")
        return
    d = st.selectbox("Training run", dirs, format_func=lambda p: p.name)
    log = pd.read_csv(d / "training_log.csv")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(log, x="episode", y="total_reward", title="Episode reward"), width="stretch")
    fig = px.line(log, x="episode", y="avg_waiting_time", title="Average waiting time (training episodes)")
    if (d / "validation_log.csv").exists():
        v = pd.read_csv(d / "validation_log.csv")
        fig.add_scatter(x=v["episode"], y=v["val_avg_waiting_time"], mode="lines+markers", name="validation")
    c2.plotly_chart(fig, width="stretch")
    c1.plotly_chart(px.line(log, x="episode", y="epsilon", title="Epsilon"), width="stretch")
    c2.plotly_chart(px.line(log, x="episode", y="mean_loss", title="Training loss"), width="stretch")
    st.subheader("Checkpoints")
    st.table(pd.DataFrame([{"file": p.name, "size_kb": round(p.stat().st_size / 1024, 1)} for p in d.glob("*.pt")]))
    st.dataframe(log.tail(20))


def page_comparison():
    st.title("Controller comparison")
    run = pick_run("cmp")
    if run is None:
        return
    df = pd.read_csv(run / "summary.csv")
    scen = st.multiselect("Scenarios", df["scenario"].unique().tolist(), default=df["scenario"].unique().tolist())
    metric = st.selectbox("Metric", [m for m in METRICS if m in df])
    d = df[df["scenario"].isin(scen)]
    g = d.groupby(["scenario", "controller"])[metric].agg(["mean", "std"]).reset_index()
    st.plotly_chart(px.bar(g, x="scenario", y="mean", color="controller", barmode="group", error_y="std",
                           labels={"mean": metric}), width="stretch")
    st.dataframe(d.groupby("controller")[[m for m in METRICS if m in d]].mean().round(2))


def page_reliability():
    st.title("Reliability monitoring")
    run = pick_run("rel")
    if run is None:
        return
    files = sorted((run / "timelines").glob("hybrid_*.csv"))
    if not files:
        st.info("This run has no hybrid controller timelines.")
        return
    f = st.selectbox("Hybrid run", files, format_func=lambda p: p.stem)
    tl = pd.read_csv(f)
    t = st.slider("Inspect time (s)", int(tl["time"].min()), int(tl["time"].max()), int(tl["time"].min()), step=5)
    row = tl[tl["time"] <= t].iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reliability", row["reliability"])
    c2.metric("Active controller", row["mode"])
    c3.metric("Reason", row["reasons"] if isinstance(row["reasons"], str) and row["reasons"] else "-")
    c4.metric("Fault injected (ground truth)", "yes" if row["fault_active"] else "no")
    st.plotly_chart(mode_timeline(tl, f.stem), width="stretch")
    ev = run / "events.csv"
    if ev.exists() and ev.stat().st_size > 1:
        e = pd.read_csv(ev)
        parts = f.stem.split("_")
        e = e[(e["scenario"] == "_".join(parts[1:-1])) & (e["seed"] == int(parts[-1]))]
        st.subheader("Switching history")
        st.dataframe(e)
    s = pd.read_csv(run / "summary.csv")
    cols = [c for c in ["scenario", "seed", "controller_switches", "fallback_duration", "detection_rate",
                        "false_alarms", "missed_detections", "detection_delay", "recovery_delay"] if c in s]
    st.subheader("Detection and recovery (all hybrid runs)")
    st.dataframe(s[s["controller"] == "hybrid"][cols])


def page_scenarios():
    st.title("Scenario analysis")
    run = pick_run("scn")
    if run is None:
        return
    df = pd.read_csv(run / "summary.csv")
    metric = st.selectbox("Metric", [m for m in METRICS if m in df], key="scn_m")
    piv = df.pivot_table(index="controller", columns="scenario", values=metric)
    st.plotly_chart(px.imshow(piv.round(1), text_auto=True, aspect="auto", title=f"{metric} (mean over seeds)"),
                    width="stretch")
    deg = run / "analysis" / "degradation.csv"
    if deg.exists():
        d = pd.read_csv(deg)
        d = d[d["metric"] == "avg_waiting_time"].groupby(["scenario", "controller"])["change_pct"].mean().reset_index()
        st.plotly_chart(px.bar(d, x="scenario", y="change_pct", color="controller", barmode="group",
                               title="Change in waiting time under unreliable observations (%)"),
                        width="stretch")
    else:
        st.caption("Run `python -m evaluation.plots <run>` to compute degradation.")


def page_results():
    st.title("Results")
    run = pick_run("res")
    if run is None:
        return
    df = pd.read_csv(run / "summary.csv")
    st.dataframe(df)
    st.download_button("Download summary.csv", df.to_csv(index=False), f"{run.name}_summary.csv")
    analysis = run / "analysis"
    if analysis.exists():
        for csv in sorted(analysis.glob("*.csv")):
            st.download_button(f"Download {csv.name}", csv.read_bytes(), f"{run.name}_{csv.name}")
        for png in sorted(analysis.glob("*.png")):
            st.image(str(png), caption=png.stem)
    # simple markdown report built only from the measured results
    buf = io.StringIO()
    buf.write(f"# Experiment report: {run.name}\n\n")
    if (run / "config.json").exists():
        ex = json.loads((run / "config.json").read_text())["experiments"]
        buf.write(f"Controllers: {', '.join(ex['controllers'])}  \nScenarios: {', '.join(ex['scenarios'])}  \n"
                  f"Seeds: {ex['seeds']}\n\n")
    for m in [m for m in METRICS if m in df]:
        buf.write(f"## {m} (mean over seeds)\n\n")
        buf.write(df.pivot_table(index="controller", columns="scenario", values=m).round(2).to_markdown() + "\n\n")
    st.download_button("Export report (Markdown)", buf.getvalue(), f"{run.name}_report.md")


PAGES = {"1. Overview": page_overview, "2. Simulation": page_simulation, "3. DQN training": page_training,
         "4. Controller comparison": page_comparison, "5. Reliability monitoring": page_reliability,
         "6. Scenario analysis": page_scenarios, "7. Results": page_results}
PAGES[st.sidebar.radio("Page", list(PAGES))]()
