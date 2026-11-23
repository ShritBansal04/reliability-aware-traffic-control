"""Statistics and graphs from actual experiment / training outputs.

    python -m evaluation.plots results/<run name>          # experiment graphs + statistics
    python -m evaluation.plots --training models/dqn        # training curves

Writes into <run>/analysis/:
    summary_stats.csv     mean and std over seeds for every controller x scenario x metric
    degradation.csv       change under each fault scenario relative to the same controller/seed on clean demand
    paired_tests.csv      hybrid vs DQN and hybrid vs Max-Pressure, paired over seeds
    *.png                 comparison, degradation and switching-timeline graphs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METRICS = {
    "avg_waiting_time": "Average waiting time (s/vehicle)",
    "avg_queue": "Average queue (halted vehicles)",
    "max_lane_queue": "Maximum lane queue (vehicles)",
    "throughput": "Throughput (vehicles completed)",
    "avg_travel_time": "Average travel time (s)",
    "total_waiting_time": "Total waiting time (s)",
}
ORDER = ["fixed_time", "queue_aware", "max_pressure", "dqn", "hybrid"]
MODE_COLORS = {"DQN": "#2b8cbe", "MAX_PRESSURE": "#e6550d", "FIXED_TIME": "#756bb1"}


def _order(controllers):
    return [c for c in ORDER if c in controllers] + [c for c in controllers if c not in ORDER]


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    cols = [m for m in METRICS if m in df] + [c for c in ("controller_switches", "fallback_duration",
            "detection_rate", "false_alarm_rate", "detection_delay", "recovery_delay") if c in df]
    return df.groupby(["scenario", "controller"])[cols].agg(["mean", "std"]).round(3)


def degradation(df: pd.DataFrame, base: str) -> pd.DataFrame:
    clean = df[df["scenario"] == base].set_index(["controller", "seed"])
    rows = []
    for _, r in df[df["scenario"].str.startswith("fault_")].iterrows():
        key = (r["controller"], r["seed"])
        if key not in clean.index:
            continue
        b = clean.loc[key]
        for m in ("avg_waiting_time", "avg_queue", "throughput"):
            if m in r and pd.notna(b.get(m)) and b[m]:
                rows.append({"controller": r["controller"], "scenario": r["scenario"], "seed": r["seed"],
                             "metric": m, "clean": b[m], "faulty": r[m],
                             "change_pct": 100.0 * (r[m] - b[m]) / b[m]})
    return pd.DataFrame(rows)


def paired_tests(df: pd.DataFrame, metric: str = "avg_waiting_time") -> pd.DataFrame:
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    rows = []
    for other in ("dqn", "max_pressure"):
        for sc, g in df.groupby("scenario"):
            a = g[g["controller"] == "hybrid"].set_index("seed")[metric]
            b = g[g["controller"] == other].set_index("seed")[metric]
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            diff = (a[common] - b[common]).to_numpy()
            p = np.nan
            if wilcoxon is not None and len(common) >= 5 and np.any(diff != 0):
                p = float(wilcoxon(diff).pvalue)
            rows.append({"scenario": sc, "comparison": f"hybrid - {other}", "metric": metric,
                         "n_seeds": len(common), "mean_diff": diff.mean(),
                         "std_diff": diff.std(ddof=1) if len(diff) > 1 else np.nan,
                         "hybrid_better_in": int((diff < 0).sum()), "wilcoxon_p": p})
    return pd.DataFrame(rows)


def bar_chart(df: pd.DataFrame, metric: str, path: Path):
    scen = list(dict.fromkeys(df["scenario"]))
    ctrls = _order(df["controller"].unique())
    g = df.groupby(["scenario", "controller"])[metric]
    mean, std = g.mean(), g.std()
    x, w = np.arange(len(scen)), 0.8 / len(ctrls)
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(scen)), 4.5))
    for i, c in enumerate(ctrls):
        m = [mean.get((s, c), np.nan) for s in scen]
        e = [std.get((s, c), 0) for s in scen]
        ax.bar(x + (i - (len(ctrls) - 1) / 2) * w, m, w, yerr=e, capsize=2, label=c)
    ax.set_xticks(x, scen, rotation=30, ha="right")
    ax.set_ylabel(METRICS.get(metric, metric))
    ax.set_title(f"{METRICS.get(metric, metric)} by scenario (mean ± std over seeds)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def degradation_chart(deg: pd.DataFrame, path: Path):
    d = deg[deg["metric"] == "avg_waiting_time"]
    if d.empty:
        return
    piv = d.groupby(["scenario", "controller"])["change_pct"].mean().unstack()
    piv = piv[_order(piv.columns)]
    ax = piv.plot.bar(figsize=(9, 4.5))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Change in avg waiting time vs clean demand (%)")
    ax.set_title("Performance degradation under unreliable observations")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def timeline_chart(tl: pd.DataFrame, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(tl["time"], tl["mean_queue"], color="black", lw=1, label="queue (halted vehicles)")
    if "mode" in tl:
        t = tl["time"].to_numpy()
        ends = np.append(t[1:], t[-1] + tl["duration"].iloc[-1])
        for mode, color in MODE_COLORS.items():
            for s, e, m in zip(t, ends, tl["mode"]):
                if m == mode:
                    ax.axvspan(s, e, color=color, alpha=0.25, lw=0)
            ax.plot([], [], color=color, alpha=0.5, lw=8, label=f"mode: {mode}")
    if tl["fault_active"].any():
        ft = tl.loc[tl["fault_active"], "time"]
        ax.axvline(ft.min(), color="red", ls="--", lw=1, label="fault start / end")
        ax.axvline(ft.max(), color="red", ls="--", lw=1)
    ax.set_xlabel("Simulation time (s)")
    ax.set_ylabel("Total halted vehicles")
    ax.set_title(title)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyse(run: Path):
    df = pd.read_csv(run / "summary.csv")
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    summary_stats(df).to_csv(out / "summary_stats.csv")
    base = "normal"
    cfg_path = run / "config.json"
    if cfg_path.exists():
        import json
        base = json.loads(cfg_path.read_text())["faults"]["base_scenario"]
    deg = degradation(df, base)
    deg.to_csv(out / "degradation.csv", index=False)
    paired_tests(df).to_csv(out / "paired_tests.csv", index=False)
    for m in METRICS:
        if m in df and df[m].notna().any():
            bar_chart(df, m, out / f"compare_{m}.png")
    degradation_chart(deg, out / "degradation_waiting_time.png")
    for f in sorted((run / "timelines").glob("hybrid_*.csv")):
        tl = pd.read_csv(f)
        if "fault" in f.stem or "unfamiliar" in f.stem:
            timeline_chart(tl, f"Hybrid controller timeline: {f.stem[len('hybrid_'):]}", out / f"timeline_{f.stem}.png")
    print(f"Analysis written to {out}")


def training_curves(model_dir: Path):
    log = pd.read_csv(model_dir / "training_log.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    w = max(1, len(log) // 20)
    for ax, col, label in zip(axes.flat, ["total_reward", "avg_waiting_time", "epsilon", "mean_loss"],
                              ["Episode reward", "Avg waiting time (s)", "Epsilon", "Mean TD loss"]):
        ax.plot(log["episode"], log[col], alpha=0.4)
        if col != "epsilon":
            ax.plot(log["episode"], log[col].rolling(w, min_periods=1).mean(), lw=2, label=f"{w}-ep moving avg")
            ax.legend(fontsize=8)
        ax.set_title(label)
        ax.set_xlabel("Episode")
        ax.grid(alpha=0.3)
    val = model_dir / "validation_log.csv"
    if val.exists():
        v = pd.read_csv(val)
        axes[0, 1].plot(v["episode"], v["val_avg_waiting_time"], "o-", color="green", label="validation")
        axes[0, 1].legend(fontsize=8)
    fig.suptitle("DQN training (training scenarios vary per episode)")
    fig.tight_layout()
    fig.savefig(model_dir / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"Saved {model_dir / 'training_curves.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", help="results/<run name>")
    p.add_argument("--training", help="model directory with training_log.csv")
    a = p.parse_args()
    if a.training:
        training_curves(Path(a.training))
    if a.run:
        analyse(Path(a.run))
    if not (a.run or a.training):
        sys.exit("Give a results folder and/or --training <model dir>")
