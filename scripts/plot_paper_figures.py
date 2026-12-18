
"""
Figures

    0  fig0_traffic_profile        polling-cycle profile + burst multipliers  (no results needed)
    1  fig1_training_curves        reward + per-class metrics from logs/progress.csv (no results needed)
    2  fig2_delivery_by_mode       delivered % per class x mode x policy
    3  fig3_deadline_viol_by_mode  deadline-violation % per class x mode x policy
    4  fig4_headroom_sweep         one class vs link capacity
    5  fig5_allocation_ts          stacked bandwidth shares over time
    6  fig6_pareto                 control vs background delivery trade-off
    7  fig7_checkpoint_progress    round0 -> final learning progress vs static
    8  fig8_burst_response         queue length over time, static vs PPO
    +  table_summary.csv
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

SINGLE_COL = (3.5, 2.6)   
DOUBLE_COL = (7.16, 3.2)  
CLASSES = ["control", "monitoring", "background"]
MODES = ["off", "moderate", "severe", "stress"]


def _apply_style(style):
    global SINGLE_COL, DOUBLE_COL
    mpl.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100})
    if style == "slides":
        plt.style.use("default")
        mpl.rcParams.update({
            "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
            "legend.fontsize": 10, "xtick.labelsize": 11, "ytick.labelsize": 11,
            "axes.spines.top": False, "axes.spines.right": False,
        })
        SINGLE_COL, DOUBLE_COL = (6.0, 4.2), (11.0, 4.2)
        print("[style] slides")
        return
    try:
        import scienceplots  
        plt.style.use(["science", "ieee", "no-latex"])
        print("[style] scienceplots (IEEE, no-latex)")
    except Exception:
        plt.style.use("default")
        print("[style] scienceplots unavailable; using matplotlib default "
              "(pip install SciencePlots)")
    mpl.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight"})


#  data loading 

def load_all(results_dir):
    """Return a flat DataFrame of per-episode aggregates AND a dict of
    per-step arrays keyed by (policy, mode, headroom, seed)."""
    rows = []
    series = {}
    for npz in sorted(Path(results_dir).glob("*.npz")):
        try:
            pol, mode, h, s = npz.stem.split("__")   
            hr, seed = float(h[1:]), int(s[1:])
        except ValueError:
            print(f"  [skip] unexpected file name: {npz.name}")
            continue
        d = np.load(npz, allow_pickle=True)
        names = [str(x) for x in d["class_names"]]
        arrived = d["arrived"].sum(axis=0)
        delivered = d["delivered"].sum(axis=0)
        lost = d["lost"].sum(axis=0)
        late = d["late"].sum(axis=0)
        for ci, name in enumerate(names):
            a = max(int(arrived[ci]), 1)
            rows.append(dict(
                policy=pol, mode=mode, headroom=hr, seed=seed, cls=name,
                arrived=int(arrived[ci]), delivered=int(delivered[ci]),
                lost=int(lost[ci]), late=int(late[ci]),
                delivered_pct=100.0 * delivered[ci] / a,
                lost_pct=100.0 * lost[ci] / a,
                late_pct=100.0 * late[ci] / a,
                reward_sum=float(d["reward"].sum()),
            ))
        series[(pol, mode, hr, seed)] = d
    return pd.DataFrame(rows), series


def _ckpt_key(p):
    if p.startswith("round") and p[5:].isdigit():
        return (0, int(p[5:]))
    return (1, 0) if p == "final" else (2, 0)


def _policy_order(df):
    """static/random first, then PPO checkpoints in training order."""
    fixed = [p for p in ("static", "random") if p in df["policy"].unique()]
    ppo = sorted((p for p in df["policy"].unique() if p not in ("static", "random")),
                 key=_ckpt_key)
    return fixed + ppo


def _modes_present(df):
    return [m for m in MODES if m in df["mode"].unique()]


def _classes_present(df):
    return [c for c in CLASSES if c in df["cls"].unique()]


def _closest_headroom(df, wanted):
    avail = sorted(df["headroom"].unique())
    h = min(avail, key=lambda x: abs(x - wanted))
    if abs(h - wanted) > 1e-6:
        print(f"  headroom {wanted} not in results; using {h}")
    return h


#  fig 0: traffic profile (environment slide) 

def fig0_traffic_profile(out_path):
    from network_simulator import DEFAULT_TRAFFIC_CLASSES as classes
    cycle_ms = 101.7 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=DOUBLE_COL,
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    for i, c in enumerate(classes):
        if c.phase_profile:
            edges = np.linspace(0, cycle_ms, len(c.phase_profile) + 1)
            ax1.stairs(c.phase_profile, edges, label=c.name, color=f"C{i}", lw=1.4)
        else:
            ax1.hlines(1.0, 0, cycle_ms, color=f"C{i}", ls="--", lw=1.2,
                       label=f"{c.name} (flat Poisson)")
    ax1.set_xlabel("Time within polling cycle (ms)")
    ax1.set_ylabel("Arrival rate / mean rate")
    ax1.set_title("Within-cycle load profile")
    ax1.grid(alpha=0.3)
    ax1.legend()

    modes = ["moderate", "severe", "stress"]
    x = np.arange(len(modes))
    w = 0.8 / len(classes)
    for i, c in enumerate(classes):
        vals = [c.burst_multiplier_by_mode.get(m, c.burst_multiplier) for m in modes]
        ax2.bar(x + i * w - 0.4 + w / 2, vals, w, label=c.name, color=f"C{i}")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes)
    ax2.set_ylabel("Surge multiplier (log)")
    ax2.set_title("Burst intensity by mode")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


#  fig 1: training curves from progress.csv 

def fig1_training_curves(log_dir, out_path, smooth=5):
    csv = Path(log_dir) / "progress.csv"
    if not csv.exists():
        print(f"  fig1: {csv} not found (re-run training with the updated "
              f"train_ppo.py); skipping")
        return
    d = pd.read_csv(csv)
    if "time/total_timesteps" not in d.columns:
        print("  fig1: progress.csv has no time/total_timesteps; skipping")
        return
    x = d["time/total_timesteps"]

    def roll(s):
        return s.rolling(smooth, min_periods=1).mean()

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL[0], DOUBLE_COL[1] * 1.7))
    ax = axes[0, 0]
    if "rollout/ep_rew_mean" in d.columns:
        y = d["rollout/ep_rew_mean"].dropna()
        ax.plot(x[y.index], y, lw=1.2)
    ax.set_title("Episodic reward (10k steps/episode)")

    for ax, metric, title in [
        (axes[0, 1], "delivered_pct", "Delivered (%)"),
        (axes[1, 0], "deadline_viol_pct", "Deadline violations (%)"),
        (axes[1, 1], "loss_pct", "Queue-overflow loss (%)"),
    ]:
        for i, n in enumerate(CLASSES):
            col = f"iiot/{n}_{metric}"
            if col in d.columns:
                ax.plot(x, roll(d[col]), lw=1.2, label=n, color=f"C{i}")
        ax.set_title(title)
        ax.legend()
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
        ax.set_xlabel("Training timesteps")
    fig.suptitle(f"Training progress (per-class curves: rolling mean of {smooth} rollouts, "
                 f"mixed burst modes/headrooms)", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


#  fig 2 / 3: grouped bars 

def _grouped_bars(df, metric, ylabel, title, out_path, headroom,
                  ylim=None, legend_loc="best", sharey=True):
    classes, modes, policies = _classes_present(df), _modes_present(df), _policy_order(df)
    h = _closest_headroom(df, headroom)
    sub = df[np.isclose(df["headroom"], h)]
    fig, axes = plt.subplots(1, len(classes), figsize=DOUBLE_COL, sharey=sharey, squeeze=False)
    axes = axes[0]
    width = 0.8 / max(len(policies), 1)
    x = np.arange(len(modes))
    for ax, cls in zip(axes, classes):
        agg = (sub[sub["cls"] == cls].groupby(["policy", "mode"])[metric]
               .agg(["mean", "std"]).reset_index())
        for i, pol in enumerate(policies):
            p = agg[agg["policy"] == pol].set_index("mode").reindex(modes)
            ax.bar(x + i * width - 0.4 + width / 2, p["mean"], width,
                   yerr=p["std"].fillna(0), capsize=2, label=pol)
        ax.set_xticks(x)
        ax.set_xticklabels(modes)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(cls)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(loc=legend_loc, ncol=2, framealpha=0.9)
    fig.suptitle(f"{title} (headroom {h:g}, mean ± std over seeds)", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)


def fig2_delivery_by_mode(df, out_path, headroom=1.2):
    _grouped_bars(df, "delivered_pct", "Delivered (%)", "Per-class delivery by burst mode",
                  out_path, headroom, ylim=(0, 105), legend_loc="lower right")


def fig3_deadline_viol_by_mode(df, out_path, headroom=1.2):
    _grouped_bars(df, "late_pct", "Deadline violations (%)",
                  "Per-class deadline violations by burst mode",
                  out_path, headroom, legend_loc="upper left", sharey=False)


#  fig 4: headroom sensitivity 

def fig4_headroom_sweep(df, out_path, cls="control", metric="late_pct"):
    modes, policies = _modes_present(df), _policy_order(df)
    sub = df[df["cls"] == cls]
    fig, axes = plt.subplots(1, len(modes), figsize=DOUBLE_COL, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, mode in zip(axes, modes):
        agg = (sub[sub["mode"] == mode].groupby(["policy", "headroom"])[metric]
               .agg(["mean", "std"]).reset_index())
        for pol in policies:
            p = agg[agg["policy"] == pol].sort_values("headroom")
            ax.errorbar(p["headroom"], p["mean"], yerr=p["std"].fillna(0),
                        marker="o", capsize=2, label=pol)
        ax.set_title(mode)
        ax.set_xlabel("Headroom (x mean load)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"{cls} {metric}")
    axes[-1].legend()
    fig.suptitle(f"{cls}: {metric} vs link capacity", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)


#  fig 5: allocation over time 

def fig5_allocation_ts(series, out_path, mode="severe", headroom=1.2,
                       seed=0, policies=None, t_window_ms=200.0):
    """Stacked area of allocation shares for the first t_window_ms of a run."""
    policies = policies or ["static", "final"]
    available = [p for p in policies if (p, mode, headroom, seed) in series]
    if not available:
        print(f"  fig5: no matching series for mode={mode} headroom={headroom} "
              f"seed={seed}; skipping")
        return
    fig, axes = plt.subplots(len(available), 1,
                             figsize=(DOUBLE_COL[0], 2.4 * len(available)),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, pol in zip(axes, available):
        d = series[(pol, mode, headroom, seed)]
        t_ms = d["sim_time"] * 1000.0
        mask = t_ms <= t_window_ms
        names = [str(x) for x in d["class_names"]]
        ax.stackplot(t_ms[mask], d["shares"][mask].T, labels=names, alpha=0.8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Share")
        ax.set_title(pol)
    axes[-1].set_xlabel("Simulated time (ms)")
    axes[0].legend(loc="upper right", ncol=3)
    fig.suptitle(f"Allocation shares — {mode} mode, headroom={headroom}", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)


#  fig 6: Pareto (control vs background delivery) 

def fig6_pareto(df, out_path, mode="severe"):
    sub = df[df["mode"] == mode]
    cols = ["policy", "headroom", "seed", "delivered_pct"]
    ctrl = sub[sub["cls"] == "control"][cols].rename(columns={"delivered_pct": "control"})
    bg = sub[sub["cls"] == "background"][cols].rename(columns={"delivered_pct": "background"})
    m = ctrl.merge(bg, on=["policy", "headroom", "seed"])
    if m.empty:
        print(f"  fig6: no data for mode={mode}; skipping")
        return
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    markers = ["o", "s", "^", "D", "v", "P", "*"]
    for i, pol in enumerate(_policy_order(m)):
        p = m[m["policy"] == pol]
        ax.scatter(p["control"], p["background"], marker=markers[i % len(markers)],
                   s=45, alpha=0.8, label=pol)
    ax.set_xlabel("Control delivered (%)")
    ax.set_ylabel("Background delivered (%)")
    ax.set_title(f"Protection vs. fairness — {mode}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(out_path)
    plt.close(fig)


#  fig 7: learning progress across checkpoints 

def fig7_checkpoint_progress(df, out_path, headroom=1.2, cls="control"):
    ppo = [p for p in _policy_order(df) if p not in ("static", "random")]
    if len(ppo) < 2:
        print("  fig7: need >= 2 PPO checkpoints (e.g. round0,round3,final); skipping")
        return
    h = _closest_headroom(df, headroom)
    sub = df[(df["cls"] == cls) & np.isclose(df["headroom"], h)]
    modes = _modes_present(df)
    fig, axes = plt.subplots(1, 2, figsize=DOUBLE_COL)
    for ax, metric, ylab in zip(axes, ["late_pct", "delivered_pct"],
                                [f"{cls} deadline violations (%)", f"{cls} delivered (%)"]):
        for k, mode in enumerate(modes):
            m = sub[sub["mode"] == mode].groupby("policy")[metric].mean()
            ax.plot(range(len(ppo)), [m.get(p, np.nan) for p in ppo],
                    marker="o", color=f"C{k}", label=mode)
            if "static" in m:
                ax.axhline(m["static"], color=f"C{k}", ls="--", lw=0.9)
        ax.set_xticks(range(len(ppo)))
        ax.set_xticklabels(ppo)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
    axes[0].legend(title="mode (dashed = static)")
    fig.suptitle(f"Learning progress vs static baseline (headroom {h:g})", y=1.02)
    fig.savefig(out_path)
    plt.close(fig)


#  fig 8: queue build-up during bursts 

def fig8_burst_response(series, out_path, mode="severe", headroom=1.2, seed=0,
                        policies=None, smooth_ms=50):
    policies = policies or ["static", "final"]
    avail = [p for p in policies if (p, mode, headroom, seed) in series]
    if not avail:
        print(f"  fig8: no matching series for mode={mode} headroom={headroom} "
              f"seed={seed}; skipping")
        return
    first = series[(avail[0], mode, headroom, seed)]
    names = [str(x) for x in first["class_names"]]
    fig, axes = plt.subplots(len(names), 1, sharex=True,
                             figsize=(DOUBLE_COL[0], 1.9 * len(names) + 0.6), squeeze=False)
    axes = axes[:, 0]
    for ci, name in enumerate(names):
        for pol in avail:
            d = series[(pol, mode, headroom, seed)]
            q = pd.Series(d["queue"][:, ci]).rolling(smooth_ms, min_periods=1).mean()
            axes[ci].plot(d["sim_time"], q, lw=1.0, label=pol)
        axes[ci].set_ylabel(f"{name}\nqueue (pkts)")
        axes[ci].grid(alpha=0.3)
    axes[0].legend(ncol=len(avail), loc="upper right")
    axes[-1].set_xlabel("Simulated time (s)")
    fig.suptitle(f"Queue length through surges — {mode}, headroom {headroom}, seed {seed}", y=1.0)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


#  summary table 

def write_summary_csv(df, out_path):
    """Per (policy, mode, headroom, cls): mean/std over seeds."""
    agg = df.groupby(["policy", "mode", "headroom", "cls"]).agg(
        delivered_pct_mean=("delivered_pct", "mean"),
        delivered_pct_std=("delivered_pct", "std"),
        late_pct_mean=("late_pct", "mean"),
        late_pct_std=("late_pct", "std"),
        lost_pct_mean=("lost_pct", "mean"),
        lost_pct_std=("lost_pct", "std"),
        reward_sum_mean=("reward_sum", "mean"),
        n_seeds=("seed", "nunique"),
    ).reset_index()
    agg.to_csv(out_path, index=False, float_format="%.3f")


#  main 

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="./results")
    p.add_argument("--out", default="./figures")
    p.add_argument("--log-dir", default="./ppo_models/model_A/logs",
                   help="folder containing progress.csv (for fig1)")
    p.add_argument("--formats", default="pdf,png")
    p.add_argument("--fig", default="0,1,2,3,4,5,6,7,8",
                   help="which figures to produce (comma-separated indices)")
    p.add_argument("--style", choices=["paper", "slides"], default="paper")
    p.add_argument("--policies", default="",
                   help="restrict figs 2,3,4,6 to these policies, e.g. static,random,final "
                        "(fig 7 always uses all PPO checkpoints)")
    p.add_argument("--bar-headroom", type=float, default=1.2,
                   help="headroom used in figs 2, 3 and 7 (tightest = hardest)")
    p.add_argument("--ts-mode", default="severe", help="mode for figs 5, 6, 8")
    p.add_argument("--ts-headroom", type=float, default=1.2)
    p.add_argument("--ts-seed", type=int, default=0)
    p.add_argument("--ts-policies", default="static,final", help="policies for figs 5 and 8")
    args = p.parse_args()

    _apply_style(args.style)
    os.makedirs(args.out, exist_ok=True)
    formats = [s.strip() for s in args.formats.split(",")]
    which = {int(x) for x in args.fig.split(",")}

    def emit(name, fn, *a, **kw):
        for fmt in formats:
            fn(*a, os.path.join(args.out, f"{name}.{fmt}"), **kw)

    if 0 in which:
        emit("fig0_traffic_profile", fig0_traffic_profile)
    if 1 in which:
        emit("fig1_training_curves", fig1_training_curves, args.log_dir)

    if which & {2, 3, 4, 5, 6, 7, 8}:
        df_all, series = load_all(args.results)
        if df_all.empty:
            print(f"No usable .npz files in {args.results}/. Run evaluate_models.py first.")
            return
        print(f"Loaded {len(df_all)} per-class rows from {len(series)} files")
        print(f"Policies: {_policy_order(df_all)}")
        print(f"Modes:    {sorted(df_all['mode'].unique())}")
        print(f"Headrooms:{sorted(df_all['headroom'].unique())}")

        df = df_all
        if args.policies:
            keep = {s.strip() for s in args.policies.split(",")}
            df = df_all[df_all["policy"].isin(keep)]
        ts_pols = [s.strip() for s in args.ts_policies.split(",")]

        if 2 in which:
            emit("fig2_delivery_by_mode", fig2_delivery_by_mode, df, headroom=args.bar_headroom)
        if 3 in which:
            emit("fig3_deadline_viol_by_mode", fig3_deadline_viol_by_mode, df,
                 headroom=args.bar_headroom)
        if 4 in which:
            emit("fig4_headroom_sweep", fig4_headroom_sweep, df)
        if 5 in which:
            emit("fig5_allocation_ts", fig5_allocation_ts, series, mode=args.ts_mode,
                 headroom=args.ts_headroom, seed=args.ts_seed, policies=ts_pols)
        if 6 in which:
            emit("fig6_pareto", fig6_pareto, df, mode=args.ts_mode)
        if 7 in which:
            emit("fig7_checkpoint_progress", fig7_checkpoint_progress, df_all,
                 headroom=args.bar_headroom)
        if 8 in which:
            emit("fig8_burst_response", fig8_burst_response, series, mode=args.ts_mode,
                 headroom=args.ts_headroom, seed=args.ts_seed, policies=ts_pols)
        write_summary_csv(df_all, os.path.join(args.out, "table_summary.csv"))

    print(f"Done. Output in {args.out}/")


if __name__ == "__main__":
    main()