'''
Usage:
  python scripts/plot_three_training_curves_800.py   
  --direct_run logs/rsl_rl/quadcopter_direct/Week4/2026-06-10_13-47-16   
  --fixed_curriculum_run logs/rsl_rl/quadcopter_direct/Week4/2026-06-11_10-25-30   
  --manual_runs     logs/rsl_rl/quadcopter_direct/Week4/2026-05-19_15-38-37     logs/rsl_rl/quadcopter_direct/Week4/2026-05-19_16-06-26     logs/rsl_rl/quadcopter_direct/Week4/2026-05-19_16-19-35     logs/rsl_rl/quadcopter_direct/Week4/2026-05-20_11-57-58   
  --out_dir outputs/week5_training_curves_800_three_way   
  --smooth 10   
  --max_iters 800
'''


#!/usr/bin/env python3

from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


METRIC_CANDIDATES = {
    "reward": ["Train/mean_reward", "mean_reward"],
    "episode_length": ["Train/mean_episode_length", "mean_episode_length"],
    "success_rate": ["Curriculum/episode_success_rate"],
    "visible_rate": ["Curriculum/episode_visible_rate"],
    "center_error": ["Curriculum/episode_center_error"],
    "depth_error": ["Curriculum/episode_depth_error"],
}


def load_all_tb_scalars(run_dir: Path) -> pd.DataFrame:
    event_files = sorted(run_dir.rglob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event files found in {run_dir}")

    metric_values = {k: [] for k in METRIC_CANDIDATES}

    for event_file in event_files:
        ea = EventAccumulator(str(event_file))
        ea.Reload()
        tags = ea.Tags().get("scalars", [])

        for metric, candidates in METRIC_CANDIDATES.items():
            tag = next((c for c in candidates if c in tags), None)
            if tag is None:
                continue
            metric_values[metric].extend([e.value for e in ea.Scalars(tag)])

    max_len = max(len(v) for v in metric_values.values() if len(v) > 0)
    df = pd.DataFrame({"iteration": range(max_len)})

    for metric, vals in metric_values.items():
        if len(vals) == 0:
            print(f"[WARN] No values found for {metric} in {run_dir}")
            continue
        df[metric] = pd.Series(vals[:max_len])

    return df


def concat_runs(run_dirs, max_total_iters=None):
    parts = []
    offset = 0

    for run_dir in run_dirs:
        df = load_all_tb_scalars(Path(run_dir)).copy()
        df["iteration"] = range(offset, offset + len(df))
        parts.append(df)
        offset += len(df)

    out = pd.concat(parts, ignore_index=True)

    if max_total_iters is not None:
        out = out[out["iteration"] < max_total_iters].copy()

    return out.reset_index(drop=True)


def smooth(s, window):
    return s.rolling(window=window, min_periods=1).mean() if window > 1 else s


def plot_metric(direct_df, fixed_df, manual_df, metric, out_dir, smooth_window):
    plt.figure(figsize=(10, 5))

    if metric in direct_df.columns:
        plt.plot(
            direct_df["iteration"],
            smooth(direct_df[metric], smooth_window),
            label="Direct PPO",
            linewidth=2,
        )

    if metric in fixed_df.columns:
        plt.plot(
            fixed_df["iteration"],
            smooth(fixed_df[metric], smooth_window),
            label="Fixed Curriculum PPO",
            linewidth=2,
        )

    if metric in manual_df.columns:
        plt.plot(
            manual_df["iteration"],
            smooth(manual_df[metric], smooth_window),
            label="Staged Curriculum + FT",
            linewidth=2,
        )

    # Fixed curriculum boundaries
    for x, label in [(100, "Fixed Stage II"), (350, "Fixed Stage III")]:
        plt.axvline(x=x, linestyle="--", linewidth=1, alpha=0.35)
        plt.text(x - 6, plt.ylim()[1] * 0.95, label, rotation=90, va="top", ha="right", fontsize=8)

    # Manual staged boundaries from old staged runs:
    # approximate: Stage-I 100, Stage-II +200, Stage-III +300, Robust-FT +200
    for x, label in [(100, "Manual Stage II"), (300, "Manual Stage III"), (600, "Robust FT")]:
        plt.axvline(x=x, linestyle=":", linewidth=1, alpha=0.45)
        plt.text(x + 6, plt.ylim()[1] * 0.80, label, rotation=90, va="top", ha="left", fontsize=8)

    plt.xlabel("Training iteration")
    plt.ylabel(metric.replace("_", " ").title())
    
    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=False,
        fontsize=11,
        handlelength=2.0,
        columnspacing=1.5,
    )
    
    plt.title(
        f"{metric.replace('_', ' ').title()} during 800-iteration training",
        fontsize=15,
        pad=10,
    )
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout(rect=[0, 0.02, 1, 1])

    path = out_dir / f"{metric}_three_way_training_curve.png"
    plt.savefig(path, dpi=300)
    print("Saved:", path)
    plt.close()


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--direct_run", required=True)
    p.add_argument("--fixed_curriculum_run", required=True)
    p.add_argument("--manual_runs", nargs="+", required=True)
    p.add_argument("--out_dir", default="outputs/week5_training_curves_800_three_way")
    p.add_argument("--smooth", type=int, default=10)
    p.add_argument("--max_iters", type=int, default=800)

    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    direct_df = load_all_tb_scalars(Path(args.direct_run))
    fixed_df = load_all_tb_scalars(Path(args.fixed_curriculum_run))
    manual_df = concat_runs(args.manual_runs, max_total_iters=args.max_iters)

    direct_df = direct_df[direct_df["iteration"] < args.max_iters].copy()
    fixed_df = fixed_df[fixed_df["iteration"] < args.max_iters].copy()

    direct_df.to_csv(out_dir / "direct_hard_800_full.csv", index=False)
    fixed_df.to_csv(out_dir / "fixed_curriculum_800_full.csv", index=False)
    manual_df.to_csv(out_dir / "manual_staged_robust_ft_800_full.csv", index=False)

    print("Direct rows:", len(direct_df))
    print("Fixed curriculum rows:", len(fixed_df))
    print("Manual staged + FT rows:", len(manual_df))

    for metric in ["reward", "episode_length", "success_rate", "visible_rate", "center_error", "depth_error"]:
        plot_metric(direct_df, fixed_df, manual_df, metric, out_dir, args.smooth)


if __name__ == "__main__":
    main()
