'''
Usage:
  python scripts/plot_fixed_curriculum_vs_direct_800.py   
  --curriculum_run /home/saurbh/IsaacLab/logs/rsl_rl/quadcopter_direct/Week4/2026-06-11_10-25-30   
  --direct_run /home/saurbh/IsaacLab/logs/rsl_rl/quadcopter_direct/Week4/2026-06-10_13-47-16   
  --out_dir /home/saurbh/IsaacLab/outputs/week5_training_curves_800   
  --smooth 10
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

            vals = [e.value for e in ea.Scalars(tag)]
            metric_values[metric].extend(vals)

    max_len = max(len(v) for v in metric_values.values())
    df = pd.DataFrame({"iteration": range(max_len)})

    for metric, vals in metric_values.items():
        if len(vals) == 0:
            print(f"[WARN] No values found for {metric}")
            continue
        df[metric] = pd.Series(vals[:max_len])

    return df


def smooth(s, window):
    return s.rolling(window=window, min_periods=1).mean() if window > 1 else s


def plot_metric(curr_df, direct_df, metric, out_dir, smooth_window):
    if metric not in curr_df.columns and metric not in direct_df.columns:
        return

    plt.figure(figsize=(9, 5))

    if metric in curr_df.columns:
        plt.plot(curr_df["iteration"], smooth(curr_df[metric], smooth_window), label="Fixed curriculum PPO", linewidth=2)

    if metric in direct_df.columns:
        plt.plot(direct_df["iteration"], smooth(direct_df[metric], smooth_window), label="Direct hard PPO", linewidth=2)

    for x, label in [(100, "Stage II"), (350, "Stage III")]:
        plt.axvline(x=x, linestyle="--", linewidth=1, alpha=0.6)
        plt.text(x + 5, plt.ylim()[1] * 0.95, label, rotation=90, va="top", fontsize=9)

    plt.xlabel("Training iteration")
    plt.ylabel(metric.replace("_", " ").title())
    plt.title(f"{metric.replace('_', ' ').title()} during 800-iteration training")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    path = out_dir / f"{metric}_fixed_curriculum_vs_direct_800.png"
    plt.savefig(path, dpi=300)
    print("Saved:", path)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--curriculum_run", required=True)
    p.add_argument("--direct_run", required=True)
    p.add_argument("--out_dir", default="outputs/week5_training_curves_800")
    p.add_argument("--smooth", type=int, default=10)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    curr_df = load_all_tb_scalars(Path(args.curriculum_run))
    direct_df = load_all_tb_scalars(Path(args.direct_run))

    curr_df.to_csv(out_dir / "fixed_curriculum_800_full.csv", index=False)
    direct_df.to_csv(out_dir / "direct_hard_800_full.csv", index=False)

    print("Curriculum rows:", len(curr_df))
    print("Direct rows:", len(direct_df))

    for metric in ["reward", "episode_length", "success_rate", "visible_rate", "center_error", "depth_error"]:
        plot_metric(curr_df, direct_df, metric, out_dir, args.smooth)


if __name__ == "__main__":
    main()
