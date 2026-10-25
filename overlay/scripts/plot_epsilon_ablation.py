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
    "center_error": ["Curriculum/episode_center_error"],
    "depth_error": ["Curriculum/episode_depth_error"],
    "approx_kl": ["Loss/approx_kl", "approx_kl"],
    "clip_fraction": ["Loss/clip_fraction", "clip_fraction"],
    "policy_std": ["Loss/policy_std", "policy_std"],
    "learning_rate": ["Loss/learning_rate", "learning_rate"],
    "action_var": ["Policy/action_var"],
    "action_mean_abs": ["Policy/action_mean_abs"],
}


def load_tb_scalars(run_dir: Path) -> pd.DataFrame:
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
            if tag is not None:
                metric_values[metric].extend([e.value for e in ea.Scalars(tag)])

    max_len = max((len(v) for v in metric_values.values()), default=0)
    if max_len == 0:
        raise RuntimeError(f"No matching scalar tags found in {run_dir}")

    df = pd.DataFrame({"iteration": range(max_len)})

    for metric, vals in metric_values.items():
        if vals:
            df[metric] = pd.Series(vals[:max_len])
        else:
            print(f"[WARN] Missing metric: {metric} in {run_dir}")

    return df


def smooth(series: pd.Series, window: int) -> pd.Series:
    if window <= 1:
        return series
    return series.rolling(window=window, min_periods=1).mean()


def plot_metric(dfs, metric, out_dir: Path, smooth_window: int):
    plt.figure(figsize=(10, 5))

    found = False
    for label, df in dfs.items():
        if metric not in df.columns:
            continue
        found = True
        plt.plot(
            df["iteration"],
            smooth(df[metric], smooth_window),
            linewidth=2,
            label=label,
        )

    if not found:
        plt.close()
        print(f"[SKIP] No data for {metric}")
        return

    plt.xlabel("Training iteration")
    plt.ylabel(metric.replace("_", " ").title())
    plt.title(f"Epsilon Ablation: {metric.replace('_', ' ').title()}")
    plt.grid(True, alpha=0.3)

    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=5,
        frameon=False,
        fontsize=10,
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    out_path = out_dir / f"{metric}_epsilon_ablation.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved:", out_path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--eps005_run", required=True)
    parser.add_argument("--eps010_run", required=True)
    parser.add_argument("--eps020_run", required=True)
    parser.add_argument("--eps030_run", required=True)
    parser.add_argument("--eps040_run", required=True)

    parser.add_argument("--out_dir", default="outputs/epsilon_ablation_seed0")
    parser.add_argument("--smooth", type=int, default=5)
    parser.add_argument("--max_iters", type=int, default=None)

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = {
        "ε=0.05": Path(args.eps005_run),
        "ε=0.10": Path(args.eps010_run),
        "ε=0.20": Path(args.eps020_run),
        "ε=0.30": Path(args.eps030_run),
        "ε=0.40": Path(args.eps040_run),
    }

    dfs = {}

    for label, run_dir in runs.items():
        df = load_tb_scalars(run_dir)

        if args.max_iters is not None:
            df = df[df["iteration"] < args.max_iters].copy()

        dfs[label] = df
        safe_label = label.replace("ε=", "eps_").replace(".", "p")
        df.to_csv(out_dir / f"{safe_label}_scalars.csv", index=False)

        print(label, "rows:", len(df), "| run:", run_dir)

    metrics_to_plot = [
        "reward",
        "episode_length",
        "success_rate",
        "center_error",
        "depth_error",
        "approx_kl",
        "clip_fraction",
        "policy_std",
        "learning_rate",
        "action_var",
        "action_mean_abs",
    ]

    for metric in metrics_to_plot:
        plot_metric(dfs, metric, out_dir, args.smooth)


if __name__ == "__main__":
    main()
