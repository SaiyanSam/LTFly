#!/usr/bin/env python3

from pathlib import Path
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


ROOT = Path.home() / "IsaacLab/logs/rsl_rl/quadcopter_direct"
MAPPING = ROOT / "week6_run_mapping.csv"
OUT_DIR = ROOT / "week6_plots_fixed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

METRIC_CANDIDATES = {
    "reward": ["Train/mean_reward", "mean_reward"],
    "episode_length": ["Train/mean_episode_length", "mean_episode_length"],
    "success_rate": ["Curriculum/episode_success_rate"],
    "visible_rate": ["Curriculum/episode_visible_rate"],
    "center_error": ["Curriculum/episode_center_error"],
    "depth_error": ["Curriculum/episode_depth_error"],
}

METHOD_ORDER = ["Direct", "Visual", "Dynamics", "Joint"]


def load_all_tb_scalars(run_dir: Path) -> pd.DataFrame:
    event_files = sorted(
        run_dir.rglob("events.out.tfevents.*"),
        key=lambda p: p.stat().st_mtime,
    )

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


def smooth(series, window):
    return series.rolling(window=window, min_periods=1).mean()


def plot_metric(all_dfs, metric, smooth_window=10):
    plt.figure(figsize=(10, 5))

    for method in METHOD_ORDER:
        method_dfs = [df for m, df in all_dfs if m == method and metric in df.columns]
        if not method_dfs:
            continue

        min_len = min(len(df) for df in method_dfs)
        curves = []

        for df in method_dfs:
            y = smooth(df[metric].iloc[:min_len], smooth_window).to_numpy()
            curves.append(y)

        curves = np.vstack(curves)
        mean = curves.mean(axis=0)
        std = curves.std(axis=0)
        x = np.arange(min_len)

        plt.plot(x, mean, label=method, linewidth=2)
        plt.fill_between(x, mean - std, mean + std, alpha=0.2)

    plt.xlabel("Training iteration")
    plt.ylabel(metric.replace("_", " ").title())
    plt.title(f"Week 6 Curriculum Comparison: {metric.replace('_', ' ').title()}")
    plt.grid(True, alpha=0.3)
    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        frameon=False,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    out_path = OUT_DIR / f"week6_{metric}_curve.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print("Saved:", out_path)


def main():
    all_dfs = []

    with MAPPING.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            method = row["method"]
            run_dir = Path(row["path"])

            print(f"Loading {method}: {run_dir.name}")
            df = load_all_tb_scalars(run_dir)
            all_dfs.append((method, df))

    for metric in METRIC_CANDIDATES:
        plot_metric(all_dfs, metric, smooth_window=10)


if __name__ == "__main__":
    main()
