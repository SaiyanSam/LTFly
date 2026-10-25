#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path.home() / "IsaacLab/logs/rsl_rl/quadcopter_direct"
REB = ROOT / "rebuttal"
OUT = Path.home() / "IsaacLab/rebuttal"

ORIGINAL = {
    ("Direct", 0): "2026-06-11_16-47-07",
    ("Visual", 0): "2026-06-11_17-09-44",
    ("Dynamics", 0): "2026-06-11_17-37-24",
    ("Joint", 0): "2026-06-11_17-59-53",

    ("Direct", 1): "2026-06-11_18-23-01",
    ("Visual", 1): "2026-06-11_18-45-30",
    ("Dynamics", 1): "2026-06-11_19-08-09",
    ("Joint", 1): "2026-06-11_19-30-56",

    ("Direct", 2): "2026-06-11_19-53-44",
    ("Visual", 2): "2026-06-11_20-24-58",
    ("Dynamics", 2): "2026-06-11_20-53-15",
    ("Joint", 2): "2026-06-11_21-19-24",

    ("Direct", 3): "2026-06-11_21-42-21",
    ("Visual", 3): "2026-06-11_22-05-11",
    ("Dynamics", 3): "2026-06-11_22-28-19",
    ("Joint", 3): "2026-06-11_22-56-01",

    ("Direct", 4): "2026-06-11_23-19-19",
    ("Visual", 4): "2026-06-11_23-41-41",
    ("Dynamics", 4): "2026-06-12_00-04-28",
    ("Joint", 4): "2026-06-12_00-26-57",
}

CONT_PATTERNS = {
    "Direct": "*rebuttal600_direct_seed{seed}_from300",
    "Visual": "*rebuttal600_visual_seed{seed}_from300",
    "Dynamics": "*rebuttal600_dynamics_seed{seed}_from300",
    "Joint": "*rebuttal600_joint_seed{seed}_from300",
}

TAGS = {
    "reward": "Train/mean_reward",
    "episode_length": "Train/mean_episode_length",
    "center_error": "Curriculum/episode_center_error",
    "depth_error": "Curriculum/episode_depth_error",
    "visible_rate": "Curriculum/episode_visible_rate",
    "success_rate": "Curriculum/episode_success_rate",
}

METHODS = ["Direct", "Visual", "Dynamics", "Joint"]


def load_scalars(run_dir, tag):
    ea = EventAccumulator(str(run_dir))
    ea.Reload()

    if tag not in ea.Tags().get("scalars", []):
        raise RuntimeError(f"Missing {tag} in {run_dir}")

    vals = ea.Scalars(tag)
    return [(v.step, float(v.value)) for v in vals]


rows = []

for method in METHODS:
    for seed in range(5):

        original_dir = ROOT / ORIGINAL[(method, seed)]

        matches = sorted(
            REB.glob(CONT_PATTERNS[method].format(seed=seed))
        )

        if len(matches) != 1:
            raise RuntimeError(
                f"{method} seed {seed}: expected one continuation, got {matches}"
            )

        continuation_dir = matches[0]

        for metric, tag in TAGS.items():

            # Original training: use chronological scalar index as PPO iteration.
            # TensorBoard `step` is an environment-step counter, not PPO iteration.
            orig = load_scalars(original_dir, tag)

            for idx, (_, value) in enumerate(orig, start=1):
                rows.append({
                    "method": method,
                    "seed": seed,
                    "metric": metric,
                    "global_iteration": idx,
                    "value": value,
                    "phase": "original",
                })

            # Continuation represents PPO iterations 301 -> 600.
            cont = load_scalars(continuation_dir, tag)

            for idx, (_, value) in enumerate(cont, start=301):
                rows.append({
                    "method": method,
                    "seed": seed,
                    "metric": metric,
                    "global_iteration": idx,
                    "value": value,
                    "phase": "continuation",
                })


df = pd.DataFrame(rows)

raw_path = OUT / "convergence_all_points.csv"
df.to_csv(raw_path, index=False)


# ------------------------------------------------------------
# Window comparison
# ------------------------------------------------------------

windows = {
    "251_300": (251, 300),
    "551_600": (551, 600),
}

window_rows = []

for method in METHODS:
    for seed in range(5):
        for metric in TAGS:

            sub = df[
                (df.method == method)
                & (df.seed == seed)
                & (df.metric == metric)
            ]

            row = {
                "method": method,
                "seed": seed,
                "metric": metric,
            }

            for name, (lo, hi) in windows.items():

                vals = sub[
                    (sub.global_iteration >= lo)
                    & (sub.global_iteration <= hi)
                ].value

                row[name] = vals.mean()
                row[name + "_n"] = len(vals)

            row["change"] = row["551_600"] - row["251_300"]

            window_rows.append(row)


window_df = pd.DataFrame(window_rows)

window_raw_path = OUT / "convergence_window_raw.csv"
window_df.to_csv(window_raw_path, index=False)


summary = (
    window_df
    .groupby(["method", "metric"])[
        ["251_300", "551_600", "change"]
    ]
    .agg(["mean", "std"])
)

summary_path = OUT / "convergence_window_summary.csv"
summary.to_csv(summary_path)


# ------------------------------------------------------------
# Slope over final 100 iterations
# ------------------------------------------------------------

slope_rows = []

for method in METHODS:
    for seed in range(5):
        for metric in TAGS:

            sub = df[
                (df.method == method)
                & (df.seed == seed)
                & (df.metric == metric)
                & (df.global_iteration >= 501)
                & (df.global_iteration <= 600)
            ].sort_values("global_iteration")

            if len(sub) < 2:
                slope = np.nan
            else:
                x = sub.global_iteration.to_numpy(dtype=float)
                y = sub.value.to_numpy(dtype=float)
                slope = np.polyfit(x, y, 1)[0]

            slope_rows.append({
                "method": method,
                "seed": seed,
                "metric": metric,
                "slope_501_600": slope,
                "n": len(sub),
            })


slope_df = pd.DataFrame(slope_rows)

slope_path = OUT / "convergence_last100_slopes.csv"
slope_df.to_csv(slope_path, index=False)

slope_summary = (
    slope_df
    .groupby(["method", "metric"])["slope_501_600"]
    .agg(["mean", "std"])
)

slope_summary_path = OUT / "convergence_last100_slope_summary.csv"
slope_summary.to_csv(slope_summary_path)


# ------------------------------------------------------------
# Print useful summaries
# ------------------------------------------------------------

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 220)

print("\n====================================================")
print("WINDOW COMPARISON: 251-300 vs 551-600")
print("====================================================\n")

print(summary)

print("\n====================================================")
print("FINAL-100 ITERATION SLOPES: 501-600")
print("====================================================\n")

print(slope_summary)

print("\nSaved:")
print(raw_path)
print(window_raw_path)
print(summary_path)
print(slope_path)
print(slope_summary_path)
