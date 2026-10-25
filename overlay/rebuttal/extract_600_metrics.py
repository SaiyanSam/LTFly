#!/usr/bin/env python3

from pathlib import Path
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path.home() / "IsaacLab/logs/rsl_rl/quadcopter_direct"
REB = ROOT / "rebuttal"

TAGS = {
    "reward": "Train/mean_reward",
    "episode_length": "Train/mean_episode_length",
    "center_error": "Curriculum/episode_center_error",
    "depth_error": "Curriculum/episode_depth_error",
    "visible_rate": "Curriculum/episode_visible_rate",
    "success_rate": "Curriculum/episode_success_rate",
    "died": "Episode_Termination/died",
    "timeout": "Episode_Termination/time_out",
}

METHODS = ["direct", "visual", "dynamics", "joint"]


def final_scalar(run_dir: Path, tag: str):
    event_files = list(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        raise RuntimeError(f"No TensorBoard event file in {run_dir}")

    ea = EventAccumulator(str(run_dir))
    ea.Reload()

    scalar_tags = ea.Tags().get("scalars", [])
    if tag not in scalar_tags:
        raise RuntimeError(f"Missing tag '{tag}' in {run_dir}")

    values = ea.Scalars(tag)
    if not values:
        raise RuntimeError(f"No scalar values for '{tag}' in {run_dir}")

    return values[-1].value


rows = []

for method in METHODS:
    for seed in range(5):

        pattern = f"*rebuttal600_{method}_seed{seed}_from300"
        matches = sorted(REB.glob(pattern))

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one run for {method} seed {seed}, "
                f"found {len(matches)}: {matches}"
            )

        run_dir = matches[0]

        ckpt = run_dir / "model_600.pt"
        if not ckpt.exists():
            raise RuntimeError(f"Missing model_600.pt: {ckpt}")

        row = {
            "method": method.capitalize(),
            "seed": seed,
            "run": run_dir.name,
        }

        for key, tag in TAGS.items():
            row[key] = final_scalar(run_dir, tag)

        rows.append(row)

df = pd.DataFrame(rows)

raw_out = Path.home() / "IsaacLab/rebuttal/model600_raw_metrics.csv"
summary_out = Path.home() / "IsaacLab/rebuttal/model600_summary_metrics.csv"

df.to_csv(raw_out, index=False)

metrics = list(TAGS.keys())

summary = (
    df.groupby("method")[metrics]
    .agg(["mean", "std"])
)

summary.to_csv(summary_out)

print("\n=== MODEL-600 RAW METRICS ===")
print(df.to_string(index=False))

print("\n=== MODEL-600 FIVE-SEED SUMMARY ===")
print(summary)

print("\nSaved:")
print(raw_out)
print(summary_out)
