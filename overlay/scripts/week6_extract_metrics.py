from pathlib import Path
import csv
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path.home() / "IsaacLab/logs/rsl_rl/quadcopter_direct"
MAPPING = ROOT / "week6_run_mapping.csv"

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

def final_scalar(run_dir, tag):
    event_files = list(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        return None

    ea = EventAccumulator(str(run_dir))
    ea.Reload()

    if tag not in ea.Tags().get("scalars", []):
        return None

    values = ea.Scalars(tag)
    if not values:
        return None

    return values[-1].value

rows = []
with MAPPING.open() as f:
    reader = csv.DictReader(f)
    for r in reader:
        run_dir = Path(r["path"])
        row = {
            "method": r["method"],
            "seed": int(r["seed"]),
            "run": r["run"],
        }

        for key, tag in TAGS.items():
            row[key] = final_scalar(run_dir, tag)

        rows.append(row)

df = pd.DataFrame(rows)
raw_out = ROOT / "week6_raw_metrics.csv"
df.to_csv(raw_out, index=False)

summary = (
    df.groupby("method")
    .agg({
        "reward": ["mean", "std"],
        "episode_length": ["mean", "std"],
        "center_error": ["mean", "std"],
        "depth_error": ["mean", "std"],
        "visible_rate": ["mean", "std"],
        "success_rate": ["mean", "std"],
        "died": ["mean", "std"],
        "timeout": ["mean", "std"],
    })
)

summary_out = ROOT / "week6_summary_metrics.csv"
summary.to_csv(summary_out)

print("\nSaved raw metrics:")
print(raw_out)

print("\nSaved summary metrics:")
print(summary_out)

print("\nRaw metrics:")
print(df.to_string(index=False))

print("\nSummary:")
print(summary)
