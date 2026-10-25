from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path.home() / "IsaacLab"

LOG_DIR = (
    ROOT
    / "rebuttal"
    / "learned_perception"
    / "full_comparison"
    / "logs"
)

OUT_DIR = (
    ROOT
    / "rebuttal"
    / "learned_perception"
    / "full_comparison"
)

PATTERNS = {
    "completed_episodes": r"Completed episodes\s*:\s*([0-9]+)",
    "total_steps": r"Total simulation steps\s*:\s*([0-9]+)",
    "reward": r"Mean reward\s*:\s*([-+0-9.eE]+)",
    "reward_episode_std": r"Std reward\s*:\s*([-+0-9.eE]+)",
    "episode_length": r"Mean episode length\s*:\s*([-+0-9.eE]+)",
    "episode_length_episode_std": r"Std episode length\s*:\s*([-+0-9.eE]+)",
    "died": r"Died count\s*:\s*([0-9]+)",
    "timeout": r"Timeout count\s*:\s*([0-9]+)",
    "center_error": r"Mean center error\s*:\s*([-+0-9.eE]+)",
    "center_error_episode_std": r"Std center error\s*:\s*([-+0-9.eE]+)",
    "depth_error": r"Mean depth error\s*:\s*([-+0-9.eE]+)",
    "depth_error_episode_std": r"Std depth error\s*:\s*([-+0-9.eE]+)",
    "visible_rate": r"Mean visible rate\s*:\s*([-+0-9.eE]+)",
    "visible_rate_episode_std": r"Std visible rate\s*:\s*([-+0-9.eE]+)",
    "success_rate": r"Mean success rate\s*:\s*([-+0-9.eE]+)",
    "success_rate_episode_std": r"Std success rate\s*:\s*([-+0-9.eE]+)",
    "yolo_detection_rate": r"YOLO direct detection rate\s*:\s*([-+0-9.eE]+)",
    "yolo_mask_uv_distance": r"Mean YOLO-mask UV distance\s*:\s*([-+0-9.eE]+)",
}


def parse_log(path: Path):
    text = path.read_text(errors="replace")

    match = re.match(
        r"seed([0-9]+)_(oracle|yolo)\.log",
        path.name,
    )

    if not match:
        raise RuntimeError(f"Unexpected filename: {path.name}")

    seed = int(match.group(1))
    source = match.group(2)

    row = {
        "seed": seed,
        "source": source,
        "log": str(path),
    }

    for key, pattern in PATTERNS.items():
        matches = re.findall(pattern, text)

        if matches:
            value = matches[-1]

            if key in {
                "completed_episodes",
                "total_steps",
                "died",
                "timeout",
            }:
                row[key] = int(value)
            else:
                row[key] = float(value)
        else:
            row[key] = np.nan

    return row


rows = []

for path in sorted(LOG_DIR.glob("seed*_*.log")):
    rows.append(parse_log(path))

df = pd.DataFrame(rows).sort_values(
    ["seed", "source"]
).reset_index(drop=True)

expected = {
    (seed, source)
    for seed in range(5)
    for source in ["oracle", "yolo"]
}

found = set(zip(df["seed"], df["source"]))

missing = expected - found

if missing:
    raise RuntimeError(f"Missing runs: {sorted(missing)}")

print("==============================================")
print("RAW 10-RUN RESULTS")
print("==============================================")

cols = [
    "seed",
    "source",
    "reward",
    "episode_length",
    "center_error",
    "depth_error",
    "visible_rate",
    "success_rate",
    "died",
    "timeout",
    "yolo_detection_rate",
    "yolo_mask_uv_distance",
]

print(df[cols].to_string(index=False))

raw_path = OUT_DIR / "perception_raw_results.csv"
df.to_csv(raw_path, index=False)

metrics = [
    "reward",
    "episode_length",
    "center_error",
    "depth_error",
    "visible_rate",
    "success_rate",
    "died",
    "timeout",
]

summary_rows = []

for source, sub in df.groupby("source"):
    row = {"source": source}

    for metric in metrics:
        row[f"{metric}_mean"] = sub[metric].mean()
        row[f"{metric}_std"] = sub[metric].std(ddof=1)

    if source == "yolo":
        row["yolo_detection_rate_mean"] = (
            sub["yolo_detection_rate"].mean()
        )
        row["yolo_detection_rate_std"] = (
            sub["yolo_detection_rate"].std(ddof=1)
        )
        row["yolo_mask_uv_distance_mean"] = (
            sub["yolo_mask_uv_distance"].mean()
        )
        row["yolo_mask_uv_distance_std"] = (
            sub["yolo_mask_uv_distance"].std(ddof=1)
        )

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

summary_path = OUT_DIR / "perception_summary_results.csv"
summary.to_csv(summary_path, index=False)

print()
print("==============================================")
print("5-SEED SUMMARY")
print("==============================================")

for _, row in summary.iterrows():
    source = row["source"].upper()

    print()
    print(source)

    for metric in metrics:
        mean = row[f"{metric}_mean"]
        std = row[f"{metric}_std"]

        print(
            f"{metric:18s}: "
            f"{mean:.6f} ± {std:.6f}"
        )

    if row["source"] == "yolo":
        print(
            f"{'YOLO detection':18s}: "
            f"{row['yolo_detection_rate_mean']:.6f} "
            f"± {row['yolo_detection_rate_std']:.6f}"
        )

        print(
            f"{'YOLO-mask UV dist':18s}: "
            f"{row['yolo_mask_uv_distance_mean']:.6f} "
            f"± {row['yolo_mask_uv_distance_std']:.6f}"
        )

print()
print("Saved:")
print(raw_path)
print(summary_path)
