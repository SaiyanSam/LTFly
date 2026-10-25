from pathlib import Path
import re
import pandas as pd

LOG_DIR = Path.home() / "IsaacLab/logs/rsl_rl/quadcopter_direct/harder_eval_model300_evaluate"
OUT_DIR = LOG_DIR

metrics = {
    "reward": r"Mean reward\s*:\s*([-+]?\d*\.\d+|\d+)",
    "episode_length": r"Mean episode length\s*:\s*([-+]?\d*\.\d+|\d+)",
    "center_error": r"Mean center error\s*:\s*([-+]?\d*\.\d+|\d+)",
    "depth_error": r"Mean depth error\s*:\s*([-+]?\d*\.\d+|\d+)",
    "visible_rate": r"Mean visible rate\s*:\s*([-+]?\d*\.\d+|\d+)",
    "success_rate": r"Mean success rate\s*:\s*([-+]?\d*\.\d+|\d+)",
    "died": r"Died count\s*:\s*(\d+)",
    "timeout": r"Timeout count\s*:\s*(\d+)",
}

rows = []

for log in sorted(LOG_DIR.glob("*.log")):
    name = log.stem  # Direct_seed0
    method, seed_str = name.split("_seed")
    seed = int(seed_str)

    txt = log.read_text(errors="ignore")

    row = {
        "method": method,
        "seed": seed,
        "log": str(log),
    }

    for key, pattern in metrics.items():
        match = re.search(pattern, txt)
        row[key] = float(match.group(1)) if match else None

    rows.append(row)

raw = pd.DataFrame(rows)
raw = raw.sort_values(["method", "seed"]).reset_index(drop=True)

summary = raw.groupby("method")[
    ["reward", "episode_length", "center_error", "depth_error", "visible_rate", "success_rate", "died", "timeout"]
].agg(["mean", "std"])

raw_path = OUT_DIR / "harder_raw_metrics.csv"
summary_path = OUT_DIR / "harder_summary_metrics.csv"

raw.to_csv(raw_path, index=False)
summary.to_csv(summary_path)

print("Saved:", raw_path)
print("Saved:", summary_path)
print()
print(raw)
print()
print(summary)
