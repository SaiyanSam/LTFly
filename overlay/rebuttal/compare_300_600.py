#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

HOME = Path.home()
ROOT = HOME / "IsaacLab/logs/rsl_rl/quadcopter_direct"
REB = HOME / "IsaacLab/rebuttal"

df300 = pd.read_csv(ROOT / "week6_raw_metrics.csv")
df600 = pd.read_csv(REB / "model600_raw_metrics.csv")

df300["method"] = df300["method"].str.capitalize()
df600["method"] = df600["method"].str.capitalize()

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

order = ["Direct", "Visual", "Dynamics", "Joint"]

rows = []

for method in order:
    a = df300[df300["method"] == method].sort_values("seed")
    b = df600[df600["method"] == method].sort_values("seed")

    if list(a["seed"]) != list(b["seed"]):
        raise RuntimeError(f"Seed mismatch for {method}")

    for metric in metrics:
        mean300 = a[metric].mean()
        std300 = a[metric].std()

        mean600 = b[metric].mean()
        std600 = b[metric].std()

        rows.append({
            "method": method,
            "metric": metric,
            "mean_300": mean300,
            "std_300": std300,
            "mean_600": mean600,
            "std_600": std600,
            "absolute_change": mean600 - mean300,
        })

out = pd.DataFrame(rows)

csv_out = REB / "comparison_300_vs_600.csv"
out.to_csv(csv_out, index=False)

print("\n=== 300 vs 600 ===\n")

for method in order:
    print(f"\n{method}")
    print("-" * len(method))

    sub = out[out["method"] == method]

    for _, r in sub.iterrows():
        print(
            f"{r['metric']:16s} "
            f"300={r['mean_300']:.4f} ± {r['std_300']:.4f}   "
            f"600={r['mean_600']:.4f} ± {r['std_600']:.4f}   "
            f"Δ={r['absolute_change']:+.4f}"
        )

print("\nSaved:", csv_out)
