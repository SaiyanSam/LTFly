from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path.home() / "IsaacLab"

CSV = (
    ROOT
    / "rebuttal"
    / "learned_perception"
    / "full_comparison"
    / "perception_raw_results.csv"
)

OUT = CSV.parent / "perception_paired_stats.csv"

df = pd.read_csv(CSV)

oracle = (
    df[df.source == "oracle"]
    .set_index("seed")
    .sort_index()
)

yolo = (
    df[df.source == "yolo"]
    .set_index("seed")
    .sort_index()
)

metrics = [
    "reward",
    "episode_length",
    "center_error",
    "depth_error",
    "visible_rate",
    "success_rate",
    "died",
]

rows = []

print("==============================================================")
print("PAIRED ORACLE vs YOLO — FIVE TRAINING SEEDS")
print("delta = YOLO - ORACLE")
print("==============================================================")

for metric in metrics:

    x = oracle[metric].to_numpy(dtype=float)
    y = yolo[metric].to_numpy(dtype=float)

    d = y - x
    n = len(d)

    mean_delta = d.mean()
    sd_delta = d.std(ddof=1)
    se_delta = sd_delta / np.sqrt(n)

    tcrit = stats.t.ppf(0.975, df=n - 1)

    ci_low = mean_delta - tcrit * se_delta
    ci_high = mean_delta + tcrit * se_delta

    t_stat, p_t = stats.ttest_rel(y, x)

    try:
        w_stat, p_w = stats.wilcoxon(y, x)
    except ValueError:
        w_stat, p_w = np.nan, np.nan

    dz = (
        mean_delta / sd_delta
        if sd_delta > 0
        else np.nan
    )

    rows.append(
        {
            "metric": metric,
            "oracle_mean": x.mean(),
            "yolo_mean": y.mean(),
            "mean_delta_yolo_minus_oracle": mean_delta,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "paired_t_p": p_t,
            "wilcoxon_p": p_w,
            "cohen_dz": dz,
        }
    )

    print()
    print(metric)
    print(f"  Oracle mean : {x.mean():.6f}")
    print(f"  YOLO mean   : {y.mean():.6f}")
    print(f"  Delta       : {mean_delta:+.6f}")
    print(
        f"  95% CI      : "
        f"[{ci_low:+.6f}, {ci_high:+.6f}]"
    )
    print(f"  paired t p  : {p_t:.6f}")
    print(f"  Wilcoxon p  : {p_w:.6f}")
    print(f"  Cohen dz    : {dz:+.4f}")

out_df = pd.DataFrame(rows)
out_df.to_csv(OUT, index=False)

print()
print("Saved:", OUT)
