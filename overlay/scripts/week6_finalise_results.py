#!/usr/bin/env python3

from pathlib import Path
import pandas as pd

ROOT = Path.home() / "IsaacLab/logs/rsl_rl/quadcopter_direct"
RAW = ROOT / "week6_raw_metrics.csv"
OUT = ROOT / "week6_final_report"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW)

metrics = [
    "reward",
    "episode_length",
    "center_error",
    "depth_error",
    "visible_rate",
    "success_rate",
]

summary = df.groupby("method")[metrics].agg(["mean", "std"])
summary.to_csv(OUT / "week6_final_summary_mean_std.csv")

# Markdown table
rows = []
for method in ["Direct", "Visual", "Dynamics", "Joint"]:
    sub = df[df["method"] == method]
    row = {"Method": method}
    for m in metrics:
        row[m] = f"{sub[m].mean():.4f} ± {sub[m].std():.4f}"
    rows.append(row)

md = pd.DataFrame(rows).to_markdown(index=False)

finding = f"""
# Week 6 Curriculum Science Summary

## Final 5-seed Results

{md}

## Main Finding

The Week-6 curriculum study shows that all methods converge to similar final reward and episode length after 300 iterations. Visual curriculum provides the clearest improvement in success rate and depth regulation. Dynamics-only curriculum does not clearly outperform direct hard training. Joint visual-dynamics curriculum is mechanically valid, but it is not consistently better than visual-only curriculum under the current schedule.

## Interpretation

The original visual curriculum already shapes the most important learning distribution because the policy observes compact visual features `[u, v, d]`. Progressively increasing target depth, lateral range, and vertical range directly changes the policy input distribution. Dynamics curriculum changes the task indirectly through action limits, moment scaling, and smoothing, but this did not produce a clear advantage in the current experiments.

## Conclusion

For the current ICVGIP paper, the safest claim remains curriculum-guided visual-servo learning using compact visual observations. For the RA-L extension, further gains are more likely to come from perception failure handling, visibility memory, target disappearance, corrupted observations, and recovery analysis rather than additional dynamics-curriculum tuning.
"""

with open(OUT / "week6_curriculum_summary.md", "w") as f:
    f.write(finding)

# Copy key plots if available
plot_dir = ROOT / "week6_plots_fixed"
for name in [
    "week6_reward_curve.png",
    "week6_episode_length_curve.png",
    "week6_depth_error_curve.png",
    "week6_success_rate_curve.png",
    "week6_center_error_curve.png",
    "week6_visible_rate_curve.png",
]:
    src = plot_dir / name
    if src.exists():
        dst = OUT / name
        dst.write_bytes(src.read_bytes())
        print("Copied:", dst)

print("\nSaved:")
print(OUT / "week6_final_summary_mean_std.csv")
print(OUT / "week6_curriculum_summary.md")
print("\nMarkdown table:\n")
print(md)
