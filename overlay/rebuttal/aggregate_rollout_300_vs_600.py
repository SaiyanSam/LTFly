from pathlib import Path
import re
import pandas as pd
import numpy as np

ROOT = Path.home() / "IsaacLab"
LOGDIR = ROOT / "rebuttal" / "rollout_300_vs_600" / "logs"
OUTDIR = ROOT / "rebuttal" / "rollout_300_vs_600"

pattern = re.compile(
    r"(?P<method>direct|visual|dynamics|joint)_seed(?P<seed>\d+)_model(?P<iteration>300|600)\.log"
)

keys = {
    "Mean reward": "reward",
    "Std reward": "reward_std_episode",
    "Mean episode length": "episode_length",
    "Std episode length": "episode_length_std_episode",
    "Died count": "died_count",
    "Timeout count": "timeout_count",
    "Mean center error": "center_error",
    "Std center error": "center_error_std_episode",
    "Mean depth error": "depth_error",
    "Std depth error": "depth_error_std_episode",
    "Mean visible rate": "visible_rate",
    "Std visible rate": "visible_rate_std_episode",
    "Mean success rate": "success_rate",
    "Std success rate": "success_rate_std_episode",
}

rows = []

for path in sorted(LOGDIR.glob("*.log")):
    m = pattern.fullmatch(path.name)
    if not m:
        continue

    text = path.read_text(errors="replace")

    if "Completed episodes       : 1000" not in text:
        print(f"WARNING: incomplete log: {path.name}")
        continue

    row = {
        "method": m.group("method").capitalize(),
        "seed": int(m.group("seed")),
        "iteration": int(m.group("iteration")),
        "log": path.name,
    }

    for label, col in keys.items():
        match = re.search(
            rf"^{re.escape(label)}\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
            text,
            flags=re.MULTILINE,
        )
        if not match:
            raise RuntimeError(f"Missing '{label}' in {path}")
        row[col] = float(match.group(1))

    rows.append(row)

df = pd.DataFrame(rows)

expected = 40
if len(df) != expected:
    raise RuntimeError(f"Expected {expected} valid evaluations, found {len(df)}")

df = df.sort_values(["method", "seed", "iteration"]).reset_index(drop=True)

raw_path = OUTDIR / "rollout_raw_300_vs_600.csv"
df.to_csv(raw_path, index=False)

metrics = [
    "reward",
    "episode_length",
    "center_error",
    "depth_error",
    "visible_rate",
    "success_rate",
    "died_count",
    "timeout_count",
]

# Five-seed mean/std at each checkpoint
summary = (
    df.groupby(["method", "iteration"])[metrics]
      .agg(["mean", "std"])
      .reset_index()
)

summary_path = OUTDIR / "rollout_summary_300_vs_600.csv"
summary.to_csv(summary_path, index=False)

# Paired seed-wise 600 - 300 changes
wide = df.pivot(
    index=["method", "seed"],
    columns="iteration",
    values=metrics,
)

delta_rows = []

for method in ["Direct", "Visual", "Dynamics", "Joint"]:
    for seed in range(5):
        r = {
            "method": method,
            "seed": seed,
        }

        for metric in metrics:
            v300 = wide.loc[(method, seed), (metric, 300)]
            v600 = wide.loc[(method, seed), (metric, 600)]

            r[f"{metric}_300"] = v300
            r[f"{metric}_600"] = v600
            r[f"{metric}_delta"] = v600 - v300

        delta_rows.append(r)

delta = pd.DataFrame(delta_rows)

delta_path = OUTDIR / "rollout_paired_deltas.csv"
delta.to_csv(delta_path, index=False)

# Summary of paired differences across seeds
delta_cols = [f"{m}_delta" for m in metrics]

delta_summary = (
    delta.groupby("method")[delta_cols]
         .agg(["mean", "std"])
)

delta_summary_path = OUTDIR / "rollout_paired_delta_summary.csv"
delta_summary.to_csv(delta_summary_path)

# Human-readable output
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.precision", 6)

print("\n============================================================")
print("FIVE-SEED INDEPENDENT ROLLOUT SUMMARY")
print("============================================================")

for method in ["Direct", "Visual", "Dynamics", "Joint"]:

    print(f"\n--- {method} ---")

    sub = df[df.method == method]

    for metric in metrics:
        vals300 = sub[sub.iteration == 300][metric]
        vals600 = sub[sub.iteration == 600][metric]

        print(
            f"{metric:16s}: "
            f"{vals300.mean():.6f} ± {vals300.std(ddof=1):.6f}"
            f"  ->  "
            f"{vals600.mean():.6f} ± {vals600.std(ddof=1):.6f}"
            f"   Δ={vals600.mean()-vals300.mean():+.6f}"
        )

print("\n============================================================")
print("PAIRED SEED-WISE DELTA SUMMARY (600 - 300)")
print("============================================================")

for method in ["Direct", "Visual", "Dynamics", "Joint"]:

    print(f"\n--- {method} ---")

    sub = delta[delta.method == method]

    for metric in metrics:
        x = sub[f"{metric}_delta"]
        print(
            f"{metric:16s}: "
            f"{x.mean():+.6f} ± {x.std(ddof=1):.6f}"
        )

print("\nSaved:")
print(raw_path)
print(summary_path)
print(delta_path)
print(delta_summary_path)
