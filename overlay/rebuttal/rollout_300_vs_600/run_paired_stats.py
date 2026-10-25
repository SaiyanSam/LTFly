from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

ROOT = Path.home() / "IsaacLab"
CSV = ROOT / "rebuttal" / "rollout_300_vs_600" / "rollout_paired_deltas.csv"

df = pd.read_csv(CSV)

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

methods = ["Direct", "Visual", "Dynamics", "Joint"]

rows = []

for method in methods:
    sub = df[df["method"] == method]

    for metric in metrics:
        x300 = sub[f"{metric}_300"].to_numpy(dtype=float)
        x600 = sub[f"{metric}_600"].to_numpy(dtype=float)
        d = x600 - x300

        n = len(d)
        mean_delta = np.mean(d)
        sd_delta = np.std(d, ddof=1)
        se = sd_delta / np.sqrt(n)

        tcrit = stats.t.ppf(0.975, df=n - 1)
        ci_low = mean_delta - tcrit * se
        ci_high = mean_delta + tcrit * se

        t_stat, t_p = stats.ttest_rel(x600, x300)

        # Paired Cohen's dz
        if sd_delta > 0:
            cohen_dz = mean_delta / sd_delta
        else:
            cohen_dz = np.nan

        # Wilcoxon can fail if all differences are zero
        try:
            w_stat, w_p = stats.wilcoxon(
                x600,
                x300,
                alternative="two-sided",
                zero_method="wilcox"
            )
        except ValueError:
            w_stat, w_p = np.nan, np.nan

        rows.append({
            "method": method,
            "metric": metric,
            "n_seeds": n,
            "mean_300": np.mean(x300),
            "mean_600": np.mean(x600),
            "mean_delta": mean_delta,
            "sd_delta": sd_delta,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "paired_t": t_stat,
            "paired_t_p": t_p,
            "wilcoxon_W": w_stat,
            "wilcoxon_p": w_p,
            "cohen_dz": cohen_dz,
        })

out = pd.DataFrame(rows)

OUT = ROOT / "rebuttal" / "rollout_300_vs_600" / "paired_stats.csv"
out.to_csv(OUT, index=False)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.precision", 6)

print("\n============================================================")
print("PAIRED 300 vs 600 STATISTICAL ANALYSIS")
print("============================================================")

for method in methods:
    print(f"\n--- {method} ---")

    sub = out[out.method == method]

    for _, r in sub.iterrows():
        print(
            f"{r['metric']:16s} "
            f"Δ={r['mean_delta']:+.6f} "
            f"95%CI=[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] "
            f"t-p={r['paired_t_p']:.4f} "
            f"W-p={r['wilcoxon_p']:.4f} "
            f"dz={r['cohen_dz']:+.3f}"
        )

print("\nSaved:", OUT)
