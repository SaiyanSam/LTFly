from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path.home() / "IsaacLab"
CSV = ROOT / "rebuttal" / "rollout_300_vs_600" / "rollout_raw_300_vs_600.csv"
OUTDIR = ROOT / "rebuttal" / "rollout_300_vs_600"

df = pd.read_csv(CSV)

methods = ["Direct", "Visual", "Dynamics", "Joint"]
metrics = ["reward", "center_error", "success_rate"]
iterations = [300, 600]

rows = []

for iteration in iterations:
    dfi = df[df["iteration"] == iteration].copy()

    for metric in metrics:
        for m1, m2 in itertools.combinations(methods, 2):

            a = (
                dfi[dfi.method == m1]
                .sort_values("seed")[metric]
                .to_numpy(dtype=float)
            )
            b = (
                dfi[dfi.method == m2]
                .sort_values("seed")[metric]
                .to_numpy(dtype=float)
            )

            # matched by training seed
            diff = a - b
            n = len(diff)

            mean_diff = diff.mean()
            sd_diff = diff.std(ddof=1)
            se = sd_diff / np.sqrt(n)

            tcrit = stats.t.ppf(0.975, df=n - 1)
            ci_low = mean_diff - tcrit * se
            ci_high = mean_diff + tcrit * se

            t_stat, t_p = stats.ttest_rel(a, b)

            if sd_diff > 0:
                dz = mean_diff / sd_diff
            else:
                dz = np.nan

            try:
                w_stat, w_p = stats.wilcoxon(
                    a,
                    b,
                    alternative="two-sided",
                    zero_method="wilcox"
                )
            except ValueError:
                w_stat, w_p = np.nan, np.nan

            rows.append({
                "iteration": iteration,
                "metric": metric,
                "method_a": m1,
                "method_b": m2,
                "mean_a": a.mean(),
                "mean_b": b.mean(),
                "mean_diff_a_minus_b": mean_diff,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "paired_t_p": t_p,
                "wilcoxon_p": w_p,
                "cohen_dz": dz,
            })

out = pd.DataFrame(rows)

# Holm correction separately within each iteration+metric family
out["holm_p"] = np.nan

for iteration in iterations:
    for metric in metrics:
        idx = out[
            (out.iteration == iteration) &
            (out.metric == metric)
        ].index

        pvals = out.loc[idx, "paired_t_p"].to_numpy()

        order = np.argsort(pvals)
        adjusted = np.empty_like(pvals)

        running_max = 0.0

        for rank, pos in enumerate(order):
            adj = (len(pvals) - rank) * pvals[pos]
            adj = min(adj, 1.0)
            running_max = max(running_max, adj)
            adjusted[pos] = running_max

        out.loc[idx, "holm_p"] = adjusted

OUT = OUTDIR / "cross_method_stats.csv"
out.to_csv(OUT, index=False)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)
pd.set_option("display.precision", 6)

print("\n============================================================")
print("CROSS-METHOD PAIRED SEED ANALYSIS")
print("============================================================")

for iteration in iterations:

    print(f"\n################ ITERATION {iteration} ################")

    for metric in metrics:

        print(f"\n--- {metric} ---")

        sub = out[
            (out.iteration == iteration) &
            (out.metric == metric)
        ]

        for _, r in sub.iterrows():

            print(
                f"{r['method_a']:8s} vs {r['method_b']:8s} | "
                f"{r['mean_a']:.6f} vs {r['mean_b']:.6f} | "
                f"Δ={r['mean_diff_a_minus_b']:+.6f} | "
                f"95%CI=[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}] | "
                f"t-p={r['paired_t_p']:.4f} | "
                f"Holm-p={r['holm_p']:.4f} | "
                f"W-p={r['wilcoxon_p']:.4f} | "
                f"dz={r['cohen_dz']:+.3f}"
            )

print("\nSaved:", OUT)
