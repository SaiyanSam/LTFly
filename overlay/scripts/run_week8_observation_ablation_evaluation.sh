#!/usr/bin/env bash

################################################################################
# Week 8 Observation Ablation Evaluation
#
# Evaluates:
#   Full 12D             — 5 existing Direct-policy seeds
#   No Depth 11D         — 5 Week 8 seeds
#   No Proprioception 3D — 5 Week 8 seeds
#   State Only 9D        — 5 Week 8 seeds
#
# Evaluation:
#   50 parallel environments
#   200 completed episodes per seed
#   identical harder held-out target distribution
#
# Outputs:
#   evaluation_manifest.csv
#   observation_ablation_raw.csv
#   observation_ablation_summary.csv
#   observation_ablation_table.tex
################################################################################

set -u
set -o pipefail

cd "$HOME/IsaacLab" || exit 1

TASK="Isaac-Quadcopter-Direct-v0"
BASE="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct"
OUT="$BASE/week8_ltfly_strengthening/obs_ablation/evaluation"

NUM_ENVS=50
NUM_EVAL_EPISODES=200
MAX_RETRIES=3

mkdir -p "$OUT/logs"

MANIFEST="$OUT/evaluation_manifest.csv"

echo "variant,seed,run,checkpoint,log_file,status" > "$MANIFEST"

################################################################################
# Run definitions
#
# Format:
# variant|seed|run_directory|observation-overrides
################################################################################

RUNS=(
# Full 12D — existing Week 6 Direct policies
"full|0|2026-06-11_16-47-07|"
"full|1|2026-06-11_18-23-01|"
"full|2|2026-06-11_19-53-44|"
"full|3|2026-06-11_21-42-21|"
"full|4|2026-06-11_23-19-19|"

# No Depth — 11D
"no_depth|0|2026-08-03_07-34-55_week8_obs_no_depth_seed0|env.use_depth=false"
"no_depth|1|2026-08-03_07-56-49_week8_obs_no_depth_seed1|env.use_depth=false"
"no_depth|2|2026-08-03_08-18-00_week8_obs_no_depth_seed2|env.use_depth=false"
"no_depth|3|2026-08-03_08-39-12_week8_obs_no_depth_seed3|env.use_depth=false"
"no_depth|4|2026-08-03_09-00-27_week8_obs_no_depth_seed4|env.use_depth=false"

# No Proprioception — 3D
"no_proprio|0|2026-08-03_09-21-51_week8_obs_no_proprio_seed0|env.use_linear_velocity=false env.use_angular_velocity=false env.use_projected_gravity=false"
"no_proprio|1|2026-08-03_09-43-34_week8_obs_no_proprio_seed1|env.use_linear_velocity=false env.use_angular_velocity=false env.use_projected_gravity=false"
"no_proprio|2|2026-08-03_10-05-17_week8_obs_no_proprio_seed2|env.use_linear_velocity=false env.use_angular_velocity=false env.use_projected_gravity=false"
"no_proprio|3|2026-08-03_10-32-12_week8_obs_no_proprio_seed3|env.use_linear_velocity=false env.use_angular_velocity=false env.use_projected_gravity=false"
"no_proprio|4|2026-08-03_10-54-02_week8_obs_no_proprio_seed4|env.use_linear_velocity=false env.use_angular_velocity=false env.use_projected_gravity=false"

# State Only / No Target Cue — 9D
"state_only|0|2026-08-03_11-15-50_week8_obs_state_only_seed0|env.use_image_offsets=false env.use_depth=false"
"state_only|1|2026-08-03_11-37-13_week8_obs_state_only_seed1|env.use_image_offsets=false env.use_depth=false"
"state_only|2|2026-08-03_12-07-25_week8_obs_state_only_seed2|env.use_image_offsets=false env.use_depth=false"
"state_only|3|2026-08-03_12-37-45_week8_obs_state_only_seed3|env.use_image_offsets=false env.use_depth=false"
"state_only|4|2026-08-04_12-17-50_week8_obs_state_only_seed4|env.use_image_offsets=false env.use_depth=false"
)

################################################################################
# Evaluate one policy
################################################################################

evaluate_one() {
    local variant="$1"
    local seed="$2"
    local run="$3"
    local override_string="$4"

    local checkpoint="$BASE/$run/model_300.pt"
    local log_file="$OUT/logs/${variant}_seed${seed}.log"
    local done_marker="$OUT/logs/${variant}_seed${seed}.done"
    local attempt
    local exit_code

    if [ ! -f "$checkpoint" ]; then
        echo "[MISSING] $checkpoint"

        echo \
"$variant,$seed,$run,$checkpoint,$log_file,missing_checkpoint" \
            >> "$MANIFEST"

        return 1
    fi

    # A completed log can be reused when the script is resumed.
    if [ -f "$done_marker" ] &&
       grep -q "Visual-Servo Evaluation Results" "$log_file" &&
       grep -q "Mean success rate" "$log_file"; then

        echo "[SKIP] Existing successful evaluation: $variant seed $seed"

        echo \
"$variant,$seed,$run,$checkpoint,$log_file,completed_existing" \
            >> "$MANIFEST"

        return 0
    fi

    # Convert the space-separated Hydra overrides into an array.
    local -a observation_overrides=()

    if [ -n "$override_string" ]; then
        read -r -a observation_overrides <<< "$override_string"
    fi

    for attempt in $(seq 1 "$MAX_RETRIES"); do
        echo
        echo "======================================================================"
        echo "Variant    : $variant"
        echo "Seed       : $seed"
        echo "Run        : $run"
        echo "Attempt    : $attempt/$MAX_RETRIES"
        echo "Checkpoint : $checkpoint"
        echo "Log        : $log_file"
        echo "======================================================================"

        python scripts/reinforcement_learning/rsl_rl/evaluate.py \
            --task "$TASK" \
            --headless \
            --enable_cameras \
            --checkpoint "$checkpoint" \
            --seed "$seed" \
            --num_envs "$NUM_ENVS" \
            --num_eval_episodes "$NUM_EVAL_EPISODES" \
            --curriculum_progress 1.0 \
            env.desired_depth=2.5 \
            env.min_target_depth=2.0 \
            env.max_target_depth=4.0 \
            env.min_lateral_range=0.30 \
            env.max_lateral_range=0.90 \
            env.min_vertical_range=0.15 \
            env.max_vertical_range=0.45 \
            "${observation_overrides[@]}" \
            > "$log_file" 2>&1

        exit_code=$?

        if [ "$exit_code" -eq 0 ] &&
           grep -q "Visual-Servo Evaluation Results" "$log_file" &&
           grep -q "Mean success rate" "$log_file"; then

            touch "$done_marker"

            echo "[SUCCESS] $variant seed $seed"

            echo \
"$variant,$seed,$run,$checkpoint,$log_file,completed" \
                >> "$MANIFEST"

            return 0
        fi

        echo "[WARNING] Evaluation failed: $variant seed $seed"
        echo "[WARNING] Exit code: $exit_code"

        if [ "$attempt" -lt "$MAX_RETRIES" ]; then
            echo "Cleaning stale Isaac Sim processes before retry..."

            pkill -f "isaac-sim" 2>/dev/null || true
            pkill -f "kit" 2>/dev/null || true

            sleep 10
        fi
    done

    echo \
"$variant,$seed,$run,$checkpoint,$log_file,failed" \
        >> "$MANIFEST"

    return 1
}

################################################################################
# Evaluate all 20 policies
################################################################################

FAILED=0

for item in "${RUNS[@]}"; do
    IFS='|' read -r variant seed run overrides <<< "$item"

    evaluate_one "$variant" "$seed" "$run" "$overrides" \
        || FAILED=$((FAILED + 1))
done

################################################################################
# Parse logs and generate CSV / LaTeX tables
################################################################################

python - "$OUT" <<'PY'
from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

import pandas as pd


out_dir = Path(sys.argv[1])
log_dir = out_dir / "logs"

variant_order = [
    "full",
    "no_depth",
    "no_proprio",
    "state_only",
]

variant_names = {
    "full": "Full 12D",
    "no_depth": "No Depth 11D",
    "no_proprio": "No Proprioception 3D",
    "state_only": "State Only 9D",
}

observation_dims = {
    "full": 12,
    "no_depth": 11,
    "no_proprio": 3,
    "state_only": 9,
}

patterns = {
    "reward": r"Mean reward\s*:\s*([-+0-9.eE]+)",
    "episode_length": r"Mean episode length\s*:\s*([-+0-9.eE]+)",
    "center_error": r"Mean center error\s*:\s*([-+0-9.eE]+)",
    "depth_error": r"Mean depth error\s*:\s*([-+0-9.eE]+)",
    "visible_rate": r"Mean visible rate\s*:\s*([-+0-9.eE]+)",
    "success_rate": r"Mean success rate\s*:\s*([-+0-9.eE]+)",
    "died": r"Died count\s*:\s*([0-9]+)",
    "timeout": r"Timeout count\s*:\s*([0-9]+)",
    "completed_episodes": r"Completed episodes\s*:\s*([0-9]+)",
}

rows: list[dict[str, object]] = []

for variant in variant_order:
    for seed in range(5):
        log_file = log_dir / f"{variant}_seed{seed}.log"

        if not log_file.exists():
            print(f"[WARNING] Missing log: {log_file}")
            continue

        text = log_file.read_text(errors="replace")

        row: dict[str, object] = {
            "variant": variant,
            "observation": variant_names[variant],
            "observation_dim": observation_dims[variant],
            "seed": seed,
            "log_file": str(log_file),
        }

        valid = True

        for metric, pattern in patterns.items():
            match = re.search(pattern, text)

            if match is None:
                print(
                    f"[WARNING] Could not parse {metric} from {log_file}"
                )
                valid = False
                break

            value = match.group(1)

            if metric in {"died", "timeout", "completed_episodes"}:
                row[metric] = int(value)
            else:
                row[metric] = float(value)

        if valid:
            rows.append(row)

if not rows:
    raise SystemExit(
        "No valid evaluation logs were parsed. "
        "Check the logs in the evaluation directory."
    )

raw_df = pd.DataFrame(rows)

raw_df["died_rate"] = (
    raw_df["died"] / raw_df["completed_episodes"]
)

raw_df["timeout_rate"] = (
    raw_df["timeout"] / raw_df["completed_episodes"]
)

raw_df = raw_df.sort_values(
    ["variant", "seed"],
    key=lambda col: (
        col.map({v: i for i, v in enumerate(variant_order)})
        if col.name == "variant"
        else col
    ),
)

raw_path = out_dir / "observation_ablation_raw.csv"
raw_df.to_csv(raw_path, index=False)

metric_columns = [
    "reward",
    "episode_length",
    "center_error",
    "depth_error",
    "visible_rate",
    "success_rate",
    "died_rate",
    "timeout_rate",
]

summary_rows: list[dict[str, object]] = []

for variant in variant_order:
    group = raw_df[raw_df["variant"] == variant]

    if group.empty:
        continue

    row: dict[str, object] = {
        "variant": variant,
        "observation": variant_names[variant],
        "observation_dim": observation_dims[variant],
        "num_seeds": len(group),
    }

    for metric in metric_columns:
        row[f"{metric}_mean"] = group[metric].mean()
        row[f"{metric}_std"] = group[metric].std(ddof=1)

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

summary_df["variant_order"] = summary_df["variant"].map(
    {variant: index for index, variant in enumerate(variant_order)}
)

summary_df = (
    summary_df
    .sort_values("variant_order")
    .drop(columns=["variant_order"])
)

summary_path = out_dir / "observation_ablation_summary.csv"
summary_df.to_csv(summary_path, index=False)


def mean_std(row: pd.Series, metric: str, digits: int = 4) -> str:
    mean = float(row[f"{metric}_mean"])
    std = float(row[f"{metric}_std"])

    if math.isnan(std):
        return f"{mean:.{digits}f}"

    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


latex_lines = [
    r"\begin{table*}[t]",
    r"\centering",
    (
        r"\caption{Observation ablation under the held-out harder "
        r"evaluation setting. Values report mean $\pm$ standard deviation "
        r"over five training seeds.}"
    ),
    r"\label{tab:obs_ablation}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{lcccccc}",
    r"\toprule",
    (
        r"\textbf{Observation} & "
        r"\textbf{Reward $\uparrow$} & "
        r"\textbf{Ep. Length $\uparrow$} & "
        r"\textbf{Center Error $\downarrow$} & "
        r"\textbf{Depth Error $\downarrow$} & "
        r"\textbf{Visible Rate $\uparrow$} & "
        r"\textbf{Success $\uparrow$} \\"
    ),
    r"\midrule",
]

for _, row in summary_df.iterrows():
    latex_lines.append(
        "{} & {} & {} & {} & {} & {} & {} \\\\".format(
            row["observation"],
            mean_std(row, "reward", 2),
            mean_std(row, "episode_length", 1),
            mean_std(row, "center_error", 4),
            mean_std(row, "depth_error", 4),
            mean_std(row, "visible_rate", 4),
            mean_std(row, "success_rate", 4),
        )
    )

latex_lines.extend(
    [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
)

latex_path = out_dir / "observation_ablation_table.tex"
latex_path.write_text("\n".join(latex_lines) + "\n")

print()
print("==============================================================")
print("Observation ablation parsing complete")
print("==============================================================")
print(f"Parsed seed runs : {len(raw_df)} / 20")
print(f"Raw CSV          : {raw_path}")
print(f"Summary CSV      : {summary_path}")
print(f"LaTeX table      : {latex_path}")
print()

display_columns = [
    "observation",
    "num_seeds",
    "reward_mean",
    "episode_length_mean",
    "center_error_mean",
    "depth_error_mean",
    "visible_rate_mean",
    "success_rate_mean",
]

print(summary_df[display_columns].to_string(index=False))
PY

################################################################################
# Final status
################################################################################

echo
echo "========================================================================"
echo "OBSERVATION ABLATION EVALUATION FINISHED"
echo "========================================================================"
echo "Output directory:"
echo "$OUT"
echo

if [ "$FAILED" -eq 0 ]; then
    echo "All 20 evaluations completed successfully."
    exit 0
else
    echo "$FAILED evaluation(s) failed after all retries."
    echo "Run this same script again; successful evaluations will be skipped."
    exit 1
fi
