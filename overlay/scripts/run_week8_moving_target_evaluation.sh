#!/usr/bin/env bash

################################################################################
# Week 8 Zero-Shot Moving-Target Evaluation
#
# Methods:
#   PPO Full 12D
#   PPO No Depth 11D
#   Classical Servo 2D
#   Classical Servo 3D
#
# Motion conditions:
#   Static
#   Lateral sine
#   Helix
#
# All policies were trained on static targets.
# Classical-controller gains remain frozen.
################################################################################

set -u
set -o pipefail

cd "$HOME/IsaacLab" || exit 1

TASK="Isaac-Quadcopter-Direct-v0"

PPO_EVALUATOR="scripts/reinforcement_learning/rsl_rl/evaluate.py"
CLASSICAL_EVALUATOR="scripts/reinforcement_learning/rsl_rl/evaluate_classical_servo.py"

BASE="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct"

#OUT="$BASE/week8_ltfly_strengthening/moving_target"
OUT="$BASE/week8_ltfly_strengthening/moving_target_hard"

LOG_DIR="$OUT/logs"

NUM_ENVS=50
NUM_EPISODES=200
MAX_RETRIES=3

SEEDS=(0 1 2 3 4)

mkdir -p "$LOG_DIR"

MANIFEST="$OUT/evaluation_manifest.csv"

echo \
"method,condition,seed,checkpoint,log_file,status" \
> "$MANIFEST"

################################################################################
# Motion conditions
#
# Format:
# condition|Hydra overrides
################################################################################

MOTIONS=(
    "static|env.target_motion_mode=static"

    "lateral_sine|env.target_motion_mode=lateral_sine env.target_motion_frequency_hz=0.25 env.target_motion_lateral_amplitude=0.60"

    "helix|env.target_motion_mode=helix env.target_motion_frequency_hz=0.25 env.target_motion_depth_amplitude=0.45 env.target_motion_lateral_amplitude=0.60 env.target_motion_vertical_amplitude=0.35"
)

################################################################################
# PPO checkpoint definitions
#
# Format:
# method|seed|run_directory|observation overrides
################################################################################

PPO_RUNS=(
    # PPO Full 12D
    "ppo_full|0|2026-06-11_16-47-07|"
    "ppo_full|1|2026-06-11_18-23-01|"
    "ppo_full|2|2026-06-11_19-53-44|"
    "ppo_full|3|2026-06-11_21-42-21|"
    "ppo_full|4|2026-06-11_23-19-19|"

    # PPO No Depth 11D
    "ppo_no_depth|0|2026-08-03_07-34-55_week8_obs_no_depth_seed0|env.use_depth=false"
    "ppo_no_depth|1|2026-08-03_07-56-49_week8_obs_no_depth_seed1|env.use_depth=false"
    "ppo_no_depth|2|2026-08-03_08-18-00_week8_obs_no_depth_seed2|env.use_depth=false"
    "ppo_no_depth|3|2026-08-03_08-39-12_week8_obs_no_depth_seed3|env.use_depth=false"
    "ppo_no_depth|4|2026-08-03_09-00-27_week8_obs_no_depth_seed4|env.use_depth=false"
)

################################################################################
# Shared held-out harder target distribution
################################################################################

COMMON_TARGET_ARGS=(
    env.desired_depth=2.5
    env.min_target_depth=2.0
    env.max_target_depth=4.0
    env.min_lateral_range=0.30
    env.max_lateral_range=0.90
    env.min_vertical_range=0.15
    env.max_vertical_range=0.45
)

################################################################################
# PPO evaluation
################################################################################

evaluate_ppo() {
    local method="$1"
    local seed="$2"
    local run="$3"
    local observation_override_string="$4"
    local condition="$5"
    local motion_override_string="$6"

    local checkpoint="$BASE/$run/model_300.pt"
    local prefix="${method}_${condition}_seed${seed}"
    local log_file="$LOG_DIR/${prefix}.log"
    local done_file="$LOG_DIR/${prefix}.done"

    if [ ! -f "$checkpoint" ]; then
        echo "[MISSING] $checkpoint"
        echo \
"$method,$condition,$seed,$checkpoint,$log_file,missing_checkpoint" \
        >> "$MANIFEST"
        return 1
    fi

    if [ -f "$done_file" ] &&
       grep -q "Visual-Servo Evaluation Results" "$log_file" &&
       grep -q "Mean success rate" "$log_file"; then

        echo "[SKIP] $method | $condition | seed $seed"

        echo \
"$method,$condition,$seed,$checkpoint,$log_file,completed_existing" \
        >> "$MANIFEST"

        return 0
    fi

    local -a observation_overrides=()
    local -a motion_overrides=()

    if [ -n "$observation_override_string" ]; then
        read -r -a observation_overrides <<< "$observation_override_string"
    fi

    read -r -a motion_overrides <<< "$motion_override_string"

    local attempt
    local exit_code

    for attempt in $(seq 1 "$MAX_RETRIES"); do
        echo
        echo "======================================================================"
        echo "Method    : $method"
        echo "Condition : $condition"
        echo "Seed      : $seed"
        echo "Attempt   : $attempt/$MAX_RETRIES"
        echo "======================================================================"

        python "$PPO_EVALUATOR" \
            --task "$TASK" \
            --checkpoint "$checkpoint" \
            --num_envs "$NUM_ENVS" \
            --num_eval_episodes "$NUM_EPISODES" \
            --seed "$seed" \
            --enable_cameras \
            "${COMMON_TARGET_ARGS[@]}" \
            "${motion_overrides[@]}" \
            "${observation_overrides[@]}" \
            --headless \
            > "$log_file" 2>&1

        exit_code=$?

        if [ "$exit_code" -eq 0 ] &&
           grep -q "Visual-Servo Evaluation Results" "$log_file" &&
           grep -q "Mean success rate" "$log_file"; then

            touch "$done_file"

            echo \
"$method,$condition,$seed,$checkpoint,$log_file,completed" \
            >> "$MANIFEST"

            echo "[SUCCESS] $method | $condition | seed $seed"
            return 0
        fi

        echo "[WARN] Failed: $method | $condition | seed $seed"

        if [ "$attempt" -lt "$MAX_RETRIES" ]; then
            pkill -f "isaac-sim" 2>/dev/null || true
            pkill -f "kit" 2>/dev/null || true
            sleep 10
        fi
    done

    echo \
"$method,$condition,$seed,$checkpoint,$log_file,failed" \
    >> "$MANIFEST"

    return 1
}

################################################################################
# Classical visual-servo evaluation
################################################################################

evaluate_classical() {
    local controller="$1"
    local seed="$2"
    local condition="$3"
    local motion_override_string="$4"

    local method="classical_${controller}"
    local prefix="${method}_${condition}_seed${seed}"
    local log_file="$LOG_DIR/${prefix}.log"
    local done_file="$LOG_DIR/${prefix}.done"

    if [ -f "$done_file" ] &&
       grep -q "Classical Visual-Servo Evaluation Results" "$log_file" &&
       grep -q "Mean success rate" "$log_file"; then

        echo "[SKIP] $method | $condition | seed $seed"

        echo \
"$method,$condition,$seed,-,$log_file,completed_existing" \
        >> "$MANIFEST"

        return 0
    fi

    local -a motion_overrides=()
    local -a controller_args=()

    read -r -a motion_overrides <<< "$motion_override_string"

    if [ "$controller" = "3d" ]; then
        controller_args=(
            --kp_depth 0.05
            --kd_depth 0.0
            --depth_to_pitch_sign 1
            --max_visual_pitch 0.15
        )
    fi

    local attempt
    local exit_code

    for attempt in $(seq 1 "$MAX_RETRIES"); do
        echo
        echo "======================================================================"
        echo "Method    : $method"
        echo "Condition : $condition"
        echo "Seed      : $seed"
        echo "Attempt   : $attempt/$MAX_RETRIES"
        echo "======================================================================"

        python "$CLASSICAL_EVALUATOR" \
            --task "$TASK" \
            --controller "$controller" \
            --num_envs "$NUM_ENVS" \
            --num_eval_episodes "$NUM_EPISODES" \
            --seed "$seed" \
            --enable_cameras \
            --desired_depth 2.5 \
            --min_target_depth 2.0 \
            --max_target_depth 4.0 \
            --min_lateral_range 0.30 \
            --max_lateral_range 0.90 \
            --min_vertical_range 0.15 \
            --max_vertical_range 0.45 \
            "${controller_args[@]}" \
            "${motion_overrides[@]}" \
            --headless \
            > "$log_file" 2>&1

        exit_code=$?

        if [ "$exit_code" -eq 0 ] &&
           grep -q "Classical Visual-Servo Evaluation Results" "$log_file" &&
           grep -q "Mean success rate" "$log_file"; then

            touch "$done_file"

            echo \
"$method,$condition,$seed,-,$log_file,completed" \
            >> "$MANIFEST"

            echo "[SUCCESS] $method | $condition | seed $seed"
            return 0
        fi

        echo "[WARN] Failed: $method | $condition | seed $seed"

        if [ "$attempt" -lt "$MAX_RETRIES" ]; then
            pkill -f "isaac-sim" 2>/dev/null || true
            pkill -f "kit" 2>/dev/null || true
            sleep 10
        fi
    done

    echo \
"$method,$condition,$seed,-,$log_file,failed" \
    >> "$MANIFEST"

    return 1
}

################################################################################
# Run all 60 evaluations
################################################################################

FAILED=0

for motion in "${MOTIONS[@]}"; do
    IFS='|' read -r condition motion_overrides <<< "$motion"

    for item in "${PPO_RUNS[@]}"; do
        IFS='|' read -r method seed run observation_overrides <<< "$item"

        evaluate_ppo \
            "$method" \
            "$seed" \
            "$run" \
            "$observation_overrides" \
            "$condition" \
            "$motion_overrides" \
            || FAILED=$((FAILED + 1))
    done

    for seed in "${SEEDS[@]}"; do
        evaluate_classical \
            "2d" \
            "$seed" \
            "$condition" \
            "$motion_overrides" \
            || FAILED=$((FAILED + 1))

        evaluate_classical \
            "3d" \
            "$seed" \
            "$condition" \
            "$motion_overrides" \
            || FAILED=$((FAILED + 1))
    done
done

################################################################################
# Parse all logs and generate paper tables
################################################################################

python - "$OUT" <<'PY'
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pandas as pd


out_dir = Path(sys.argv[1])
log_dir = out_dir / "logs"

methods = [
    "ppo_full",
    "ppo_no_depth",
    "classical_2d",
    "classical_3d",
]

method_names = {
    "ppo_full": "PPO Full 12D",
    "ppo_no_depth": "PPO No Depth 11D",
    "classical_2d": "Classical Servo 2D",
    "classical_3d": "Classical Servo 3D",
}

conditions = [
    "static",
    "lateral_sine",
    "helix",
]

condition_names = {
    "static": "Static",
    "lateral_sine": "Lateral Sine",
    "helix": "Helix",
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

rows = []

for method in methods:
    for condition in conditions:
        for seed in range(5):
            log_file = log_dir / f"{method}_{condition}_seed{seed}.log"

            if not log_file.exists():
                print(f"[WARNING] Missing log: {log_file}")
                continue

            text = log_file.read_text(errors="replace")

            row = {
                "method": method,
                "method_name": method_names[method],
                "condition": condition,
                "condition_name": condition_names[condition],
                "seed": seed,
                "log_file": str(log_file),
            }

            valid = True

            for metric, pattern in patterns.items():
                match = re.search(pattern, text)

                if match is None:
                    print(
                        f"[WARNING] Could not parse {metric}: {log_file}"
                    )
                    valid = False
                    break

                value = match.group(1)

                if metric in {
                    "died",
                    "timeout",
                    "completed_episodes",
                }:
                    row[metric] = int(value)
                else:
                    row[metric] = float(value)

            if valid:
                row["survival_rate"] = (
                    row["timeout"] / row["completed_episodes"]
                )
                rows.append(row)

if not rows:
    raise SystemExit("No valid moving-target evaluation logs were parsed.")

raw_df = pd.DataFrame(rows)

method_order = {
    method: index
    for index, method in enumerate(methods)
}

condition_order = {
    condition: index
    for index, condition in enumerate(conditions)
}

raw_df["_method_order"] = raw_df["method"].map(method_order)
raw_df["_condition_order"] = raw_df["condition"].map(condition_order)

raw_df = (
    raw_df
    .sort_values(["_method_order", "_condition_order", "seed"])
    .drop(columns=["_method_order", "_condition_order"])
)

raw_path = out_dir / "moving_target_raw.csv"
raw_df.to_csv(raw_path, index=False)

metrics = [
    "reward",
    "episode_length",
    "center_error",
    "depth_error",
    "visible_rate",
    "success_rate",
    "survival_rate",
]

summary_rows = []

for method in methods:
    for condition in conditions:
        group = raw_df[
            (raw_df["method"] == method)
            & (raw_df["condition"] == condition)
        ]

        if group.empty:
            continue

        row = {
            "method": method,
            "method_name": method_names[method],
            "condition": condition,
            "condition_name": condition_names[condition],
            "num_runs": len(group),
        }

        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1)

        summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

summary_df["_method_order"] = summary_df["method"].map(method_order)
summary_df["_condition_order"] = summary_df["condition"].map(
    condition_order
)

summary_df = (
    summary_df
    .sort_values(["_method_order", "_condition_order"])
    .drop(columns=["_method_order", "_condition_order"])
)

summary_path = out_dir / "moving_target_summary.csv"
summary_df.to_csv(summary_path, index=False)

################################################################################
# Compute relative degradation from static
################################################################################

degradation_rows = []

for method in methods:
    method_df = summary_df[summary_df["method"] == method]

    static_row = method_df[
        method_df["condition"] == "static"
    ]

    if static_row.empty:
        continue

    static_row = static_row.iloc[0]

    for condition in ["lateral_sine", "helix"]:
        moving_row = method_df[
            method_df["condition"] == condition
        ]

        if moving_row.empty:
            continue

        moving_row = moving_row.iloc[0]

        degradation_rows.append(
            {
                "method": method,
                "method_name": method_names[method],
                "condition": condition,
                "condition_name": condition_names[condition],
                "reward_change": (
                    moving_row["reward_mean"]
                    - static_row["reward_mean"]
                ),
                "reward_change_percent": (
                    100.0
                    * (
                        moving_row["reward_mean"]
                        - static_row["reward_mean"]
                    )
                    / abs(static_row["reward_mean"])
                ),
                "center_error_change": (
                    moving_row["center_error_mean"]
                    - static_row["center_error_mean"]
                ),
                "depth_error_change": (
                    moving_row["depth_error_mean"]
                    - static_row["depth_error_mean"]
                ),
                "survival_change": (
                    moving_row["survival_rate_mean"]
                    - static_row["survival_rate_mean"]
                ),
                "success_change": (
                    moving_row["success_rate_mean"]
                    - static_row["success_rate_mean"]
                ),
            }
        )

degradation_df = pd.DataFrame(degradation_rows)

degradation_path = out_dir / "moving_target_degradation.csv"
degradation_df.to_csv(degradation_path, index=False)


def mean_std(row, metric, digits):
    mean = float(row[f"{metric}_mean"])
    std = float(row[f"{metric}_std"])

    if math.isnan(std):
        return f"{mean:.{digits}f}"

    return f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}"


latex = [
    r"\begin{table*}[t]",
    r"\centering",
    (
        r"\caption{Zero-shot moving-target evaluation. "
        r"All PPO policies were trained exclusively with static targets, "
        r"and classical-controller gains were tuned only for the static "
        r"setting. Values report mean $\pm$ standard deviation over five runs.}"
    ),
    r"\label{tab:moving_target}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{llcccccc}",
    r"\toprule",
    (
        r"\textbf{Method} & "
        r"\textbf{Target Motion} & "
        r"\textbf{Reward $\uparrow$} & "
        r"\textbf{Ep. Length $\uparrow$} & "
        r"\textbf{Center Error $\downarrow$} & "
        r"\textbf{Depth Error $\downarrow$} & "
        r"\textbf{Survival $\uparrow$} & "
        r"\textbf{Successful-Step Rate $\uparrow$} \\"
    ),
    r"\midrule",
]

for method_index, method in enumerate(methods):
    group = summary_df[summary_df["method"] == method]

    for _, row in group.iterrows():
        latex.append(
            "{} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                row["method_name"],
                row["condition_name"],
                mean_std(row, "reward", 2),
                mean_std(row, "episode_length", 1),
                mean_std(row, "center_error", 4),
                mean_std(row, "depth_error", 4),
                mean_std(row, "survival_rate", 4),
                mean_std(row, "success_rate", 4),
            )
        )

    if method_index < len(methods) - 1:
        latex.append(r"\midrule")

latex.extend(
    [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
)

latex_path = out_dir / "moving_target_table.tex"
latex_path.write_text("\n".join(latex) + "\n")

print()
print("======================================================================")
print("Moving-target evaluation parsing complete")
print("======================================================================")
print(f"Parsed evaluations : {len(raw_df)} / 60")
print(f"Raw CSV            : {raw_path}")
print(f"Summary CSV        : {summary_path}")
print(f"Degradation CSV    : {degradation_path}")
print(f"LaTeX table        : {latex_path}")
print()

display_columns = [
    "method_name",
    "condition_name",
    "num_runs",
    "reward_mean",
    "center_error_mean",
    "depth_error_mean",
    "survival_rate_mean",
    "success_rate_mean",
]

print(summary_df[display_columns].to_string(index=False))
PY

################################################################################
# Final report
################################################################################

echo
echo "========================================================================"
echo "ZERO-SHOT MOVING-TARGET EVALUATION FINISHED"
echo "========================================================================"
echo "Output directory:"
echo "$OUT"
echo
echo "Failed evaluations: $FAILED"
echo

if [ "$FAILED" -eq 0 ]; then
    echo "All 60 evaluations completed successfully."
    exit 0
else
    echo "Run this same script again."
    echo "Completed evaluations will be skipped."
    exit 1
fi
