#!/usr/bin/env bash

################################################################################
# Week 8 Camera-Intrinsics Generalization
#
# Methods:
#   PPO Full 12D
#   PPO No Depth 11D
#   Classical Servo 2D
#   Classical Servo 3D
#
# Camera focal scales:
#   0.8 -> wide FOV
#   1.0 -> nominal training camera
#   1.2 -> narrow FOV
#
# Each method/condition is evaluated over five seeds and 200 episodes per seed.
################################################################################

set -u
set -o pipefail

cd "$HOME/IsaacLab" || exit 1

TASK="Isaac-Quadcopter-Direct-v0"

PPO_EVALUATOR="scripts/reinforcement_learning/rsl_rl/evaluate.py"
CLASSICAL_EVALUATOR="scripts/reinforcement_learning/rsl_rl/evaluate_classical_servo.py"

BASE="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct"
OUT="$BASE/week8_ltfly_strengthening/camera_intrinsics"
LOG_DIR="$OUT/logs"

NUM_ENVS=50
NUM_EPISODES=200
MAX_RETRIES=3

SEEDS=(0 1 2 3 4)

mkdir -p "$LOG_DIR"

MANIFEST="$OUT/evaluation_manifest.csv"

echo \
"method,condition,focal_scale,focal_length,seed,checkpoint,log_file,status" \
> "$MANIFEST"

################################################################################
# Camera conditions
################################################################################

CAMERAS=(
    "wide|0.8|19.2"
    "nominal|1.0|24.0"
    "narrow|1.2|28.8"
)

################################################################################
# PPO checkpoint definitions
#
# Format:
# method|seed|run_directory|observation_overrides
################################################################################

PPO_RUNS=(
    # Full 12D
    "ppo_full|0|2026-06-11_16-47-07|"
    "ppo_full|1|2026-06-11_18-23-01|"
    "ppo_full|2|2026-06-11_19-53-44|"
    "ppo_full|3|2026-06-11_21-42-21|"
    "ppo_full|4|2026-06-11_23-19-19|"

    # No Depth 11D
    "ppo_no_depth|0|2026-08-03_07-34-55_week8_obs_no_depth_seed0|env.use_depth=false"
    "ppo_no_depth|1|2026-08-03_07-56-49_week8_obs_no_depth_seed1|env.use_depth=false"
    "ppo_no_depth|2|2026-08-03_08-18-00_week8_obs_no_depth_seed2|env.use_depth=false"
    "ppo_no_depth|3|2026-08-03_08-39-12_week8_obs_no_depth_seed3|env.use_depth=false"
    "ppo_no_depth|4|2026-08-03_09-00-27_week8_obs_no_depth_seed4|env.use_depth=false"
)

################################################################################
# Shared held-out harder evaluation setting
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
# Evaluate one PPO checkpoint
################################################################################

evaluate_ppo() {
    local method="$1"
    local seed="$2"
    local run="$3"
    local observation_override_string="$4"
    local condition="$5"
    local scale="$6"
    local focal="$7"

    local checkpoint="$BASE/$run/model_300.pt"
    local prefix="${method}_${condition}_seed${seed}"
    local log_file="$LOG_DIR/${prefix}.log"
    local done_file="$LOG_DIR/${prefix}.done"

    if [ ! -f "$checkpoint" ]; then
        echo "[MISSING] $checkpoint"

        echo \
"$method,$condition,$scale,$focal,$seed,$checkpoint,$log_file,missing_checkpoint" \
        >> "$MANIFEST"

        return 1
    fi

    if [ -f "$done_file" ] &&
       grep -q "Visual-Servo Evaluation Results" "$log_file" &&
       grep -q "Mean success rate" "$log_file"; then

        echo "[SKIP] $method | $condition | seed $seed"

        echo \
"$method,$condition,$scale,$focal,$seed,$checkpoint,$log_file,completed_existing" \
        >> "$MANIFEST"

        return 0
    fi

    local -a observation_overrides=()

    if [ -n "$observation_override_string" ]; then
        read -r -a observation_overrides <<< "$observation_override_string"
    fi

    local attempt
    local exit_code

    for attempt in $(seq 1 "$MAX_RETRIES"); do
        echo
        echo "======================================================================"
        echo "Method      : $method"
        echo "Condition   : $condition"
        echo "Focal scale : $scale"
        echo "Focal length: $focal"
        echo "Seed        : $seed"
        echo "Attempt     : $attempt/$MAX_RETRIES"
        echo "======================================================================"

        python "$PPO_EVALUATOR" \
            --task "$TASK" \
            --checkpoint "$checkpoint" \
            --num_envs "$NUM_ENVS" \
            --num_eval_episodes "$NUM_EPISODES" \
            --seed "$seed" \
            --enable_cameras \
            --camera_focal_scale "$scale" \
            "${COMMON_TARGET_ARGS[@]}" \
            "${observation_overrides[@]}" \
            --headless \
            > "$log_file" 2>&1

        exit_code=$?

        if [ "$exit_code" -eq 0 ] &&
           grep -q "Visual-Servo Evaluation Results" "$log_file" &&
           grep -q "Mean success rate" "$log_file"; then

            touch "$done_file"

            echo \
"$method,$condition,$scale,$focal,$seed,$checkpoint,$log_file,completed" \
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
"$method,$condition,$scale,$focal,$seed,$checkpoint,$log_file,failed" \
    >> "$MANIFEST"

    return 1
}

################################################################################
# Evaluate one classical controller
#
# The focal length is supplied as a Hydra override. This changes only the local
# evaluation environment and does not modify the source environment config.
################################################################################

evaluate_classical() {
    local controller="$1"
    local seed="$2"
    local condition="$3"
    local scale="$4"
    local focal="$5"

    local method="classical_${controller}"
    local prefix="${method}_${condition}_seed${seed}"
    local log_file="$LOG_DIR/${prefix}.log"
    local done_file="$LOG_DIR/${prefix}.done"

    if [ -f "$done_file" ] &&
       grep -q "Classical Visual-Servo Evaluation Results" "$log_file" &&
       grep -q "Mean success rate" "$log_file"; then

        echo "[SKIP] $method | $condition | seed $seed"

        echo \
"$method,$condition,$scale,$focal,$seed,-,$log_file,completed_existing" \
        >> "$MANIFEST"

        return 0
    fi

    local -a controller_args=()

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
        echo "Method      : $method"
        echo "Condition   : $condition"
        echo "Focal scale : $scale"
        echo "Focal length: $focal"
        echo "Seed        : $seed"
        echo "Attempt     : $attempt/$MAX_RETRIES"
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
            env.front_camera.spawn.focal_length="$focal" \
            --headless \
            > "$log_file" 2>&1

        exit_code=$?

        if [ "$exit_code" -eq 0 ] &&
           grep -q "Classical Visual-Servo Evaluation Results" "$log_file" &&
           grep -q "Mean success rate" "$log_file"; then

            touch "$done_file"

            echo \
"$method,$condition,$scale,$focal,$seed,-,$log_file,completed" \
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
"$method,$condition,$scale,$focal,$seed,-,$log_file,failed" \
    >> "$MANIFEST"

    return 1
}

################################################################################
# Run all evaluations
################################################################################

FAILED=0

for camera in "${CAMERAS[@]}"; do
    IFS='|' read -r condition scale focal <<< "$camera"

    for item in "${PPO_RUNS[@]}"; do
        IFS='|' read -r method seed run overrides <<< "$item"

        evaluate_ppo \
            "$method" \
            "$seed" \
            "$run" \
            "$overrides" \
            "$condition" \
            "$scale" \
            "$focal" \
            || FAILED=$((FAILED + 1))
    done

    for seed in "${SEEDS[@]}"; do
        evaluate_classical \
            "2d" \
            "$seed" \
            "$condition" \
            "$scale" \
            "$focal" \
            || FAILED=$((FAILED + 1))

        evaluate_classical \
            "3d" \
            "$seed" \
            "$condition" \
            "$scale" \
            "$focal" \
            || FAILED=$((FAILED + 1))
    done
done

################################################################################
# Parse all logs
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
    ("wide", 0.8, 19.2),
    ("nominal", 1.0, 24.0),
    ("narrow", 1.2, 28.8),
]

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
    for condition, scale, focal in conditions:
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
                "focal_scale": scale,
                "focal_length": focal,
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
    raise SystemExit("No valid camera-intrinsics logs were parsed.")

raw_df = pd.DataFrame(rows)

method_order = {method: index for index, method in enumerate(methods)}
condition_order = {
    condition: index
    for index, (condition, _, _) in enumerate(conditions)
}

raw_df["_method_order"] = raw_df["method"].map(method_order)
raw_df["_condition_order"] = raw_df["condition"].map(condition_order)

raw_df = (
    raw_df
    .sort_values(["_method_order", "_condition_order", "seed"])
    .drop(columns=["_method_order", "_condition_order"])
)

raw_path = out_dir / "camera_intrinsics_raw.csv"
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
    for condition, scale, focal in conditions:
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
            "focal_scale": scale,
            "focal_length": focal,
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

summary_path = out_dir / "camera_intrinsics_summary.csv"
summary_df.to_csv(summary_path, index=False)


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
        r"\caption{Generalization under camera focal-length changes. "
        r"The policies and classical-controller gains remain fixed. "
        r"Values report mean $\pm$ standard deviation over five runs.}"
    ),
    r"\label{tab:camera_intrinsics}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{llcccccc}",
    r"\toprule",
    (
        r"\textbf{Method} & \textbf{Camera} & "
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
        camera_name = {
            "wide": r"Wide ($0.8\times$)",
            "nominal": r"Nominal ($1.0\times$)",
            "narrow": r"Narrow ($1.2\times$)",
        }[row["condition"]]

        latex.append(
            "{} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                row["method_name"],
                camera_name,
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

latex_path = out_dir / "camera_intrinsics_table.tex"
latex_path.write_text("\n".join(latex) + "\n")

print()
print("======================================================================")
print("Camera-intrinsics evaluation parsing complete")
print("======================================================================")
print(f"Parsed evaluations : {len(raw_df)} / 60")
print(f"Raw CSV            : {raw_path}")
print(f"Summary CSV        : {summary_path}")
print(f"LaTeX table        : {latex_path}")
print()

display_columns = [
    "method_name",
    "condition",
    "focal_scale",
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
echo "CAMERA-INTRINSICS GENERALIZATION FINISHED"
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
