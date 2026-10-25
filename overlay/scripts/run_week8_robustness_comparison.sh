#!/usr/bin/env bash

################################################################################
# Week 8 Final Robustness Comparison
#
# Methods:
#   1. Direct Hard PPO
#   2. Visual Curriculum PPO
#   3. Classical Servo 2D
#   4. Classical Servo 3D
#
# Perturbations:
#   Clean
#   Action noise      : 0.05, 0.10, 0.20
#   Visual cue noise  : 0.05, 0.10, 0.20
#   Visual dropout    : 0.05, 0.10, 0.20
#
# 4 methods × 10 conditions × 5 seeds = 200 evaluations.
################################################################################

set -u
set -o pipefail

cd "$HOME/IsaacLab" || exit 1

TASK="Isaac-Quadcopter-Direct-v0"

PPO_EVAL="scripts/reinforcement_learning/rsl_rl/evaluate.py"
CLASSICAL_EVAL="scripts/reinforcement_learning/rsl_rl/evaluate_classical_servo.py"

BASE="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct"
OUT="$BASE/week8_ltfly_strengthening/final_robustness"
LOG_DIR="$OUT/logs"

NUM_ENVS=50
NUM_EPISODES=200
MAX_RETRIES=3

mkdir -p "$LOG_DIR"

MANIFEST="$OUT/evaluation_manifest.csv"

echo \
"method,condition,level,seed,run,checkpoint,log_file,status" \
> "$MANIFEST"

################################################################################
# PPO runs
################################################################################

DIRECT_RUNS=(
    "0|2026-06-11_16-47-07"
    "1|2026-06-11_18-23-01"
    "2|2026-06-11_19-53-44"
    "3|2026-06-11_21-42-21"
    "4|2026-06-11_23-19-19"
)

VISUAL_RUNS=(
    "0|2026-06-11_17-09-44"
    "1|2026-06-11_18-45-30"
    "2|2026-06-11_20-24-58"
    "3|2026-06-11_22-05-11"
    "4|2026-06-11_23-41-41"
)

SEEDS=(0 1 2 3 4)

################################################################################
# Evaluation geometry
################################################################################

COMMON_TARGET_ARGS=(
    --curriculum_progress 1.0
    --desired_depth 2.5
    --min_target_depth 2.0
    --max_target_depth 4.0
    --min_lateral_range 0.30
    --max_lateral_range 0.90
    --min_vertical_range 0.15
    --max_vertical_range 0.45
)

################################################################################
# Conditions
#
# condition|level|arguments
#
# For cue noise, both normalized image offsets and normalized depth receive
# Gaussian noise of the same standard deviation.
################################################################################

CONDITIONS=(
    "clean|0.00|"

    "action_noise|0.05|--action_noise_std 0.05"
    "action_noise|0.10|--action_noise_std 0.10"
    "action_noise|0.20|--action_noise_std 0.20"

    "visual_noise|0.05|--visual_center_noise_std 0.05 --visual_depth_noise_std 0.05"
    "visual_noise|0.10|--visual_center_noise_std 0.10 --visual_depth_noise_std 0.10"
    "visual_noise|0.20|--visual_center_noise_std 0.20 --visual_depth_noise_std 0.20"

    "dropout|0.05|--visual_dropout_prob 0.05"
    "dropout|0.10|--visual_dropout_prob 0.10"
    "dropout|0.20|--visual_dropout_prob 0.20"
)

################################################################################
# PPO evaluation
################################################################################

evaluate_ppo() {

    local method="$1"
    local seed="$2"
    local run="$3"
    local condition="$4"
    local level="$5"
    local perturb_string="$6"

    local checkpoint="$BASE/$run/model_300.pt"

    local prefix="${method}_${condition}_${level}_seed${seed}"
    local log_file="$LOG_DIR/${prefix}.log"
    local done_file="$LOG_DIR/${prefix}.done"

    if [ ! -f "$checkpoint" ]; then

        echo "[MISSING] $checkpoint"

        echo \
"$method,$condition,$level,$seed,$run,$checkpoint,$log_file,missing_checkpoint" \
        >> "$MANIFEST"

        return 1
    fi

    if [ -f "$done_file" ] &&
       grep -q "Visual-Servo Evaluation Results" "$log_file" &&
       grep -q "Mean success rate" "$log_file"; then

        echo "[SKIP] $method | $condition $level | seed $seed"

        echo \
"$method,$condition,$level,$seed,$run,$checkpoint,$log_file,completed_existing" \
        >> "$MANIFEST"

        return 0
    fi

    local -a perturb_args=()

    if [ -n "$perturb_string" ]; then
        read -r -a perturb_args <<< "$perturb_string"
    fi

    local attempt
    local exit_code

    for attempt in $(seq 1 "$MAX_RETRIES"); do

        echo
        echo "======================================================================"
        echo "Method    : $method"
        echo "Condition : $condition"
        echo "Level     : $level"
        echo "Seed      : $seed"
        echo "Run       : $run"
        echo "Attempt   : $attempt/$MAX_RETRIES"
        echo "======================================================================"

        python "$PPO_EVAL" \
            --task "$TASK" \
            --checkpoint "$checkpoint" \
            --num_envs "$NUM_ENVS" \
            --num_eval_episodes "$NUM_EPISODES" \
            --seed "$seed" \
            --enable_cameras \
            "${COMMON_TARGET_ARGS[@]}" \
            "${perturb_args[@]}" \
            env.target_motion_mode=static \
            --headless \
            > "$log_file" 2>&1

        exit_code=$?

        if [ "$exit_code" -eq 0 ] &&
           grep -q "Visual-Servo Evaluation Results" "$log_file" &&
           grep -q "Mean success rate" "$log_file"; then

            touch "$done_file"

            echo \
"$method,$condition,$level,$seed,$run,$checkpoint,$log_file,completed" \
            >> "$MANIFEST"

            echo "[SUCCESS] $method | $condition $level | seed $seed"

            return 0
        fi

        echo "[WARN] Failed: $method | $condition $level | seed $seed"

        if [ "$attempt" -lt "$MAX_RETRIES" ]; then
            pkill -f "isaac-sim" 2>/dev/null || true
            pkill -f "kit" 2>/dev/null || true
            sleep 10
        fi
    done

    echo \
"$method,$condition,$level,$seed,$run,$checkpoint,$log_file,failed" \
    >> "$MANIFEST"

    return 1
}

################################################################################
# Classical evaluation
################################################################################

evaluate_classical() {

    local controller="$1"
    local seed="$2"
    local condition="$3"
    local level="$4"
    local perturb_string="$5"

    local method="classical_${controller}"

    local prefix="${method}_${condition}_${level}_seed${seed}"
    local log_file="$LOG_DIR/${prefix}.log"
    local done_file="$LOG_DIR/${prefix}.done"

    if [ -f "$done_file" ] &&
       grep -q "Classical Visual-Servo Evaluation Results" "$log_file" &&
       grep -q "Mean success rate" "$log_file"; then

        echo "[SKIP] $method | $condition $level | seed $seed"

        echo \
"$method,$condition,$level,$seed,-,-,$log_file,completed_existing" \
        >> "$MANIFEST"

        return 0
    fi

    local -a perturb_args=()
    local -a controller_args=()

    if [ -n "$perturb_string" ]; then
        read -r -a perturb_args <<< "$perturb_string"
    fi

    # Frozen Candidate-B gains for the 3D controller.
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
        echo "Level     : $level"
        echo "Seed      : $seed"
        echo "Attempt   : $attempt/$MAX_RETRIES"
        echo "======================================================================"

        python "$CLASSICAL_EVAL" \
            --task "$TASK" \
            --controller "$controller" \
            --num_envs "$NUM_ENVS" \
            --num_eval_episodes "$NUM_EPISODES" \
            --seed "$seed" \
            --enable_cameras \
            "${COMMON_TARGET_ARGS[@]}" \
            "${controller_args[@]}" \
            "${perturb_args[@]}" \
            env.target_motion_mode=static \
            --headless \
            > "$log_file" 2>&1

        exit_code=$?

        if [ "$exit_code" -eq 0 ] &&
           grep -q "Classical Visual-Servo Evaluation Results" "$log_file" &&
           grep -q "Mean success rate" "$log_file"; then

            touch "$done_file"

            echo \
"$method,$condition,$level,$seed,-,-,$log_file,completed" \
            >> "$MANIFEST"

            echo "[SUCCESS] $method | $condition $level | seed $seed"

            return 0
        fi

        echo "[WARN] Failed: $method | $condition $level | seed $seed"

        if [ "$attempt" -lt "$MAX_RETRIES" ]; then
            pkill -f "isaac-sim" 2>/dev/null || true
            pkill -f "kit" 2>/dev/null || true
            sleep 10
        fi
    done

    echo \
"$method,$condition,$level,$seed,-,-,$log_file,failed" \
    >> "$MANIFEST"

    return 1
}

################################################################################
# Run all evaluations
################################################################################

FAILED=0

for item in "${CONDITIONS[@]}"; do

    IFS='|' read -r condition level perturb_args <<< "$item"

    ########################################################################
    # Direct Hard PPO
    ########################################################################

    for run_item in "${DIRECT_RUNS[@]}"; do

        IFS='|' read -r seed run <<< "$run_item"

        evaluate_ppo \
            "direct_ppo" \
            "$seed" \
            "$run" \
            "$condition" \
            "$level" \
            "$perturb_args" \
            || FAILED=$((FAILED + 1))
    done

    ########################################################################
    # Visual Curriculum PPO
    ########################################################################

    for run_item in "${VISUAL_RUNS[@]}"; do

        IFS='|' read -r seed run <<< "$run_item"

        evaluate_ppo \
            "visual_curriculum" \
            "$seed" \
            "$run" \
            "$condition" \
            "$level" \
            "$perturb_args" \
            || FAILED=$((FAILED + 1))
    done

    ########################################################################
    # Classical controllers
    ########################################################################

    for seed in "${SEEDS[@]}"; do

        evaluate_classical \
            "2d" \
            "$seed" \
            "$condition" \
            "$level" \
            "$perturb_args" \
            || FAILED=$((FAILED + 1))

        evaluate_classical \
            "3d" \
            "$seed" \
            "$condition" \
            "$level" \
            "$perturb_args" \
            || FAILED=$((FAILED + 1))
    done
done

################################################################################
# Parse logs
################################################################################

python - "$OUT" <<'PY'
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd


out_dir = Path(sys.argv[1])
log_dir = out_dir / "logs"

methods = [
    "direct_ppo",
    "visual_curriculum",
    "classical_2d",
    "classical_3d",
]

method_names = {
    "direct_ppo": "Direct PPO",
    "visual_curriculum": "Visual Curriculum PPO",
    "classical_2d": "Classical Servo 2D",
    "classical_3d": "Classical Servo 3D",
}

conditions = [
    ("clean", "0.00"),
    ("action_noise", "0.05"),
    ("action_noise", "0.10"),
    ("action_noise", "0.20"),
    ("visual_noise", "0.05"),
    ("visual_noise", "0.10"),
    ("visual_noise", "0.20"),
    ("dropout", "0.05"),
    ("dropout", "0.10"),
    ("dropout", "0.20"),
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
    "completed": r"Completed episodes\s*:\s*([0-9]+)",
}

rows = []

for method in methods:

    for condition, level in conditions:

        for seed in range(5):

            path = (
                log_dir
                / f"{method}_{condition}_{level}_seed{seed}.log"
            )

            if not path.exists():
                print(f"[WARNING] Missing: {path}")
                continue

            text = path.read_text(errors="replace")

            row = {
                "method": method,
                "method_name": method_names[method],
                "condition": condition,
                "level": float(level),
                "seed": seed,
            }

            valid = True

            for key, pattern in patterns.items():

                match = re.search(pattern, text)

                if match is None:
                    print(
                        f"[WARNING] Could not parse "
                        f"{key}: {path}"
                    )
                    valid = False
                    break

                if key in {"died", "timeout", "completed"}:
                    row[key] = int(match.group(1))
                else:
                    row[key] = float(match.group(1))

            if not valid:
                continue

            # Correct episode-level survival.
            row["survival_rate"] = (
                row["timeout"] / row["completed"]
            )

            rows.append(row)

raw = pd.DataFrame(rows)

if raw.empty:
    raise SystemExit("No valid logs parsed.")

raw.to_csv(
    out_dir / "robustness_raw.csv",
    index=False,
)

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

    for condition, level_string in conditions:

        level = float(level_string)

        group = raw[
            (raw.method == method)
            & (raw.condition == condition)
            & (raw.level == level)
        ]

        if group.empty:
            continue

        result = {
            "method": method,
            "method_name": method_names[method],
            "condition": condition,
            "level": level,
            "num_runs": len(group),
        }

        for metric in metrics:
            result[f"{metric}_mean"] = group[metric].mean()
            result[f"{metric}_std"] = group[metric].std(ddof=1)

        summary_rows.append(result)

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    out_dir / "robustness_summary.csv",
    index=False,
)

################################################################################
# Strongest perturbation only: compact paper table
################################################################################

paper_rows = []

for method in methods:

    for condition, level in [
        ("clean", 0.0),
        ("action_noise", 0.20),
        ("visual_noise", 0.20),
        ("dropout", 0.20),
    ]:

        row = summary[
            (summary.method == method)
            & (summary.condition == condition)
            & (summary.level == level)
        ]

        if row.empty:
            continue

        paper_rows.append(row.iloc[0].to_dict())

paper = pd.DataFrame(paper_rows)

paper.to_csv(
    out_dir / "robustness_paper_table.csv",
    index=False,
)

################################################################################
# Degradation from clean at level 0.20
################################################################################

degradation_rows = []

for method in methods:

    clean = summary[
        (summary.method == method)
        & (summary.condition == "clean")
    ].iloc[0]

    for condition in [
        "action_noise",
        "visual_noise",
        "dropout",
    ]:

        stressed = summary[
            (summary.method == method)
            & (summary.condition == condition)
            & (summary.level == 0.20)
        ].iloc[0]

        degradation_rows.append(
            {
                "method": method,
                "method_name": method_names[method],
                "condition": condition,
                "reward_change_percent":
                    100.0
                    * (
                        stressed.reward_mean
                        - clean.reward_mean
                    )
                    / abs(clean.reward_mean),
                "success_change":
                    stressed.success_rate_mean
                    - clean.success_rate_mean,
                "survival_change":
                    stressed.survival_rate_mean
                    - clean.survival_rate_mean,
                "center_error_change":
                    stressed.center_error_mean
                    - clean.center_error_mean,
                "depth_error_change":
                    stressed.depth_error_mean
                    - clean.depth_error_mean,
            }
        )

degradation = pd.DataFrame(degradation_rows)

degradation.to_csv(
    out_dir / "robustness_degradation.csv",
    index=False,
)

print()
print("=" * 100)
print("FINAL ROBUSTNESS SUMMARY")
print("=" * 100)

print(
    summary[
        [
            "method_name",
            "condition",
            "level",
            "reward_mean",
            "center_error_mean",
            "depth_error_mean",
            "success_rate_mean",
            "survival_rate_mean",
        ]
    ].to_string(index=False)
)

print()
print("Outputs:")
print(out_dir / "robustness_raw.csv")
print(out_dir / "robustness_summary.csv")
print(out_dir / "robustness_paper_table.csv")
print(out_dir / "robustness_degradation.csv")
PY

################################################################################
# Finish
################################################################################

echo
echo "========================================================================"
echo "FINAL ROBUSTNESS EVALUATION COMPLETE"
echo "========================================================================"
echo "Failed evaluations: $FAILED"
echo "Output: $OUT"
echo

if [ "$FAILED" -eq 0 ]; then
    echo "All 200 evaluations completed successfully."
    exit 0
else
    echo "Run this same script again."
    echo "Completed evaluations will be skipped."
    exit 1
fi
