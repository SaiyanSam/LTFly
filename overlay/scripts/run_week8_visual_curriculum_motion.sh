#!/usr/bin/env bash

################################################################################
# Visual Curriculum PPO
# Zero-shot hard moving-target evaluation
#
# Conditions:
#   1. Static
#   2. Fast lateral sine
#   3. Hard helix
#
# 5 trained seeds × 3 conditions = 15 evaluations
#
# Evaluation protocol matches the existing PPO/PID hard-motion benchmark.
################################################################################

set -u
set -o pipefail

cd "$HOME/IsaacLab" || exit 1

TASK="Isaac-Quadcopter-Direct-v0"

EVALUATOR="scripts/reinforcement_learning/rsl_rl/evaluate.py"

BASE="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct"

OUT="$BASE/week8_ltfly_strengthening/moving_target_hard_visual_curriculum"
LOG_DIR="$OUT/logs"

NUM_ENVS=50
NUM_EPISODES=200
MAX_RETRIES=3

mkdir -p "$LOG_DIR"

MANIFEST="$OUT/evaluation_manifest.csv"

echo \
"method,condition,seed,run,checkpoint,log_file,status" \
> "$MANIFEST"

################################################################################
# Visual Curriculum runs
################################################################################

RUNS=(
    "0|2026-06-11_17-09-44"
    "1|2026-06-11_18-45-30"
    "2|2026-06-11_20-24-58"
    "3|2026-06-11_22-05-11"
    "4|2026-06-11_23-41-41"
)

################################################################################
# Hard moving-target benchmark
################################################################################

MOTIONS=(
    "static|env.target_motion_mode=static"

    "lateral_sine|env.target_motion_mode=lateral_sine env.target_motion_frequency_hz=0.25 env.target_motion_lateral_amplitude=0.60"

    "helix|env.target_motion_mode=helix env.target_motion_frequency_hz=0.25 env.target_motion_depth_amplitude=0.45 env.target_motion_lateral_amplitude=0.60 env.target_motion_vertical_amplitude=0.35"
)

################################################################################
# Shared held-out evaluation geometry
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
# Evaluate one checkpoint
################################################################################

evaluate_run() {
    local seed="$1"
    local run="$2"
    local condition="$3"
    local motion_override_string="$4"

    local method="visual_curriculum"
    local checkpoint="$BASE/$run/model_300.pt"

    local prefix="${method}_${condition}_seed${seed}"
    local log_file="$LOG_DIR/${prefix}.log"
    local done_file="$LOG_DIR/${prefix}.done"

    if [ ! -f "$checkpoint" ]; then
        echo "[MISSING] $checkpoint"

        echo \
"$method,$condition,$seed,$run,$checkpoint,$log_file,missing_checkpoint" \
        >> "$MANIFEST"

        return 1
    fi

    ########################################################################
    # Verify this really is a Visual Curriculum checkpoint
    ########################################################################

    local env_yaml="$BASE/$run/params/env.yaml"
    local agent_yaml="$BASE/$run/params/agent.yaml"

    if [ ! -f "$env_yaml" ] || [ ! -f "$agent_yaml" ]; then
        echo "[ERROR] Missing params for $run"
        return 1
    fi

    local adaptive
    local dynamics
    local stored_seed

    adaptive=$(
        grep "^adaptive_curriculum:" "$env_yaml" \
        | awk '{print $2}'
    )

    dynamics=$(
        grep "^use_dynamics_curriculum:" "$env_yaml" \
        | awk '{print $2}'
    )

    stored_seed=$(
        grep "^seed:" "$agent_yaml" \
        | head -1 \
        | awk '{print $2}'
    )

    if [ "$adaptive" != "true" ] ||
       [ "$dynamics" != "false" ]; then

        echo "[ERROR] $run is not Visual Curriculum."
        echo "adaptive_curriculum=$adaptive"
        echo "use_dynamics_curriculum=$dynamics"

        return 1
    fi

    if [ "$stored_seed" != "$seed" ]; then
        echo "[ERROR] Seed mismatch for $run."
        echo "Expected seed : $seed"
        echo "Stored seed   : $stored_seed"

        return 1
    fi

    ########################################################################
    # Resume support
    ########################################################################

    if [ -f "$done_file" ] &&
       grep -q "Visual-Servo Evaluation Results" "$log_file" &&
       grep -q "Mean success rate" "$log_file"; then

        echo "[SKIP] Visual Curriculum | $condition | seed $seed"

        echo \
"$method,$condition,$seed,$run,$checkpoint,$log_file,completed_existing" \
        >> "$MANIFEST"

        return 0
    fi

    local -a motion_overrides=()

    read -r -a motion_overrides <<< "$motion_override_string"

    local attempt
    local exit_code

    for attempt in $(seq 1 "$MAX_RETRIES"); do

        echo
        echo "======================================================================"
        echo "Method    : Visual Curriculum"
        echo "Condition : $condition"
        echo "Seed      : $seed"
        echo "Run       : $run"
        echo "Attempt   : $attempt/$MAX_RETRIES"
        echo "======================================================================"

        python "$EVALUATOR" \
            --task "$TASK" \
            --checkpoint "$checkpoint" \
            --num_envs "$NUM_ENVS" \
            --num_eval_episodes "$NUM_EPISODES" \
            --seed "$seed" \
            --enable_cameras \
            "${COMMON_TARGET_ARGS[@]}" \
            "${motion_overrides[@]}" \
            --headless \
            > "$log_file" 2>&1

        exit_code=$?

        if [ "$exit_code" -eq 0 ] &&
           grep -q "Visual-Servo Evaluation Results" "$log_file" &&
           grep -q "Mean success rate" "$log_file"; then

            touch "$done_file"

            echo \
"$method,$condition,$seed,$run,$checkpoint,$log_file,completed" \
            >> "$MANIFEST"

            echo "[SUCCESS] Visual Curriculum | $condition | seed $seed"

            return 0
        fi

        echo "[WARN] Failed: Visual Curriculum | $condition | seed $seed"

        if [ "$attempt" -lt "$MAX_RETRIES" ]; then
            pkill -f "isaac-sim" 2>/dev/null || true
            pkill -f "kit" 2>/dev/null || true
            sleep 10
        fi
    done

    echo \
"$method,$condition,$seed,$run,$checkpoint,$log_file,failed" \
    >> "$MANIFEST"

    return 1
}

################################################################################
# Run 15 evaluations
################################################################################

FAILED=0

for motion in "${MOTIONS[@]}"; do

    IFS='|' read -r condition motion_overrides <<< "$motion"

    for item in "${RUNS[@]}"; do

        IFS='|' read -r seed run <<< "$item"

        evaluate_run \
            "$seed" \
            "$run" \
            "$condition" \
            "$motion_overrides" \
            || FAILED=$((FAILED + 1))
    done
done

################################################################################
# Parse logs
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

conditions = [
    "static",
    "lateral_sine",
    "helix",
]

condition_names = {
    "static": "Static",
    "lateral_sine": "Fast Lateral Sine",
    "helix": "Hard Helix",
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

for condition in conditions:
    for seed in range(5):

        log_file = (
            log_dir
            / f"visual_curriculum_{condition}_seed{seed}.log"
        )

        if not log_file.exists():
            print(f"[WARNING] Missing log: {log_file}")
            continue

        text = log_file.read_text(errors="replace")

        row = {
            "method": "visual_curriculum",
            "method_name": "Visual Curriculum PPO",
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
                    f"[WARNING] Could not parse "
                    f"{metric}: {log_file}"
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

            # Episode-level survival = fraction of completed episodes
            # that reached timeout rather than terminating by death.
            row["survival_rate"] = (
                row["timeout"]
                / row["completed_episodes"]
            )

            rows.append(row)

if not rows:
    raise SystemExit(
        "No valid Visual Curriculum logs were parsed."
    )

raw_df = pd.DataFrame(rows)

condition_order = {
    "static": 0,
    "lateral_sine": 1,
    "helix": 2,
}

raw_df["_order"] = raw_df["condition"].map(condition_order)

raw_df = (
    raw_df
    .sort_values(["_order", "seed"])
    .drop(columns=["_order"])
)

raw_path = out_dir / "visual_curriculum_motion_raw.csv"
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

for condition in conditions:

    group = raw_df[
        raw_df["condition"] == condition
    ]

    if group.empty:
        continue

    row = {
        "method": "visual_curriculum",
        "method_name": "Visual Curriculum PPO",
        "condition": condition,
        "condition_name": condition_names[condition],
        "num_runs": len(group),
    }

    for metric in metrics:
        row[f"{metric}_mean"] = group[metric].mean()
        row[f"{metric}_std"] = group[metric].std(ddof=1)

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

summary_df["_order"] = summary_df["condition"].map(
    condition_order
)

summary_df = (
    summary_df
    .sort_values("_order")
    .drop(columns=["_order"])
)

summary_path = (
    out_dir
    / "visual_curriculum_motion_summary.csv"
)

summary_df.to_csv(summary_path, index=False)

################################################################################
# Static -> Hard Helix degradation
################################################################################

static = summary_df[
    summary_df["condition"] == "static"
].iloc[0]

helix = summary_df[
    summary_df["condition"] == "helix"
].iloc[0]

degradation = pd.DataFrame(
    [
        {
            "method": "visual_curriculum",
            "method_name": "Visual Curriculum PPO",
            "reward_change":
                helix["reward_mean"]
                - static["reward_mean"],
            "reward_change_percent":
                100.0
                * (
                    helix["reward_mean"]
                    - static["reward_mean"]
                )
                / abs(static["reward_mean"]),
            "center_error_change":
                helix["center_error_mean"]
                - static["center_error_mean"],
            "depth_error_change":
                helix["depth_error_mean"]
                - static["depth_error_mean"],
            "survival_change":
                helix["survival_rate_mean"]
                - static["survival_rate_mean"],
            "success_change":
                helix["success_rate_mean"]
                - static["success_rate_mean"],
        }
    ]
)

degradation_path = (
    out_dir
    / "visual_curriculum_motion_degradation.csv"
)

degradation.to_csv(
    degradation_path,
    index=False,
)

################################################################################
# LaTeX rows
################################################################################

def mean_std(row, metric, digits):

    mean = float(row[f"{metric}_mean"])
    std = float(row[f"{metric}_std"])

    return (
        f"{mean:.{digits}f} "
        f"$\\pm$ "
        f"{std:.{digits}f}"
    )


latex_rows = []

for _, row in summary_df.iterrows():

    latex_rows.append(
        "{} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
            "Visual Curriculum PPO",
            row["condition_name"],
            mean_std(row, "reward", 2),
            mean_std(row, "episode_length", 1),
            mean_std(row, "center_error", 4),
            mean_std(row, "depth_error", 4),
            mean_std(row, "visible_rate", 5),
            mean_std(row, "success_rate", 4),
        )
    )

latex_path = (
    out_dir
    / "visual_curriculum_motion_rows.tex"
)

latex_path.write_text(
    "\n".join(latex_rows) + "\n"
)

################################################################################
# Print results
################################################################################

print()
print("=" * 90)
print("VISUAL CURRICULUM HARD-MOTION RESULTS")
print("=" * 90)
print()

display_columns = [
    "condition_name",
    "num_runs",
    "reward_mean",
    "episode_length_mean",
    "center_error_mean",
    "depth_error_mean",
    "visible_rate_mean",
    "success_rate_mean",
    "survival_rate_mean",
]

print(
    summary_df[
        display_columns
    ].to_string(index=False)
)

print()
print("Static -> Hard Helix degradation")
print("--------------------------------")
print(
    degradation.to_string(index=False)
)

print()
print("Files:")
print(f"Raw CSV      : {raw_path}")
print(f"Summary CSV  : {summary_path}")
print(f"Degradation  : {degradation_path}")
print(f"LaTeX rows   : {latex_path}")
PY

################################################################################
# Final report
################################################################################

echo
echo "========================================================================"
echo "VISUAL CURRICULUM MOVING-TARGET EVALUATION FINISHED"
echo "========================================================================"
echo
echo "Failed evaluations: $FAILED"
echo
echo "Output:"
echo "$OUT"
echo

if [ "$FAILED" -eq 0 ]; then
    echo "All 15 evaluations completed successfully."
    exit 0
else
    echo "Run the same script again."
    echo "Completed evaluations will be skipped."
    exit 1
fi
