#!/usr/bin/env bash

################################################################################
# Week 8 Observation Ablation
# Learning to Fly — ICVGIP 2026
#
# New training:
#   1. No Depth          — 5 seeds
#   2. No Proprioception — 5 seeds
#   3. State Only        — 5 seeds
#
# Full 12D reference:
#   Uses the existing five-seed visual_direct_hard results.
################################################################################

set -u
set -o pipefail

cd "$HOME/IsaacLab" || exit 1

TASK="Isaac-Quadcopter-Direct-v0"
NUM_ENVS=64
MAX_ITERATIONS=300
CURRICULUM_MODE="visual_direct_hard"
SEEDS=(0 1 2 3 4)
MAX_RETRIES=3

ROOT_LOG_DIR="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct"
WEEK8_DIR="$ROOT_LOG_DIR/week8_ltfly_strengthening"
ABLATION_DIR="$WEEK8_DIR/obs_ablation"
CONSOLE_DIR="$ABLATION_DIR/console_logs"
STATUS_FILE="$ABLATION_DIR/training_status.tsv"

mkdir -p "$ABLATION_DIR"
mkdir -p "$CONSOLE_DIR"

printf "variant\tseed\tstatus\trun_directory\n" > "$STATUS_FILE"

################################################################################
# Locate an already completed run so the script can be resumed safely.
################################################################################

find_completed_run() {
    local run_name="$1"

    find "$ROOT_LOG_DIR" \
        -maxdepth 1 \
        -type d \
        -name "*_${run_name}" \
        -exec sh -c '
            for run_dir do
                if [ -f "$run_dir/model_300.pt" ]; then
                    printf "%s\n" "$run_dir"
                fi
            done
        ' sh {} + 2>/dev/null | sort | tail -n 1
}

################################################################################
# Run one seed, with retries for occasional native Isaac Sim startup crashes.
################################################################################

run_training() {
    local variant="$1"
    local seed="$2"
    shift 2

    local run_name="week8_obs_${variant}_seed${seed}"
    local console_log="$CONSOLE_DIR/${run_name}.log"
    local completed_dir
    local attempt
    local exit_code

    completed_dir="$(find_completed_run "$run_name")"

    if [ -n "$completed_dir" ]; then
        echo
        echo "======================================================================"
        echo "[SKIP] Already completed: $run_name"
        echo "       $completed_dir/model_300.pt"
        echo "======================================================================"

        printf "%s\t%s\tcompleted_existing\t%s\n" \
            "$variant" "$seed" "$completed_dir" >> "$STATUS_FILE"
        return 0
    fi

    for attempt in $(seq 1 "$MAX_RETRIES"); do
        echo
        echo "======================================================================"
        echo "Variant : $variant"
        echo "Seed    : $seed"
        echo "Attempt : $attempt/$MAX_RETRIES"
        echo "Run     : $run_name"
        echo "======================================================================"

        python scripts/reinforcement_learning/rsl_rl/train.py \
            --task "$TASK" \
            --num_envs "$NUM_ENVS" \
            --max_iterations "$MAX_ITERATIONS" \
            --enable_cameras \
            --curriculum_mode "$CURRICULUM_MODE" \
            --seed "$seed" \
            --run_name "$run_name" \
            --headless \
            env.desired_depth=1.8 \
            env.min_target_depth=1.5 \
            env.max_target_depth=3.0 \
            env.min_lateral_range=0.10 \
            env.max_lateral_range=0.45 \
            env.min_vertical_range=0.05 \
            env.max_vertical_range=0.25 \
            "$@" 2>&1 | tee "$console_log"

        exit_code=${PIPESTATUS[0]}

        if [ "$exit_code" -eq 0 ]; then
            completed_dir="$(find_completed_run "$run_name")"

            if [ -n "$completed_dir" ]; then
                echo "[SUCCESS] $run_name"
                echo "Checkpoint: $completed_dir/model_300.pt"

                printf "%s\t%s\tcompleted\t%s\n" \
                    "$variant" "$seed" "$completed_dir" >> "$STATUS_FILE"
                return 0
            fi

            echo "[WARNING] Command exited successfully, but model_300.pt was not found."
        else
            echo "[WARNING] Training exited with code $exit_code."
        fi

        if [ "$attempt" -lt "$MAX_RETRIES" ]; then
            echo "Cleaning up possible stale Isaac Sim processes before retry..."

            pkill -f "isaac-sim" 2>/dev/null || true
            pkill -f "kit" 2>/dev/null || true

            sleep 10
        fi
    done

    echo "[FAILED] $run_name after $MAX_RETRIES attempts."

    printf "%s\t%s\tfailed\t-\n" \
        "$variant" "$seed" >> "$STATUS_FILE"

    return 1
}

################################################################################
# Run all 15 trainings sequentially.
################################################################################

FAILED_RUNS=0

# ---------------------------------------------------------------------------
# A. No Depth: 11D
# [linear velocity, angular velocity, projected gravity, u, v]
# ---------------------------------------------------------------------------

for seed in "${SEEDS[@]}"; do
    run_training \
        "no_depth" \
        "$seed" \
        env.use_depth=false \
        || FAILED_RUNS=$((FAILED_RUNS + 1))
done

# ---------------------------------------------------------------------------
# B. No Proprioception: 3D
# [u, v, depth]
# ---------------------------------------------------------------------------

for seed in "${SEEDS[@]}"; do
    run_training \
        "no_proprio" \
        "$seed" \
        env.use_linear_velocity=false \
        env.use_angular_velocity=false \
        env.use_projected_gravity=false \
        || FAILED_RUNS=$((FAILED_RUNS + 1))
done

# ---------------------------------------------------------------------------
# C. State Only / No Target Cue: 9D
# [linear velocity, angular velocity, projected gravity]
# ---------------------------------------------------------------------------

for seed in "${SEEDS[@]}"; do
    run_training \
        "state_only" \
        "$seed" \
        env.use_image_offsets=false \
        env.use_depth=false \
        || FAILED_RUNS=$((FAILED_RUNS + 1))
done

################################################################################
# Final report
################################################################################

echo
echo "========================================================================"
echo "OBSERVATION ABLATION TRAINING FINISHED"
echo "========================================================================"
echo
column -t -s $'\t' "$STATUS_FILE" 2>/dev/null || cat "$STATUS_FILE"
echo

if [ "$FAILED_RUNS" -eq 0 ]; then
    echo "All 15 new ablation runs completed successfully."
    echo "Status file: $STATUS_FILE"
    exit 0
else
    echo "$FAILED_RUNS run(s) failed after all retry attempts."
    echo "Re-run this same script: completed model_300 runs will be skipped."
    echo "Status file: $STATUS_FILE"
    exit 1
fi
