#!/usr/bin/env bash

set -u
set -o pipefail

cd "$HOME/IsaacLab" || exit 1

SCRIPT="scripts/reinforcement_learning/rsl_rl/evaluate_classical_servo.py"

OUT="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct/week8_ltfly_strengthening/pid_baseline"
LOG_DIR="$OUT/logs"

mkdir -p "$LOG_DIR"

SEEDS=(0 1 2 3 4)
NUM_ENVS=50
NUM_EPISODES=200
MAX_RETRIES=3

MANIFEST="$OUT/evaluation_manifest.csv"

echo "controller,seed,log_file,status" > "$MANIFEST"

run_eval() {
    local controller="$1"
    local seed="$2"
    shift 2

    local log_file="$LOG_DIR/${controller}_seed${seed}.log"
    local done_file="$LOG_DIR/${controller}_seed${seed}.done"

    if [ -f "$done_file" ] &&
       grep -q "Classical Visual-Servo Evaluation Results" "$log_file"; then
        echo "[SKIP] $controller seed $seed already completed"
        echo "$controller,$seed,$log_file,completed_existing" >> "$MANIFEST"
        return 0
    fi

    for attempt in $(seq 1 "$MAX_RETRIES"); do
        echo
        echo "=============================================================="
        echo "Controller : $controller"
        echo "Seed       : $seed"
        echo "Attempt    : $attempt/$MAX_RETRIES"
        echo "=============================================================="

        python "$SCRIPT" \
            --task Isaac-Quadcopter-Direct-v0 \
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
            "$@" \
            --headless \
            > "$log_file" 2>&1

        exit_code=$?

        if [ "$exit_code" -eq 0 ] &&
           grep -q "Classical Visual-Servo Evaluation Results" "$log_file"; then
            touch "$done_file"
            echo "$controller,$seed,$log_file,completed" >> "$MANIFEST"
            echo "[SUCCESS] $controller seed $seed"
            return 0
        fi

        echo "[WARN] $controller seed $seed failed"

        if [ "$attempt" -lt "$MAX_RETRIES" ]; then
            pkill -f "isaac-sim" 2>/dev/null || true
            pkill -f "kit" 2>/dev/null || true
            sleep 10
        fi
    done

    echo "$controller,$seed,$log_file,failed" >> "$MANIFEST"
    return 1
}

FAILED=0

# Classical 2D: u, v plus UAV state feedback
for seed in "${SEEDS[@]}"; do
    run_eval "2d" "$seed" \
        || FAILED=$((FAILED + 1))
done

# Classical 3D: frozen Candidate B
for seed in "${SEEDS[@]}"; do
    run_eval "3d" "$seed" \
        --kp_depth 0.05 \
        --kd_depth 0.0 \
        --depth_to_pitch_sign 1 \
        --max_visual_pitch 0.15 \
        || FAILED=$((FAILED + 1))
done

echo
echo "=============================================================="
echo "CLASSICAL SERVO EVALUATION FINISHED"
echo "=============================================================="
echo "Manifest: $MANIFEST"

if [ "$FAILED" -eq 0 ]; then
    echo "All 10 evaluations completed."
    exit 0
else
    echo "$FAILED evaluation(s) failed."
    echo "Run the same script again; completed runs will be skipped."
    exit 1
fi
