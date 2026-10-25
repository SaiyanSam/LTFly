#!/usr/bin/env bash
set -e

BASE="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct"
OUT="$BASE/harder_eval_model300_evaluate"
mkdir -p "$OUT"

TASK="Isaac-Quadcopter-Direct-v0"
NUM_ENVS=50
NUM_EVAL_EPISODES=200

RUNS=(
"Direct,0,2026-06-11_16-47-07"
"Visual,0,2026-06-11_17-09-44"
"Dynamics,0,2026-06-11_17-37-24"
"Joint,0,2026-06-11_17-59-53"

"Direct,1,2026-06-11_18-23-01"
"Visual,1,2026-06-11_18-45-30"
"Dynamics,1,2026-06-11_19-08-09"
"Joint,1,2026-06-11_19-30-56"

"Direct,2,2026-06-11_19-53-44"
"Visual,2,2026-06-11_20-24-58"
"Dynamics,2,2026-06-11_20-53-15"
"Joint,2,2026-06-11_21-19-24"

"Direct,3,2026-06-11_21-42-21"
"Visual,3,2026-06-11_22-05-11"
"Dynamics,3,2026-06-11_22-28-19"
"Joint,3,2026-06-11_22-56-01"

"Direct,4,2026-06-11_23-19-19"
"Visual,4,2026-06-11_23-41-41"
"Dynamics,4,2026-06-12_00-04-28"
"Joint,4,2026-06-12_00-26-57"
)

echo "method,seed,run,status" > "$OUT/eval_manifest.csv"

for item in "${RUNS[@]}"; do

    IFS=',' read -r METHOD SEED RUN <<< "$item"

    CKPT="$BASE/$RUN/model_300.pt"

    LOG="$OUT/${METHOD}_seed${SEED}.log"

    echo "========================================"
    echo "Evaluating $METHOD  Seed $SEED"
    echo "Run : $RUN"
    echo "========================================"

    if python scripts/reinforcement_learning/rsl_rl/evaluate.py \
        --task "$TASK" \
        --headless \
        --enable_cameras \
        --resume \
        --load_run "$RUN" \
        --checkpoint "$CKPT" \
        --num_envs "$NUM_ENVS" \
        --num_eval_episodes "$NUM_EVAL_EPISODES" \
        env.desired_depth=2.5 \
        env.min_target_depth=2.0 \
        env.max_target_depth=4.0 \
        env.min_lateral_range=0.30 \
        env.max_lateral_range=0.90 \
        env.min_vertical_range=0.15 \
        env.max_vertical_range=0.45 \
        > "$LOG" 2>&1
    then
        echo "$METHOD,$SEED,$RUN,success" >> "$OUT/eval_manifest.csv"
    else
        echo "$METHOD,$SEED,$RUN,failed" >> "$OUT/eval_manifest.csv"
        echo "[WARN] Failed $METHOD seed $SEED"
    fi

done

echo
echo "========================================"
echo "Finished!"
echo "Logs:"
echo "$OUT"
echo
echo "Manifest:"
echo "$OUT/eval_manifest.csv"
echo "========================================"
