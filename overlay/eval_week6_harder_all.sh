#!/usr/bin/env bash
set -e

BASE_LOG_DIR="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct"
OUT_DIR="$BASE_LOG_DIR/harder_eval_model300"
mkdir -p "$OUT_DIR"

TASK="Isaac-Quadcopter-Direct-v0"
NUM_ENVS=200
CKPT="model_300.pt"

OVERRIDES="
env.desired_depth=2.5
env.min_target_depth=2.0
env.max_target_depth=4.0
env.min_lateral_range=0.30
env.max_lateral_range=0.90
env.min_vertical_range=0.15
env.max_vertical_range=0.45
"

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

echo "method,seed,run,checkpoint,log_file,status" > "$OUT_DIR/eval_manifest.csv"

for item in "${RUNS[@]}"; do
    IFS=',' read -r METHOD SEED RUN <<< "$item"

    CKPT_PATH="$BASE_LOG_DIR/$RUN/$CKPT"
    LOG_FILE="$OUT_DIR/${METHOD}_seed${SEED}_${RUN}.txt"

    echo "========================================"
    echo "Evaluating: $METHOD seed $SEED"
    echo "Run       : $RUN"
    echo "Checkpoint: $CKPT_PATH"
    echo "Log       : $LOG_FILE"
    echo "========================================"

    if [ ! -f "$CKPT_PATH" ]; then
        echo "[ERROR] Missing checkpoint: $CKPT_PATH"
        echo "$METHOD,$SEED,$RUN,$CKPT_PATH,$LOG_FILE,missing_checkpoint" >> "$OUT_DIR/eval_manifest.csv"
        continue
    fi

    if python scripts/reinforcement_learning/rsl_rl/play.py \
        --task "$TASK" \
        --headless \
        --enable_cameras \
        --num_envs "$NUM_ENVS" \
        --checkpoint "$CKPT_PATH" \
        $OVERRIDES \
        > "$LOG_FILE" 2>&1; then

        echo "$METHOD,$SEED,$RUN,$CKPT_PATH,$LOG_FILE,success" >> "$OUT_DIR/eval_manifest.csv"
    else
        echo "[WARN] Failed: $METHOD seed $SEED"
        echo "$METHOD,$SEED,$RUN,$CKPT_PATH,$LOG_FILE,failed" >> "$OUT_DIR/eval_manifest.csv"
    fi
done

echo ""
echo "Finished harder evaluation."
echo "Logs saved to: $OUT_DIR"
echo "Manifest: $OUT_DIR/eval_manifest.csv"
