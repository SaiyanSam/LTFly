#!/usr/bin/env bash
set -uo pipefail

ROOT="$HOME/IsaacLab"
BASE="$ROOT/logs/rsl_rl/quadcopter_direct"
REB="$ROOT/rebuttal"

OUT="$REB/rollout_300_vs_600"
LOGS="$OUT/logs"
STATUS="$OUT/status"

mkdir -p "$LOGS" "$STATUS"

TASK="Isaac-Quadcopter-Direct-v0"
NUM_ENVS=50
NUM_EPISODES=1000

RUNS=(
"Direct,0,2026-06-11_16-47-07,direct"
"Visual,0,2026-06-11_17-09-44,visual"
"Dynamics,0,2026-06-11_17-37-24,dynamics"
"Joint,0,2026-06-11_17-59-53,joint"

"Direct,1,2026-06-11_18-23-01,direct"
"Visual,1,2026-06-11_18-45-30,visual"
"Dynamics,1,2026-06-11_19-08-09,dynamics"
"Joint,1,2026-06-11_19-30-56,joint"

"Direct,2,2026-06-11_19-53-44,direct"
"Visual,2,2026-06-11_20-24-58,visual"
"Dynamics,2,2026-06-11_20-53-15,dynamics"
"Joint,2,2026-06-11_21-19-24,joint"

"Direct,3,2026-06-11_21-42-21,direct"
"Visual,3,2026-06-11_22-05-11,visual"
"Dynamics,3,2026-06-11_22-28-19,dynamics"
"Joint,3,2026-06-11_22-56-01,joint"

"Direct,4,2026-06-11_23-19-19,direct"
"Visual,4,2026-06-11_23-41-41,visual"
"Dynamics,4,2026-06-12_00-04-28,dynamics"
"Joint,4,2026-06-12_00-26-57,joint"
)

echo "=============================================="
echo "300 vs 600 independent rollout evaluation"
echo "Task        : $TASK"
echo "Num envs    : $NUM_ENVS"
echo "Episodes    : $NUM_EPISODES"
echo "Total jobs  : 40"
echo "=============================================="

for item in "${RUNS[@]}"; do

    IFS=',' read -r METHOD SEED ORIGINAL SLUG <<< "$item"

    CKPT300="$BASE/$ORIGINAL/model_300.pt"

    MATCHES=(
        "$BASE/rebuttal/"*"_rebuttal600_${SLUG}_seed${SEED}_from300"
    )

    FOUND=()
    for x in "${MATCHES[@]}"; do
        [[ -d "$x" ]] && FOUND+=("$x")
    done

    if [[ "${#FOUND[@]}" -ne 1 ]]; then
        echo "[ERROR] $METHOD seed $SEED: expected one continuation dir, found ${#FOUND[@]}"
        printf '  %s\n' "${FOUND[@]}"
        exit 1
    fi

    CONT_DIR="${FOUND[0]}"
    CKPT600="$CONT_DIR/model_600.pt"

    for ITER in 300 600; do

        if [[ "$ITER" == "300" ]]; then
            CKPT="$CKPT300"
        else
            CKPT="$CKPT600"
        fi

        JOB="${SLUG}_seed${SEED}_model${ITER}"
        LOG="$LOGS/${JOB}.log"
        DONE="$STATUS/${JOB}.done"

        if [[ -f "$DONE" ]]; then
            echo "[SKIP] $JOB already complete"
            continue
        fi

        if [[ ! -f "$CKPT" ]]; then
            echo "[ERROR] Missing checkpoint: $CKPT"
            exit 1
        fi

        echo
        echo "=============================================="
        echo "Evaluating $METHOD seed $SEED model_$ITER"
        echo "Checkpoint: $CKPT"
        echo "=============================================="

        if "$ROOT/isaaclab.sh" -p \
            scripts/reinforcement_learning/rsl_rl/evaluate.py \
            --task "$TASK" \
            --headless \
            --enable_cameras \
            --checkpoint "$CKPT" \
            --num_envs "$NUM_ENVS" \
            --num_eval_episodes "$NUM_EPISODES" \
            --seed "$SEED" \
            --curriculum_progress 1.0 \
            > "$LOG" 2>&1
        then

            if grep -q "Completed episodes       : 1000" "$LOG" \
               && grep -q "Mean reward" "$LOG" \
               && grep -q "Mean success rate" "$LOG"
            then
                touch "$DONE"
                echo "[OK] $JOB"
            else
                echo "[ERROR] Validation failed: $JOB"
                tail -80 "$LOG"
                exit 1
            fi

        else
            echo "[ERROR] Evaluation failed: $JOB"
            tail -80 "$LOG"
            exit 1
        fi

    done
done

echo
echo "=============================================="
echo "All rollout evaluations complete."
echo "Done count:"
find "$STATUS" -name '*.done' | wc -l
echo "=============================================="
