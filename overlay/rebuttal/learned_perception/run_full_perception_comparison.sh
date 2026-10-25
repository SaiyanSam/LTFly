#!/usr/bin/env bash
set -uo pipefail

cd "$HOME/IsaacLab"

EVAL="rebuttal/learned_perception/evaluate_perception_source.py"

YOLO_MODEL="$HOME/IsaacLab/rebuttal/learned_perception/checkpoints/yolo11n_smoke500_best.pt"

OUT_ROOT="$HOME/IsaacLab/rebuttal/learned_perception/full_comparison"
LOG_DIR="$OUT_ROOT/logs"
STATUS_DIR="$OUT_ROOT/status"

mkdir -p "$LOG_DIR" "$STATUS_DIR"

NUM_ENVS=50
NUM_EPISODES=1000
YOLO_CONF=0.10
YOLO_IMGSZ=160
ENV_SPACING=20

declare -A CKPT

CKPT[0]="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct/2026-08-03_07-34-55_week8_obs_no_depth_seed0/model_300.pt"
CKPT[1]="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct/2026-08-03_07-56-49_week8_obs_no_depth_seed1/model_300.pt"
CKPT[2]="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct/2026-08-03_08-18-00_week8_obs_no_depth_seed2/model_300.pt"
CKPT[3]="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct/2026-08-03_08-39-12_week8_obs_no_depth_seed3/model_300.pt"
CKPT[4]="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct/2026-08-03_09-00-27_week8_obs_no_depth_seed4/model_300.pt"

run_eval () {
    seed="$1"
    source="$2"

    tag="seed${seed}_${source}"
    logfile="$LOG_DIR/${tag}.log"
    donefile="$STATUS_DIR/${tag}.done"
    failfile="$STATUS_DIR/${tag}.failed"

    if [[ -f "$donefile" ]]; then
        echo "[SKIP] $tag already complete."
        return
    fi

    rm -f "$failfile"

    echo
    echo "============================================================"
    echo "RUNNING: $tag"
    echo "Checkpoint: ${CKPT[$seed]}"
    echo "============================================================"
    echo

    if [[ "$source" == "oracle" ]]; then

        ./isaaclab.sh -p "$EVAL" \
          --task Isaac-Quadcopter-Direct-v0 \
          --headless \
          --enable_cameras \
          --checkpoint "${CKPT[$seed]}" \
          --num_envs "$NUM_ENVS" \
          --num_eval_episodes "$NUM_EPISODES" \
          --seed "$seed" \
          --curriculum_progress 1.0 \
          --visual_source oracle \
          --detector_env_spacing "$ENV_SPACING" \
          env.use_depth=false \
          2>&1 | tee "$logfile"

    else

        ./isaaclab.sh -p "$EVAL" \
          --task Isaac-Quadcopter-Direct-v0 \
          --headless \
          --enable_cameras \
          --checkpoint "${CKPT[$seed]}" \
          --num_envs "$NUM_ENVS" \
          --num_eval_episodes "$NUM_EPISODES" \
          --seed "$seed" \
          --curriculum_progress 1.0 \
          --visual_source yolo \
          --yolo_model "$YOLO_MODEL" \
          --yolo_conf "$YOLO_CONF" \
          --yolo_imgsz "$YOLO_IMGSZ" \
          --detector_env_spacing "$ENV_SPACING" \
          env.use_depth=false \
          2>&1 | tee "$logfile"

    fi

    status=${PIPESTATUS[0]}

    if [[ "$status" -eq 0 ]]; then
        touch "$donefile"
        echo "[DONE] $tag"
    else
        touch "$failfile"
        echo "[FAILED] $tag"
        exit "$status"
    fi
}

for seed in 0 1 2 3 4; do
    run_eval "$seed" oracle
    run_eval "$seed" yolo
done

echo
echo "============================================================"
echo "ALL PERCEPTION COMPARISON RUNS COMPLETE"
echo "============================================================"

echo -n "Done markers: "
find "$STATUS_DIR" -name '*.done' | wc -l

echo -n "Failed markers: "
find "$STATUS_DIR" -name '*.failed' | wc -l
