#!/bin/bash

METHODS=("visual_direct_hard" "visual_fixed" "visual_adaptive")
SEEDS=(0 1 2 3 4)

for METHOD in "${METHODS[@]}"; do
  for SEED in "${SEEDS[@]}"; do

    echo "======================================"
    echo "Training method: $METHOD | seed: $SEED"
    echo "======================================"

    python scripts/reinforcement_learning/rsl_rl/train.py \
      --task Isaac-Quadcopter-Direct-v0 \
      --num_envs 64 \
      --max_iterations 300 \
      --enable_cameras \
      --curriculum_mode $METHOD \
      --seed $SEED \
      --run_name final_${METHOD}_seed_${SEED} \
      env.desired_depth=1.8 \
      env.min_target_depth=1.5 \
      env.max_target_depth=3.0 \
      env.min_lateral_range=0.10 \
      env.max_lateral_range=0.45 \
      env.min_vertical_range=0.05 \
      env.max_vertical_range=0.25 \
      --headless

  done
done
