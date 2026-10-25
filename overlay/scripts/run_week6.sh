#!/bin/bash

set -e

TASK="Isaac-Quadcopter-Direct-v0"
NUM_ENVS=64
ITERS=300

SEEDS=(0 1 2 3 4)

for SEED in "${SEEDS[@]}"
do

echo "======================================================="
echo "Seed ${SEED} : Direct Hard"
echo "======================================================="

python scripts/reinforcement_learning/rsl_rl/train.py \
    --task ${TASK} \
    --headless \
    --enable_cameras \
    --num_envs ${NUM_ENVS} \
    --max_iterations ${ITERS} \
    --seed ${SEED} \
    --curriculum_mode visual_direct_hard

echo "======================================================="
echo "Seed ${SEED} : Visual Curriculum"
echo "======================================================="

python scripts/reinforcement_learning/rsl_rl/train.py \
    --task ${TASK} \
    --headless \
    --enable_cameras \
    --num_envs ${NUM_ENVS} \
    --max_iterations ${ITERS} \
    --seed ${SEED} \
    --curriculum_mode visual_adaptive_scheduled

echo "======================================================="
echo "Seed ${SEED} : Dynamics Curriculum"
echo "======================================================="

python scripts/reinforcement_learning/rsl_rl/train.py \
    --task ${TASK} \
    --headless \
    --enable_cameras \
    --num_envs ${NUM_ENVS} \
    --max_iterations ${ITERS} \
    --seed ${SEED} \
    --curriculum_mode dynamics_adaptive_scheduled

echo "======================================================="
echo "Seed ${SEED} : Joint Curriculum"
echo "======================================================="

python scripts/reinforcement_learning/rsl_rl/train.py \
    --task ${TASK} \
    --headless \
    --enable_cameras \
    --num_envs ${NUM_ENVS} \
    --max_iterations ${ITERS} \
    --seed ${SEED} \
    --curriculum_mode joint_adaptive_scheduled

done

echo ""
echo "======================================================="
echo "ALL WEEK-6 CURRICULUM EXPERIMENTS FINISHED"
echo "======================================================="
