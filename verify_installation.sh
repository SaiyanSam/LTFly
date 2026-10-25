#!/usr/bin/env bash

set -euo pipefail

ISAACLAB_DIR="${HOME}/IsaacLab"

echo
echo "============================================================"
echo " Learning to Fly installation verification"
echo "============================================================"
echo


if [[ ! -d "${ISAACLAB_DIR}" ]]; then
    echo "[FAIL] ~/IsaacLab does not exist."
    exit 1
fi


if [[ ! -x "${ISAACLAB_DIR}/isaaclab.sh" ]]; then
    echo "[FAIL] ~/IsaacLab/isaaclab.sh not found/executable."
    exit 1
fi


echo "[PASS] IsaacLab directory found."


REQUIRED_FILES=(
    "scripts/reinforcement_learning/rsl_rl/train.py"
    "scripts/reinforcement_learning/rsl_rl/play.py"
    "scripts/reinforcement_learning/rsl_rl/evaluate.py"
    "scripts/reinforcement_learning/rsl_rl/evaluate_classical_servo.py"
    "source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter/quadcopter_env.py"
    "rebuttal/analyze_convergence_curves.py"
    "rebuttal/learned_perception/evaluate_perception_source.py"
)


for file in "${REQUIRED_FILES[@]}"; do

    if [[ -f "${ISAACLAB_DIR}/${file}" ]]; then
        echo "[PASS] ${file}"
    else
        echo "[FAIL] Missing: ${file}"
        exit 1
    fi

done


echo
echo "[INFO] Checking Python imports..."
echo


cd "${ISAACLAB_DIR}"

./isaaclab.sh -p - <<'PY'
import sys

print("Python:", sys.version)

import torch
print("Torch:", torch.__version__)

import isaaclab
print("IsaacLab import: PASS")

import isaaclab_tasks
print("IsaacLab Tasks import: PASS")

print("Basic Python verification: PASS")
PY


echo
echo "============================================================"
echo " Basic verification PASSED"
echo "============================================================"
echo
