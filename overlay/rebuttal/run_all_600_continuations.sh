#!/usr/bin/env bash
set -euo pipefail

cd ~/IsaacLab

ROOT="$HOME/IsaacLab/logs/rsl_rl/quadcopter_direct"
REBUTTAL_RUN_DIR="$ROOT/rebuttal"
STATUS_DIR="$HOME/IsaacLab/rebuttal/continuation_600_status"
LOG_DIR="$HOME/IsaacLab/rebuttal/continuation_600_logs"

mkdir -p "$REBUTTAL_RUN_DIR" "$STATUS_DIR" "$LOG_DIR"

# ============================================================
# Canonical submitted Week-6 runs
# ============================================================

METHODS=(
    Direct Direct Direct Direct Direct
    Visual Visual Visual Visual Visual
    Dynamics Dynamics Dynamics Dynamics Dynamics
    Joint Joint Joint Joint Joint
)

SEEDS=(
    0 1 2 3 4
    0 1 2 3 4
    0 1 2 3 4
    0 1 2 3 4
)

RUNS=(
    # Direct
    2026-06-11_16-47-07
    2026-06-11_18-23-01
    2026-06-11_19-53-44
    2026-06-11_21-42-21
    2026-06-11_23-19-19

    # Visual
    2026-06-11_17-09-44
    2026-06-11_18-45-30
    2026-06-11_20-24-58
    2026-06-11_22-05-11
    2026-06-11_23-41-41

    # Dynamics
    2026-06-11_17-37-24
    2026-06-11_19-08-09
    2026-06-11_20-53-15
    2026-06-11_22-28-19
    2026-06-12_00-04-28

    # Joint
    2026-06-11_17-59-53
    2026-06-11_19-30-56
    2026-06-11_21-19-24
    2026-06-11_22-56-01
    2026-06-12_00-26-57
)

curriculum_mode() {
    case "$1" in
        Direct)
            echo "visual_direct_hard"
            ;;
        Visual)
            echo "visual_adaptive_scheduled"
            ;;
        Dynamics)
            echo "dynamics_adaptive_scheduled"
            ;;
        Joint)
            echo "joint_adaptive_scheduled"
            ;;
        *)
            echo "[ERROR] Unknown method: $1" >&2
            exit 1
            ;;
    esac
}

echo "============================================================"
echo "Learning to Fly — 300 -> 600 rebuttal continuation"
echo "============================================================"
echo "Start time : $(date)"
echo "Runs       : ${#RUNS[@]}"
echo "GPU        : ${CUDA_VISIBLE_DEVICES:-default}"
echo

# ============================================================
# PRE-FLIGHT: verify every submitted model_300.pt exists
# ============================================================

echo "[PRE-FLIGHT] Checking all canonical checkpoints..."

missing=0

for i in "${!RUNS[@]}"; do
    method="${METHODS[$i]}"
    seed="${SEEDS[$i]}"
    run="${RUNS[$i]}"
    ckpt="$ROOT/$run/model_300.pt"

    if [[ ! -f "$ckpt" ]]; then
        echo "[MISSING] $method seed=$seed : $ckpt"
        missing=$((missing + 1))
    else
        echo "[OK] $method seed=$seed : $run/model_300.pt"
    fi
done

if [[ "$missing" -ne 0 ]]; then
    echo
    echo "[ERROR] $missing checkpoint(s) missing."
    echo "No training was started."
    exit 1
fi

echo
echo "[PRE-FLIGHT PASSED] All 20 model_300.pt files exist."
echo

# ============================================================
# RUN ALL CONTINUATIONS SEQUENTIALLY
# ============================================================

TOTAL="${#RUNS[@]}"

for i in "${!RUNS[@]}"; do

    method="${METHODS[$i]}"
    seed="${SEEDS[$i]}"
    run="${RUNS[$i]}"
    mode="$(curriculum_mode "$method")"

    method_lower="$(echo "$method" | tr '[:upper:]' '[:lower:]')"

    name="rebuttal600_${method_lower}_seed${seed}_from300"
    done_file="$STATUS_DIR/${name}.done"
    log_file="$LOG_DIR/${name}.log"

    number=$((i + 1))

    echo
    echo "============================================================"
    echo "RUN $number / $TOTAL"
    echo "Method          : $method"
    echo "Seed            : $seed"
    echo "Original run    : $run"
    echo "Checkpoint      : model_300.pt"
    echo "Curriculum mode : $mode"
    echo "Target          : iteration 600"
    echo "Run name        : $name"
    echo "Start           : $(date)"
    echo "============================================================"

    if [[ -f "$done_file" ]]; then
        echo "[SKIP] Completion marker already exists:"
        echo "       $done_file"
        continue
    fi

    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
        --task Isaac-Quadcopter-Direct-v0 \
        --headless \
        --enable_cameras \
        --num_envs 64 \
        --seed "$seed" \
        --resume \
        --load_run "$run" \
        --checkpoint model_300.pt \
        --curriculum_mode "$mode" \
        --max_iterations 600 \
        --ltf_experience \
        --run_name "$name" \
        2>&1 | tee "$log_file"

    # --------------------------------------------------------
    # Sanity checks on completed log
    # --------------------------------------------------------

    if ! grep -q "Resume checkpoint represents global iteration 300" "$log_file"; then
        echo "[ERROR] Resume verification missing for $name"
        exit 1
    fi

    if ! grep -q "Experienced continuation: iteration 300 -> 600" "$log_file"; then
        echo "[ERROR] 300 -> 600 continuation verification missing for $name"
        exit 1
    fi

    if ! grep -q "Iteration 600/600" "$log_file"; then
        echo "[ERROR] Final iteration 600/600 not found for $name"
        exit 1
    fi

    if ! grep -q "progress=1.000" "$log_file"; then
        echo "[ERROR] p=1.0 verification missing for $name"
        exit 1
    fi

    # --------------------------------------------------------
    # Move the completed IsaacLab run into the rebuttal folder.
    # Original submitted runs remain untouched in ROOT.
    # --------------------------------------------------------

    generated_dir="$(
        find "$ROOT"             -maxdepth 1             -mindepth 1             -type d             -name "*_${name}"             -printf "%T@ %p\n"         | sort -nr         | head -1         | cut -d' ' -f2-
    )"

    if [[ -z "$generated_dir" || ! -d "$generated_dir" ]]; then
        echo "[ERROR] Could not locate generated run directory for $name"
        exit 1
    fi

    generated_base="$(basename "$generated_dir")"
    destination="$REBUTTAL_RUN_DIR/$generated_base"

    if [[ -e "$destination" ]]; then
        echo "[ERROR] Destination already exists:"
        echo "        $destination"
        exit 1
    fi

    mv "$generated_dir" "$destination"

    if [[ ! -f "$destination/model_600.pt" ]]; then
        echo "[ERROR] model_600.pt missing after move:"
        echo "        $destination"
        exit 1
    fi

    echo "[ARCHIVED] $destination"

    touch "$done_file"

    echo
    echo "[DONE] $method seed=$seed"
    echo "End: $(date)"
done

echo
echo "============================================================"
echo "ALL CONTINUATIONS COMPLETE"
echo "Finished: $(date)"
echo "============================================================"
echo
echo "Done markers:"
ls -1 "$STATUS_DIR"/*.done 2>/dev/null || true
