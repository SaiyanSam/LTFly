# LTFly IsaacLab Overlay Manifest

This repository reproduces the Learning to Fly IsaacLab implementation
on top of a fixed upstream IsaacLab version.

## Tested upstream IsaacLab commit

`4df6560e187f2cc66685b41b21b259f4485d0c22`

## Modified upstream IsaacLab files

- `scripts/reinforcement_learning/rsl_rl/train.py`
- `scripts/reinforcement_learning/rsl_rl/play.py`
- `source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter/quadcopter_env.py`

## Added Learning to Fly utilities

The overlay additionally contains:

- evaluation scripts;
- classical visual-servo evaluator;
- Week 6 / Week 8 experiment launchers;
- training-curve and analysis scripts;
- 300-to-600 iteration continuation and convergence tools;
- independent rollout evaluation;
- statistical evaluation;
- learned RGB perception dataset generation;
- YOLO closed-loop evaluation;
- learned-perception analysis utilities.

Generated datasets, logs, checkpoints and experiment outputs are not
stored in the Git repository.

## Reconstruction model

Official IsaacLab at the tested commit

+

the contents of `overlay/`

=

the Learning to Fly IsaacLab implementation.
