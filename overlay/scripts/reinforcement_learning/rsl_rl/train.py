# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video in steps.")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent",
    type=str,
    default="rsl_rl_cfg_entry_point",
    help="Name of the RL agent configuration entry point.",
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--max_iterations", type=int, default=None, help="RL policy training iterations.")
parser.add_argument(
    "--distributed",
    action="store_true",
    default=False,
    help="Run training with multiple GPUs or nodes.",
)
parser.add_argument(
    "--export_io_descriptors",
    action="store_true",
    default=False,
    help="Export IO descriptors.",
)
parser.add_argument(
    "--ray-proc-id",
    "-rid",
    type=int,
    default=None,
    help="Automatically configured by Ray integration, otherwise None.",
)

# ---------------------------------------------------------------------
# Learning to Fly: curriculum mode
# ---------------------------------------------------------------------
parser.add_argument(
    "--curriculum_mode",
    type=str,
    default="visual_adaptive_scheduled",
    choices=[
        "visual_direct_hard",
        "visual_fixed",
        "visual_adaptive_scheduled",
        "visual_adaptive",
        "dynamics_fixed",
        "dynamics_adaptive_scheduled",
        "dynamics_adaptive",
        "joint_fixed",
        "joint_adaptive_scheduled",
        "joint_adaptive",
    ],
    help=(
        "Curriculum mode. visual_* changes target placement only; "
        "dynamics_* keeps hard visual targets but schedules control difficulty; "
        "joint_* schedules both visual and dynamics difficulty."
    ),
)

# ---------------------------------------------------------------------
# Learning to Fly: experienced-policy continuation
# ---------------------------------------------------------------------
parser.add_argument(
    "--ltf_experience",
    action="store_true",
    default=False,
    help=(
        "Policy has already traversed its curriculum. "
        "Keep curriculum_progress fixed at the final difficulty p=1.0. "
        "When used together with --resume, --max_iterations is interpreted "
        "as the desired total training iteration."
    ),
)

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")

if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]

    print(
        f"Please install the correct version of RSL-RL.\n"
        f"Existing version is: '{installed_version}' and required version is: '{RSL_RL_VERSION}'.\n"
        f"To install the correct version, run:\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)


"""Rest everything follows."""

import logging
import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
)

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config


logger = logging.getLogger(__name__)

# PLACEHOLDER: Extension template (do not remove this comment)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg: RslRlBaseRunnerCfg,
):
    """Train with RSL-RL agent."""

    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # handle deprecated configurations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # set seed and device
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
        raise ValueError(
            "Distributed training is not supported when using CPU device. "
            "Please use GPU device, e.g. --device cuda."
        )

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)

    print(f"[INFO] Logging experiment in directory: {log_root_path}")

    # specify directory for logging runs
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    print(f"Exact experiment name requested from command line: {log_dir}")

    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"

    log_dir = os.path.join(log_root_path, log_dir)

    # set IO descriptors export flag
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        logger.warning(
            "IO descriptors are only supported for manager based RL environments. "
            "No IO descriptors will be exported."
        )

    # set environment log directory
    env_cfg.log_dir = log_dir

    # ---------------------------------------------------------------------
    # Learning to Fly: configure curriculum axes before env creation
    # ---------------------------------------------------------------------

    visual_curriculum_modes = {
        "visual_fixed",
        "visual_adaptive_scheduled",
        "visual_adaptive",
        "joint_fixed",
        "joint_adaptive_scheduled",
        "joint_adaptive",
    }

    dynamics_curriculum_modes = {
        "dynamics_fixed",
        "dynamics_adaptive_scheduled",
        "dynamics_adaptive",
        "joint_fixed",
        "joint_adaptive_scheduled",
        "joint_adaptive",
    }

    env_cfg.adaptive_curriculum = args_cli.curriculum_mode in visual_curriculum_modes

    if not hasattr(env_cfg, "use_dynamics_curriculum"):
        raise AttributeError(
            "env_cfg has no 'use_dynamics_curriculum'. "
            "Copy the updated Week-6 quadcopter_env.py into "
            "source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter/quadcopter_env.py"
        )

    env_cfg.use_dynamics_curriculum = args_cli.curriculum_mode in dynamics_curriculum_modes

    if args_cli.ltf_experience:
        env_cfg.curriculum_progress = 1.0
    elif args_cli.curriculum_mode == "visual_direct_hard":
        env_cfg.curriculum_progress = 1.0

    # create Isaac environment
    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if args_cli.video else None,
    )

    # convert multi-agent to single-agent if needed
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating new log dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }

        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)

        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    start_time = time.time()

    # wrap environment for RSL-RL
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(
            env,
            agent_cfg.to_dict(),
            log_dir=log_dir,
            device=agent_cfg.device,
        )
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(
            env,
            agent_cfg.to_dict(),
            log_dir=log_dir,
            device=agent_cfg.device,
        )
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")

    # write git state to logs
    runner.add_git_repo_to_log(__file__)

    # load checkpoint if resuming
    start_iteration = 0

    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        runner.load(resume_path)

        if agent_cfg.resume:
            import re

            checkpoint_name = os.path.basename(str(resume_path))
            match = re.fullmatch(r"model_(\d+)\.pt", checkpoint_name)

            if match is not None:
                start_iteration = int(match.group(1))
            elif hasattr(runner, "current_learning_iteration"):
                start_iteration = int(runner.current_learning_iteration)
            else:
                raise RuntimeError(
                    "Unable to determine the iteration represented by the "
                    f"resume checkpoint: {resume_path}"
                )

            print(
                f"[INFO] Resume checkpoint represents global iteration "
                f"{start_iteration}"
            )

    # dump configs
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # ---------------------------------------------------------------------
    # Learning to Fly: curriculum-controlled training loop
    # ---------------------------------------------------------------------

    target_iteration = agent_cfg.max_iterations

    if args_cli.ltf_experience and agent_cfg.resume:
        num_iterations = target_iteration - start_iteration

        if num_iterations <= 0:
            raise ValueError(
                "--max_iterations must be greater than the checkpoint "
                f"iteration when using --experience with --resume. "
                f"Checkpoint={start_iteration}, target={target_iteration}."
            )

        print(
            f"[INFO] Experienced continuation: iteration "
            f"{start_iteration} -> {target_iteration} "
            f"({num_iterations} additional PPO iterations)"
        )
    else:
        # Preserve the exact historical behaviour for all existing training modes.
        num_iterations = agent_cfg.max_iterations

    print("\n==============================")
    print("Starting curriculum training")
    print("==============================")
    print(f"Task            : {args_cli.task}")
    print(f"Curriculum mode : {args_cli.curriculum_mode}")
    print(f"Iterations      : {num_iterations}")
    print(f"Num envs        : {env.num_envs}")
    print(f"Save interval   : {agent_cfg.save_interval}")
    print("==============================\n")

    for it in range(num_iterations):

        if args_cli.ltf_experience and agent_cfg.resume:
            global_it = start_iteration + it + 1
        else:
            global_it = it + 1

        if hasattr(env.unwrapped, "curriculum_progress"):

            if args_cli.curriculum_mode == "visual_direct_hard":
                env.unwrapped.cfg.adaptive_curriculum = False
                env.unwrapped.cfg.use_dynamics_curriculum = False
            
            elif args_cli.curriculum_mode in ["visual_fixed", "visual_adaptive_scheduled", "visual_adaptive"]:
                env.unwrapped.cfg.adaptive_curriculum = True
                env.unwrapped.cfg.use_dynamics_curriculum = False
            
            elif args_cli.curriculum_mode in ["dynamics_fixed", "dynamics_adaptive_scheduled", "dynamics_adaptive"]:
                env.unwrapped.cfg.adaptive_curriculum = False
                env.unwrapped.cfg.use_dynamics_curriculum = True
            
            elif args_cli.curriculum_mode in ["joint_fixed", "joint_adaptive_scheduled", "joint_adaptive"]:
                env.unwrapped.cfg.adaptive_curriculum = True
                env.unwrapped.cfg.use_dynamics_curriculum = True

            if args_cli.ltf_experience:
                # Rebuttal continuation: the policy has already traversed its
                # original curriculum. Continue only at the final difficulty.
                progress = 1.0
                env.unwrapped.curriculum_progress = progress

            elif args_cli.curriculum_mode == "visual_direct_hard":
                progress = 1.0
                env.unwrapped.curriculum_progress = progress

            elif args_cli.curriculum_mode in ["visual_fixed", "dynamics_fixed", "joint_fixed"]:
                if it < int(num_iterations / 8):
                    progress = 0.0
                elif it < int(3.5 * num_iterations / 8):
                    progress = 0.5
                else:
                    progress = 1.0
                env.unwrapped.curriculum_progress = progress

            elif args_cli.curriculum_mode in [
                "visual_adaptive_scheduled",
                "dynamics_adaptive_scheduled",
                "joint_adaptive_scheduled",
            ]:
                #progress = min(1.0, float(it) / float(num_iterations * 0.7))
                progress = min(1.0, 0.3 + float(it) / float(num_iterations * 1.2))
                env.unwrapped.curriculum_progress = progress

            elif args_cli.curriculum_mode in ["visual_adaptive", "dynamics_adaptive", "joint_adaptive"]:
                # do not manually set progress here
                # progress will be updated after each learning iteration
                progress = float(env.unwrapped.curriculum_progress)

            else:
                raise ValueError(f"Unknown curriculum mode: {args_cli.curriculum_mode}")

            msg_parts = [
                f"[Curriculum:{args_cli.curriculum_mode}]",
                (
                    f"Iteration {global_it}/{target_iteration}"
                    if args_cli.ltf_experience and agent_cfg.resume
                    else f"Iteration {it + 1}/{num_iterations}"
                ),
                f"progress={progress:.3f}",
            ]

            if hasattr(env.unwrapped, "_get_curriculum_target_limits"):
                depth_max, lateral_max, vertical_max = env.unwrapped._get_curriculum_target_limits()
                msg_parts.extend([
                    f"depth_max={depth_max:.3f}",
                    f"lateral_max={lateral_max:.3f}",
                    f"vertical_max={vertical_max:.3f}",
                ])

            if hasattr(env.unwrapped, "_get_curriculum_dynamics_limits"):
                (
                    action_limit,
                    moment_scale,
                    smoothing_alpha,
                    linear_velocity_limit,
                    angular_velocity_limit,
                    disturbance_scale,
                ) = env.unwrapped._get_curriculum_dynamics_limits()

                msg_parts.extend([
                    f"action_limit={action_limit:.3f}",
                    f"moment_scale={moment_scale:.5f}",
                    f"smoothing={smoothing_alpha:.3f}",
                    f"lin_vel_limit={linear_velocity_limit:.3f}",
                    f"ang_vel_limit={angular_velocity_limit:.3f}",
                    f"disturbance_scale={disturbance_scale:.3f}",
                ])

            print(" | ".join(msg_parts))

        runner.learn(
            num_learning_iterations=1,
            init_at_random_ep_len=True if it == 0 else False,
        )
        
        if (
            not args_cli.ltf_experience
            and args_cli.curriculum_mode
            in ["visual_adaptive", "dynamics_adaptive", "joint_adaptive"]
        ):
            log = getattr(env.unwrapped, "extras", {}).get("log", {})

            success_rate = log.get("Curriculum/episode_success_rate", None)
            center_error = log.get("Curriculum/episode_center_error", None)

            if success_rate is not None and center_error is not None:
                success_rate = float(success_rate.detach().cpu().item()) if torch.is_tensor(success_rate) else float(success_rate)
                center_error = float(center_error.detach().cpu().item()) if torch.is_tensor(center_error) else float(center_error)

                # initialize adaptive state once
                if not hasattr(env.unwrapped, "_adaptive_success_ema"):
                    env.unwrapped._adaptive_success_ema = success_rate
                    env.unwrapped._adaptive_center_ema = center_error
                    env.unwrapped._adaptive_good_count = 0
                    env.unwrapped._adaptive_bad_count = 0

                alpha = 0.10
                env.unwrapped._adaptive_success_ema = (
                    alpha * success_rate + (1.0 - alpha) * env.unwrapped._adaptive_success_ema
                )
                env.unwrapped._adaptive_center_ema = (
                    alpha * center_error + (1.0 - alpha) * env.unwrapped._adaptive_center_ema
                )

                update_interval = 10
                patience = 3

                if (it + 1) % update_interval == 0:
                    s = env.unwrapped._adaptive_success_ema
                    c = env.unwrapped._adaptive_center_ema

                    good = (
                        s >= env.unwrapped.cfg.curriculum_success_threshold
                        and c <= env.unwrapped.cfg.curriculum_center_error_threshold
                    )

                    bad = (
                        s < env.unwrapped.cfg.curriculum_success_threshold - 0.15
                        or c > env.unwrapped.cfg.curriculum_center_error_threshold + 0.15
                    )

                    if good:
                        env.unwrapped._adaptive_good_count += 1
                        env.unwrapped._adaptive_bad_count = 0
                    elif bad:
                        env.unwrapped._adaptive_bad_count += 1
                        env.unwrapped._adaptive_good_count = 0
                    else:
                        env.unwrapped._adaptive_good_count = 0
                        env.unwrapped._adaptive_bad_count = 0

                    if env.unwrapped._adaptive_good_count >= patience:
                        env.unwrapped.curriculum_progress += env.unwrapped.cfg.curriculum_step_up
                        env.unwrapped._adaptive_good_count = 0

                    elif env.unwrapped._adaptive_bad_count >= patience:
                        env.unwrapped.curriculum_progress -= env.unwrapped.cfg.curriculum_step_down
                        env.unwrapped._adaptive_bad_count = 0

                    env.unwrapped.curriculum_progress = float(
                        max(0.0, min(1.0, env.unwrapped.curriculum_progress))
                    )

                    print(
                        f"[AdaptiveUpdate] raw_success={success_rate:.3f} | "
                        f"raw_center={center_error:.3f} | "
                        f"ema_success={s:.3f} | "
                        f"ema_center={c:.3f} | "
                        f"good_count={env.unwrapped._adaptive_good_count} | "
                        f"bad_count={env.unwrapped._adaptive_bad_count} | "
                        f"new_progress={float(env.unwrapped.curriculum_progress):.3f}"
                    )
        
        # save every save_interval and final checkpoint
        if args_cli.ltf_experience and agent_cfg.resume:
            should_save = (
                global_it % agent_cfg.save_interval == 0
                or global_it == target_iteration
            )
            checkpoint_iteration = global_it
        else:
            should_save = (
                (it + 1) % agent_cfg.save_interval == 0
                or (it + 1) == num_iterations
            )
            checkpoint_iteration = it + 1

        if should_save:
            checkpoint_path = os.path.join(
                log_dir,
                f"model_{checkpoint_iteration}.pt",
            )
            runner.save(checkpoint_path)
            print(f"[INFO] Saved checkpoint: {checkpoint_path}")

    print(f"Training time: {round(time.time() - start_time, 2)} seconds")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
