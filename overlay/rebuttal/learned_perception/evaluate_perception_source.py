# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a trained RSL-RL visual-servo policy without learning."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ISAACLAB_ROOT = Path(__file__).resolve().parents[2]
RSL_RL_SCRIPT_DIR = (
    ISAACLAB_ROOT
    / "scripts"
    / "reinforcement_learning"
    / "rsl_rl"
)

if str(RSL_RL_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Evaluate an RSL-RL visual-servo checkpoint.")

parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=300)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--num_eval_episodes", type=int, default=1000)
parser.add_argument("--real-time", action="store_true", default=False)

# -------------------------------------------------------------------------
# Rebuttal-only perception-source comparison
# -------------------------------------------------------------------------
parser.add_argument(
    "--visual_source",
    choices=["oracle", "yolo"],
    default="oracle",
    help="Source of [u,v] given to the frozen no-depth PPO.",
)
parser.add_argument(
    "--yolo_model",
    type=str,
    default=None,
)
parser.add_argument(
    "--yolo_conf",
    type=float,
    default=0.10,
)
parser.add_argument(
    "--yolo_imgsz",
    type=int,
    default=160,
)
parser.add_argument(
    "--detector_env_spacing",
    type=float,
    default=20.0,
)
parser.add_argument(
    "--detector_memory_decay",
    type=float,
    default=0.95,
)
parser.add_argument(
    "--detector_memory_threshold",
    type=float,
    default=0.20,
)

# Visual curriculum / robustness args
parser.add_argument("--curriculum_progress", type=float, default=1.0)
parser.add_argument("--desired_depth", type=float, default=None)

parser.add_argument("--min_target_depth", type=float, default=None)
parser.add_argument("--max_target_depth", type=float, default=None)
parser.add_argument("--min_lateral_range", type=float, default=None)
parser.add_argument("--max_lateral_range", type=float, default=None)
parser.add_argument("--min_vertical_range", type=float, default=None)
parser.add_argument("--max_vertical_range", type=float, default=None)

parser.add_argument("--action_noise_std", type=float, default=0.0)
parser.add_argument("--obs_noise_std", type=float, default=0.0)
parser.add_argument("--visual_center_noise_std", type=float, default=0.0)
parser.add_argument("--visual_depth_noise_std", type=float, default=0.0)
parser.add_argument("--visual_dropout_prob", type=float, default=0.0)

# Camera-intrinsics generalization.
# A scale of 1.0 preserves the training camera exactly.
parser.add_argument(
    "--camera_focal_scale",
    type=float,
    default=1.0,
    help=(
        "Evaluation-only scale applied to the camera focal length. "
        "Values below 1.0 produce a wider field of view; values above "
        "1.0 produce a narrower field of view."
    ),
)

parser.add_argument(
    "--camera_focal_length",
    type=float,
    default=None,
    help=(
        "Optional absolute focal length override for evaluation. "
        "When supplied, this takes precedence over --camera_focal_scale."
    ),
)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from packaging import version  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs import (  # noqa: E402
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab.utils.dict import print_dict  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
)

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


installed_version = metadata.version("rsl-rl-lib")


def _set_if_present(cfg, name: str, value):
    if value is not None and hasattr(cfg, name):
        setattr(cfg, name, value)



def _predict_yolo_uv(
    model,
    base_env,
    conf_threshold: float,
    imgsz: int,
):
    """Return detector UV, detection mask, and confidence for all envs."""

    import numpy as np

    camera = base_env.scene.sensors["front_camera"]

    rgb = (
        camera.data.output["rgb"][..., :3]
        .clamp(0, 255)
        .to(torch.uint8)
        .detach()
        .cpu()
        .numpy()
    )

    num_envs, h, w, _ = rgb.shape

    # Ultralytics numpy input follows OpenCV/BGR convention.
    bgr_images = [
        np.ascontiguousarray(rgb[i][..., ::-1])
        for i in range(num_envs)
    ]

    results = model.predict(
        source=bgr_images,
        imgsz=imgsz,
        conf=conf_threshold,
        device=0,
        verbose=False,
    )

    uv = torch.zeros(
        num_envs,
        2,
        device=base_env.device,
        dtype=torch.float32,
    )

    detected = torch.zeros(
        num_envs,
        device=base_env.device,
        dtype=torch.bool,
    )

    confidence = torch.zeros(
        num_envs,
        device=base_env.device,
        dtype=torch.float32,
    )

    for i, result in enumerate(results):
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            continue

        confs = boxes.conf.detach().cpu().numpy()
        best = int(confs.argmax())

        x1, y1, x2, y2 = (
            boxes.xyxy[best]
            .detach()
            .cpu()
            .numpy()
        )

        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        uv[i, 0] = (cx - w / 2.0) / (w / 2.0)
        uv[i, 1] = (cy - h / 2.0) / (h / 2.0)

        detected[i] = True
        confidence[i] = float(confs[best])

    return uv, detected, confidence


def _replace_policy_uv(obs, uv):
    """Replace only the final two entries of the 11D no-depth policy input."""

    policy_obs = obs["policy"]

    if policy_obs.shape[-1] != 11:
        raise RuntimeError(
            "YOLO perception evaluator expects the frozen 11D no-depth policy, "
            f"but received observation dimension {policy_obs.shape[-1]}."
        )

    policy_obs[:, -2:] = uv

    return obs


@hydra_task_config(args_cli.task, args_cli.agent)
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg: RslRlBaseRunnerCfg,
):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    env_cfg.seed = agent_cfg.seed if args_cli.seed is None else args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if hasattr(env_cfg, "debug_vis"):
        env_cfg.debug_vis = False

    # Important for camera vectorization stability
    if hasattr(env_cfg.scene, "clone_in_fabric"):
        env_cfg.scene.clone_in_fabric = False

    # Apply visual curriculum settings
    args_cli.curriculum_progress = max(0.0, min(1.0, args_cli.curriculum_progress))

    if hasattr(env_cfg, "adaptive_curriculum"):
        env_cfg.adaptive_curriculum = True

    _set_if_present(env_cfg, "curriculum_progress", args_cli.curriculum_progress)
    _set_if_present(env_cfg, "desired_depth", args_cli.desired_depth)

    _set_if_present(env_cfg, "min_target_depth", args_cli.min_target_depth)
    _set_if_present(env_cfg, "max_target_depth", args_cli.max_target_depth)
    _set_if_present(env_cfg, "min_lateral_range", args_cli.min_lateral_range)
    _set_if_present(env_cfg, "max_lateral_range", args_cli.max_lateral_range)
    _set_if_present(env_cfg, "min_vertical_range", args_cli.min_vertical_range)
    _set_if_present(env_cfg, "max_vertical_range", args_cli.max_vertical_range)

    _set_if_present(env_cfg, "action_noise_std", args_cli.action_noise_std)
    _set_if_present(env_cfg, "obs_noise_std", args_cli.obs_noise_std)
    _set_if_present(env_cfg, "visual_center_noise_std", args_cli.visual_center_noise_std)
    
    _set_if_present(env_cfg, "visual_depth_noise_std", args_cli.visual_depth_noise_std)
    _set_if_present(env_cfg, "visual_dropout_prob", args_cli.visual_dropout_prob)

    # -------------------------------------------------------------------------
    # Evaluation-only camera-intrinsics generalization
    # -------------------------------------------------------------------------
    # This modifies only the camera used in the current evaluation process.
    # It does not change the environment source configuration, training setup,
    # or any saved checkpoint.
    if args_cli.camera_focal_scale <= 0.0:
        raise ValueError(
            "--camera_focal_scale must be greater than zero, "
            f"but received {args_cli.camera_focal_scale}."
        )

    nominal_focal_length = float(env_cfg.front_camera.spawn.focal_length)

    if args_cli.camera_focal_length is not None:
        if args_cli.camera_focal_length <= 0.0:
            raise ValueError(
                "--camera_focal_length must be greater than zero, "
                f"but received {args_cli.camera_focal_length}."
            )

        evaluation_focal_length = float(args_cli.camera_focal_length)
    else:
        evaluation_focal_length = (
            nominal_focal_length * float(args_cli.camera_focal_scale)
        )

    env_cfg.front_camera.spawn.focal_length = evaluation_focal_length

    effective_focal_scale = evaluation_focal_length / nominal_focal_length

    print(
        "[INFO] Camera intrinsics evaluation: "
        f"nominal focal length={nominal_focal_length:.4f}, "
        f"effective scale={effective_focal_scale:.4f}, "
        f"evaluation focal length={evaluation_focal_length:.4f}, "
        f"horizontal aperture={float(env_cfg.front_camera.spawn.horizontal_aperture):.4f}"
    )
    
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))

    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        
        
    print(f"[INFO] Loading checkpoint: {resume_path}")

    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    # Perception comparison uses spatially isolated vectorized environments
    # for BOTH oracle and YOLO modes, preventing cross-environment target leakage.
    env_cfg.scene.env_spacing = float(args_cli.detector_env_spacing)

    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if args_cli.video else None,
    )

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "evaluate"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording evaluation video.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    #print(f"[INFO] Loading checkpoint: {resume_path}")

    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")

    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    if version.parse(installed_version) < version.parse("4.0.0"):
        policy_nn = runner.alg.policy if version.parse(installed_version) >= version.parse("2.3.0") else runner.alg.actor_critic
    else:
        policy_nn = None

    obs = env.get_observations()

    num_envs = env.num_envs
    device = env.unwrapped.device
    base_env = env.unwrapped
    dt = base_env.step_dt


    detector = None
    detector_last_uv = torch.zeros(
        num_envs,
        2,
        device=device,
    )
    detector_visibility_memory = torch.zeros(
        num_envs,
        device=device,
    )

    detector_total_frames = 0
    detector_direct_hits = 0

    # Online comparison between learned detector UV and the
    # environment's mask-derived UV. Used only for diagnostics;
    # oracle UV is NEVER fed back into the YOLO policy branch.
    detector_uv_error_sum = 0.0
    detector_uv_error_count = 0

    if args_cli.visual_source == "yolo":
        if args_cli.yolo_model is None:
            raise ValueError(
                "--yolo_model is required when --visual_source yolo."
            )

        # This evaluation is intentionally restricted to the already-trained
        # no-depth PPO. No controller training or adaptation occurs here.
        if base_env.cfg.use_depth:
            raise RuntimeError(
                "YOLO mode must be used with env.use_depth=false."
            )

        detector = YOLO(args_cli.yolo_model)

        print(f"[INFO] Loaded YOLO model: {args_cli.yolo_model}")


    if args_cli.visual_source == "yolo":
        pred_uv, detected, confidence = _predict_yolo_uv(
            detector,
            base_env,
            args_cli.yolo_conf,
            args_cli.yolo_imgsz,
        )

        detector_last_uv = torch.where(
            detected.unsqueeze(-1),
            pred_uv,
            detector_last_uv,
        )

        detector_visibility_memory = torch.where(
            detected,
            torch.ones_like(detector_visibility_memory),
            args_cli.detector_memory_decay
            * detector_visibility_memory,
        )

        detector_active = (
            detector_visibility_memory
            > args_cli.detector_memory_threshold
        )

        invalid_uv = torch.full_like(
            detector_last_uv,
            2.0,
        )

        policy_uv = torch.where(
            detector_active.unsqueeze(-1),
            detector_last_uv,
            invalid_uv,
        )

        obs = _replace_policy_uv(obs, policy_uv)

    if hasattr(base_env, "curriculum_progress"):
        base_env.curriculum_progress = args_cli.curriculum_progress

    if hasattr(base_env, "_get_curriculum_target_limits"):
        depth_max, lateral_max, vertical_max = base_env._get_curriculum_target_limits()
    else:
        depth_max, lateral_max, vertical_max = None, None, None

    episode_rewards = torch.zeros(num_envs, device=device)
    episode_lengths = torch.zeros(num_envs, device=device)

    episode_center_error_sums = torch.zeros(num_envs, device=device)
    episode_depth_error_sums = torch.zeros(num_envs, device=device)
    episode_visible_sums = torch.zeros(num_envs, device=device)
    episode_success_sums = torch.zeros(num_envs, device=device)

    completed_rewards = []
    completed_lengths = []
    completed_center_errors = []
    completed_depth_errors = []
    completed_visible_rates = []
    completed_success_rates = []

    died_count = 0
    timeout_count = 0
    total_steps = 0

    print("\n==============================")
    print("Starting visual-servo evaluation")
    print("==============================")
    print(f"Task                    : {args_cli.task}")
    print(f"Checkpoint              : {resume_path}")
    print(f"Num envs                : {num_envs}")
    print(f"Target episodes         : {args_cli.num_eval_episodes}")
    print(f"Curriculum progress     : {args_cli.curriculum_progress}")
    print(f"Desired depth           : {base_env.cfg.desired_depth:.4f}")
    print(f"Action noise std        : {args_cli.action_noise_std}")
    print(f"Obs noise std           : {args_cli.obs_noise_std}")
    print(f"Visual center noise std : {args_cli.visual_center_noise_std}")
    print(f"Visual depth noise std  : {args_cli.visual_depth_noise_std}")
    print(f"Visual dropout prob     : {args_cli.visual_dropout_prob}")
    print(f"Camera focal scale      : {effective_focal_scale:.4f}")
    print(f"Camera focal length     : {base_env.cfg.front_camera.spawn.focal_length:.4f}")
    print(
        f"Camera horiz. aperture  : "
        f"{base_env.cfg.front_camera.spawn.horizontal_aperture:.4f}"
    )

    if depth_max is not None:
        print(f"Depth max               : {depth_max:.4f}")
        print(f"Lateral max             : {lateral_max:.4f}")
        print(f"Vertical max            : {vertical_max:.4f}")

    print("==============================\n")

    while simulation_app.is_running() and len(completed_rewards) < args_cli.num_eval_episodes:
        start_time = time.time()

        with torch.inference_mode():
            actions = policy(obs)
            obs, rewards, dones, infos = env.step(actions)

            base_env = env.unwrapped

            if args_cli.visual_source == "yolo":
                # A done environment has already been reset by env.step().
                # Do not carry detector memory across episode boundaries.
                detector_last_uv[dones] = 0.0
                detector_visibility_memory[dones] = 0.0

                pred_uv, detected, confidence = _predict_yolo_uv(
                    detector,
                    base_env,
                    args_cli.yolo_conf,
                    args_cli.yolo_imgsz,
                )

                detector_total_frames += num_envs
                detector_direct_hits += int(detected.sum().item())

                # Compare YOLO's fresh detection against the environment's
                # mask-derived visual cue for diagnostic purposes only.
                # The oracle cue is never used to construct policy input.
                if detected.any():
                    oracle_uv = base_env._visual_obs[:, :2]

                    uv_err = torch.linalg.norm(
                        pred_uv[detected] - oracle_uv[detected],
                        dim=-1,
                    )

                    detector_uv_error_sum += float(
                        uv_err.sum().item()
                    )
                    detector_uv_error_count += int(
                        uv_err.numel()
                    )

                detector_last_uv = torch.where(
                    detected.unsqueeze(-1),
                    pred_uv,
                    detector_last_uv,
                )

                detector_visibility_memory = torch.where(
                    detected,
                    torch.ones_like(detector_visibility_memory),
                    args_cli.detector_memory_decay
                    * detector_visibility_memory,
                )

                detector_active = (
                    detector_visibility_memory
                    > args_cli.detector_memory_threshold
                )

                invalid_uv = torch.full_like(
                    detector_last_uv,
                    2.0,
                )

                policy_uv = torch.where(
                    detector_active.unsqueeze(-1),
                    detector_last_uv,
                    invalid_uv,
                )

                obs = _replace_policy_uv(
                    obs,
                    policy_uv,
                )

            u = base_env._visual_obs[:, 0]
            v = base_env._visual_obs[:, 1]
            depth = base_env._visual_obs[:, 2] * 10.0
            visible = base_env._target_visible.float()

            center_error = u.square() + v.square()
            depth_error = torch.abs(depth - base_env.cfg.desired_depth)

            success = (
                (center_error < base_env.cfg.success_center_error_threshold)
                & (depth_error < base_env.cfg.success_depth_error_threshold)
                & base_env._target_visible
            )

            episode_center_error_sums += center_error * visible
            episode_depth_error_sums += depth_error * visible
            episode_visible_sums += visible
            episode_success_sums += success.float()

            if version.parse(installed_version) >= version.parse("4.0.0"):
                policy.reset(dones)
            elif policy_nn is not None:
                policy_nn.reset(dones)

        episode_rewards += rewards
        episode_lengths += 1
        total_steps += num_envs

        finished = dones.nonzero(as_tuple=False).squeeze(-1)

        if finished.numel() > 0:
            remaining = args_cli.num_eval_episodes - len(completed_rewards)
            finished = finished[:remaining]

            ep_len = episode_lengths[finished].clamp(min=1.0)
            visible_count = episode_visible_sums[finished].clamp(min=1.0)

            mean_center_error = episode_center_error_sums[finished] / visible_count
            mean_depth_error = episode_depth_error_sums[finished] / visible_count
            mean_visible_rate = episode_visible_sums[finished] / ep_len
            mean_success_rate = episode_success_sums[finished] / ep_len

            completed_rewards.extend(episode_rewards[finished].cpu().tolist())
            completed_lengths.extend(episode_lengths[finished].cpu().tolist())
            completed_center_errors.extend(mean_center_error.cpu().tolist())
            completed_depth_errors.extend(mean_depth_error.cpu().tolist())
            completed_visible_rates.extend(mean_visible_rate.cpu().tolist())
            completed_success_rates.extend(mean_success_rate.cpu().tolist())

            if "time_outs" in infos:
                timeouts = infos["time_outs"][finished]
                timeout_count += int(timeouts.sum().item())
                died_count += int(finished.numel() - timeouts.sum().item())
            elif "timeouts" in infos:
                timeouts = infos["timeouts"][finished]
                timeout_count += int(timeouts.sum().item())
                died_count += int(finished.numel() - timeouts.sum().item())
            else:
                died_count += int(finished.numel())

            episode_rewards[finished] = 0.0
            episode_lengths[finished] = 0.0
            episode_center_error_sums[finished] = 0.0
            episode_depth_error_sums[finished] = 0.0
            episode_visible_sums[finished] = 0.0
            episode_success_sums[finished] = 0.0

            print(f"[INFO] Completed episodes: {len(completed_rewards)} / {args_cli.num_eval_episodes}")

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    rewards_tensor = torch.tensor(completed_rewards)
    lengths_tensor = torch.tensor(completed_lengths)
    center_tensor = torch.tensor(completed_center_errors)
    depth_tensor = torch.tensor(completed_depth_errors)
    visible_tensor = torch.tensor(completed_visible_rates)
    success_tensor = torch.tensor(completed_success_rates)

    print("\n==============================")
    print("Visual-Servo Evaluation Results")
    if args_cli.visual_source == "yolo":
        print(
            f"YOLO direct detection rate : "
            f"{detector_direct_hits / max(detector_total_frames, 1):.4f}"
        )
        print(
            f"Mean YOLO-mask UV distance : "
            f"{detector_uv_error_sum / max(detector_uv_error_count, 1):.6f}"
        )

    print("==============================")
    print(f"Completed episodes       : {len(completed_rewards)}")
    print(f"Total simulation steps   : {total_steps}")
    print(f"Curriculum progress      : {args_cli.curriculum_progress}")
    print(f"Desired depth            : {base_env.cfg.desired_depth:.4f}")
    print(f"Action noise std         : {args_cli.action_noise_std}")
    print(f"Obs noise std            : {args_cli.obs_noise_std}")
    print(f"Visual center noise std  : {args_cli.visual_center_noise_std}")
    print(f"Visual depth noise std   : {args_cli.visual_depth_noise_std}")
    print(f"Visual dropout prob      : {args_cli.visual_dropout_prob}")
    print(f"Camera focal scale      : {effective_focal_scale:.4f}")
    print(
        f"Camera focal length      : "
        f"{base_env.cfg.front_camera.spawn.focal_length:.4f}"
    )
    print(
        f"Camera horiz. aperture   : "
        f"{base_env.cfg.front_camera.spawn.horizontal_aperture:.4f}"
    )
    print(f"Mean reward              : {rewards_tensor.mean().item():.4f}")
    print(f"Std reward               : {rewards_tensor.std().item():.4f}")
    print(f"Mean episode length      : {lengths_tensor.mean().item():.4f}")
    print(f"Std episode length       : {lengths_tensor.std().item():.4f}")
    print(f"Died count               : {died_count}")
    print(f"Timeout count            : {timeout_count}")
    print(f"Mean center error        : {center_tensor.mean().item():.4f}")
    print(f"Std center error         : {center_tensor.std().item():.4f}")
    print(f"Mean depth error         : {depth_tensor.mean().item():.4f}")
    print(f"Std depth error          : {depth_tensor.std().item():.4f}")
    print(f"Mean visible rate        : {visible_tensor.mean().item():.4f}")
    print(f"Std visible rate         : {visible_tensor.std().item():.4f}")
    print(f"Mean success rate        : {success_tensor.mean().item():.4f}")
    print(f"Std success rate         : {success_tensor.std().item():.4f}")
    print("==============================\n")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
