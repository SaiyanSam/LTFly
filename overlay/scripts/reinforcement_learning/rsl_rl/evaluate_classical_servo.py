# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate deterministic classical visual-servo controllers in the Quadcopter environment.

This script provides two baselines:

1. ``2d``: image-centering controller using [u, v] plus onboard UAV state.
2. ``3d``: image-centering and range controller using [u, v, d] plus onboard UAV state.

Both controllers use the same four-dimensional normalized actuator interface as PPO:
    [collective thrust, roll moment, pitch moment, yaw moment]

No target world position is used by the controller.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(
    description="Evaluate a classical visual-servo controller without learning."
)

# Evaluation settings
parser.add_argument("--task", type=str, default="Isaac-Quadcopter-Direct-v0")
parser.add_argument("--controller", choices=("2d", "3d"), default="3d")
parser.add_argument("--num_envs", type=int, default=50)
parser.add_argument("--num_eval_episodes", type=int, default=200)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--output_csv", type=str, default=None)

# Target/evaluation distribution
parser.add_argument("--curriculum_progress", type=float, default=1.0)
parser.add_argument("--desired_depth", type=float, default=2.5)
parser.add_argument("--min_target_depth", type=float, default=2.0)
parser.add_argument("--max_target_depth", type=float, default=4.0)
parser.add_argument("--min_lateral_range", type=float, default=0.30)
parser.add_argument("--max_lateral_range", type=float, default=0.90)
parser.add_argument("--min_vertical_range", type=float, default=0.15)
parser.add_argument("--max_vertical_range", type=float, default=0.45)

# Robustness arguments, retained for later reuse
parser.add_argument("--action_noise_std", type=float, default=0.0)
parser.add_argument("--obs_noise_std", type=float, default=0.0)
parser.add_argument("--visual_center_noise_std", type=float, default=0.0)
parser.add_argument("--visual_depth_noise_std", type=float, default=0.0)
parser.add_argument("--visual_dropout_prob", type=float, default=0.0)

# Outer visual-servo gains
parser.add_argument("--kp_u", type=float, default=1.20)
parser.add_argument("--kd_u", type=float, default=0.08)
parser.add_argument("--kp_v", type=float, default=0.80)
parser.add_argument("--kd_v", type=float, default=0.05)
parser.add_argument("--kp_depth", type=float, default=0.35)
parser.add_argument("--kd_depth", type=float, default=0.04)
parser.add_argument("--pitch_bias", type=float, default=0.0)

# Inner stabilization gains
parser.add_argument("--kp_roll_level", type=float, default=2.00)
parser.add_argument("--kd_roll_rate", type=float, default=0.18)
parser.add_argument("--kp_pitch_level", type=float, default=2.00)
parser.add_argument("--kd_pitch_rate", type=float, default=0.18)
parser.add_argument("--kd_yaw_rate", type=float, default=0.12)
parser.add_argument("--kd_vertical_velocity", type=float, default=0.12)

# Sign conventions. These make one-environment sign tests possible without code edits.
parser.add_argument("--u_to_yaw_sign", type=float, choices=(-1.0, 1.0), default=-1.0)
parser.add_argument("--v_to_thrust_sign", type=float, choices=(-1.0, 1.0), default=-1.0)
parser.add_argument("--depth_to_pitch_sign", type=float, choices=(-1.0, 1.0), default=-1.0)
parser.add_argument("--roll_level_sign", type=float, choices=(-1.0, 1.0), default=1.0)
parser.add_argument("--pitch_level_sign", type=float, choices=(-1.0, 1.0), default=-1.0)

# Safety limits on normalized commands
parser.add_argument("--max_visual_yaw", type=float, default=0.75)
parser.add_argument("--max_visual_thrust_delta", type=float, default=0.45)
parser.add_argument("--max_visual_pitch", type=float, default=0.55)
parser.add_argument("--max_roll", type=float, default=0.65)
parser.add_argument("--max_pitch", type=float, default=0.75)
parser.add_argument("--max_yaw", type=float, default=0.75)
parser.add_argument("--max_thrust", type=float, default=1.0)

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# Keep Hydra arguments available to the task configuration system.
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.envs import multi_agent_to_single_agent  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402


@dataclass
class ControllerState:
    """Previous errors required for finite-difference derivative terms."""

    previous_u: torch.Tensor
    previous_v: torch.Tensor
    previous_depth_error: torch.Tensor

    @classmethod
    def create(cls, num_envs: int, device: torch.device | str) -> "ControllerState":
        zeros = torch.zeros(num_envs, device=device)
        return cls(
            previous_u=zeros.clone(),
            previous_v=zeros.clone(),
            previous_depth_error=zeros.clone(),
        )

    def reset(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self.previous_u[env_ids] = 0.0
        self.previous_v[env_ids] = 0.0
        self.previous_depth_error[env_ids] = 0.0


def _set_if_present(cfg, name: str, value) -> None:
    if hasattr(cfg, name):
        setattr(cfg, name, value)


def _clamp(value: torch.Tensor, limit: float) -> torch.Tensor:
    return torch.clamp(value, min=-float(limit), max=float(limit))


def compute_classical_actions(
    base_env,
    state: ControllerState,
    controller_type: str,
    dt: float,
) -> torch.Tensor:
    """Compute deterministic normalized thrust and body-moment commands.

    The controller uses only quantities available in the PPO observation:
    body linear velocity, body angular velocity, projected gravity and compact
    visual cues. Target world position is never accessed.
    """

    visual = base_env._visual_obs
    target_visible = base_env._target_visible

    u = visual[:, 0]
    v = visual[:, 1]
    depth = visual[:, 2] * 10.0
    depth_error = depth - float(base_env.cfg.desired_depth)

    # Disable outer-loop visual commands when the visibility-memory mechanism no
    # longer considers the target visible. The inner stabilizer then commands hover.
    visible_f = target_visible.float()
    safe_u = torch.where(target_visible, u, torch.zeros_like(u))
    safe_v = torch.where(target_visible, v, torch.zeros_like(v))
    safe_depth_error = torch.where(
        target_visible,
        depth_error,
        torch.zeros_like(depth_error),
    )

    inv_dt = 1.0 / max(float(dt), 1.0e-6)
    du = (safe_u - state.previous_u) * inv_dt
    dv = (safe_v - state.previous_v) * inv_dt
    d_depth = (safe_depth_error - state.previous_depth_error) * inv_dt

    # Prevent one-frame segmentation jumps from producing extreme derivative kicks.
    du = _clamp(du, 10.0)
    dv = _clamp(dv, 10.0)
    d_depth = _clamp(d_depth, 10.0)

    state.previous_u.copy_(safe_u)
    state.previous_v.copy_(safe_v)
    state.previous_depth_error.copy_(safe_depth_error)

    lin_vel_b = base_env._robot.data.root_lin_vel_b
    ang_vel_b = base_env._robot.data.root_ang_vel_b
    gravity_b = base_env._robot.data.projected_gravity_b

    # For projected gravity, the x/y components are small-angle tilt proxies.
    roll_level = (
        args_cli.roll_level_sign
        * args_cli.kp_roll_level
        * gravity_b[:, 1]
        - args_cli.kd_roll_rate * ang_vel_b[:, 0]
    )

    pitch_level = (
        args_cli.pitch_level_sign
        * args_cli.kp_pitch_level
        * gravity_b[:, 0]
        - args_cli.kd_pitch_rate * ang_vel_b[:, 1]
    )

    yaw_visual = args_cli.u_to_yaw_sign * (
        args_cli.kp_u * safe_u + args_cli.kd_u * du
    )
    yaw_visual = _clamp(yaw_visual, args_cli.max_visual_yaw)
    yaw_action = yaw_visual - args_cli.kd_yaw_rate * ang_vel_b[:, 2]

    # Pixel v grows downwards. The configurable sign handles the camera/body convention.
    thrust_delta = args_cli.v_to_thrust_sign * (
        args_cli.kp_v * safe_v + args_cli.kd_v * dv
    )
    thrust_delta -= args_cli.kd_vertical_velocity * lin_vel_b[:, 2]
    thrust_delta = _clamp(thrust_delta, args_cli.max_visual_thrust_delta)

    # Because the environment maps normalized thrust a_T as
    # thrust_to_weight * weight * (a_T + 1) / 2, this is the exact hover action.
    hover_action = 2.0 / float(base_env.cfg.thrust_to_weight) - 1.0
    thrust_action = hover_action + thrust_delta

    pitch_visual = torch.full_like(safe_u, float(args_cli.pitch_bias))
    if controller_type == "3d":
        pitch_visual += args_cli.depth_to_pitch_sign * (
            args_cli.kp_depth * safe_depth_error
            + args_cli.kd_depth * d_depth
        )

    pitch_visual *= visible_f
    pitch_visual = _clamp(pitch_visual, args_cli.max_visual_pitch)
    pitch_action = pitch_level + pitch_visual

    roll_action = _clamp(roll_level, args_cli.max_roll)
    pitch_action = _clamp(pitch_action, args_cli.max_pitch)
    yaw_action = _clamp(yaw_action, args_cli.max_yaw)
    thrust_action = torch.clamp(
        thrust_action,
        min=-float(args_cli.max_thrust),
        max=float(args_cli.max_thrust),
    )

    return torch.stack(
        [thrust_action, roll_action, pitch_action, yaw_action],
        dim=-1,
    )


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg,
):
    del agent_cfg  # Classical controller does not load an RL agent.

    env_cfg.scene.num_envs = int(args_cli.num_envs)
    env_cfg.seed = int(args_cli.seed)

    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    if hasattr(env_cfg, "debug_vis"):
        env_cfg.debug_vis = False

    if hasattr(env_cfg.scene, "clone_in_fabric"):
        env_cfg.scene.clone_in_fabric = False

    _set_if_present(env_cfg, "adaptive_curriculum", True)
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

    # The baseline uses the environment's visual extraction and reward pipeline.
    # Keep the full observation configuration because no learned policy is loaded.
    _set_if_present(env_cfg, "use_linear_velocity", True)
    _set_if_present(env_cfg, "use_angular_velocity", True)
    _set_if_present(env_cfg, "use_projected_gravity", True)
    _set_if_present(env_cfg, "use_image_offsets", True)
    _set_if_present(env_cfg, "use_depth", True)

    env = gym.make(args_cli.task, cfg=env_cfg)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    observations, infos = env.reset(seed=args_cli.seed)
    del observations, infos

    base_env = env.unwrapped
    device = base_env.device
    num_envs = base_env.num_envs
    dt = float(base_env.step_dt)

    if hasattr(base_env, "curriculum_progress"):
        base_env.curriculum_progress = float(args_cli.curriculum_progress)

    controller_state = ControllerState.create(num_envs, device)

    episode_rewards = torch.zeros(num_envs, device=device)
    episode_lengths = torch.zeros(num_envs, device=device)
    episode_center_error_sums = torch.zeros(num_envs, device=device)
    episode_depth_error_sums = torch.zeros(num_envs, device=device)
    episode_visible_sums = torch.zeros(num_envs, device=device)
    episode_success_sums = torch.zeros(num_envs, device=device)

    completed_rewards: list[float] = []
    completed_lengths: list[float] = []
    completed_center_errors: list[float] = []
    completed_depth_errors: list[float] = []
    completed_visible_rates: list[float] = []
    completed_success_rates: list[float] = []

    died_count = 0
    timeout_count = 0
    total_steps = 0

    print("\n========================================")
    print("Starting classical visual-servo evaluation")
    print("========================================")
    print(f"Controller              : {args_cli.controller}")
    print(f"Task                    : {args_cli.task}")
    print(f"Num envs                : {num_envs}")
    print(f"Target episodes         : {args_cli.num_eval_episodes}")
    print(f"Desired depth           : {base_env.cfg.desired_depth:.4f}")
    print(f"Hover normalized action : {2.0 / base_env.cfg.thrust_to_weight - 1.0:.4f}")
    print(f"kp_u / kd_u             : {args_cli.kp_u:.4f} / {args_cli.kd_u:.4f}")
    print(f"kp_v / kd_v             : {args_cli.kp_v:.4f} / {args_cli.kd_v:.4f}")
    print(f"kp_depth / kd_depth     : {args_cli.kp_depth:.4f} / {args_cli.kd_depth:.4f}")
    print(f"pitch_bias              : {args_cli.pitch_bias:.4f}")
    print("========================================\n")

    while simulation_app.is_running() and len(completed_rewards) < args_cli.num_eval_episodes:
        start_time = time.time()

        with torch.inference_mode():
            # Refresh the compact visual cue before constructing the control action.
            base_env._compute_visual_obs()
            actions = compute_classical_actions(
                base_env,
                controller_state,
                args_cli.controller,
                dt,
            )

            _, rewards, terminated, truncated, infos = env.step(actions)
            dones = torch.logical_or(terminated, truncated)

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

        episode_rewards += rewards
        episode_lengths += 1
        total_steps += num_envs

        finished = dones.nonzero(as_tuple=False).squeeze(-1)

        if finished.numel() > 0:
            remaining = args_cli.num_eval_episodes - len(completed_rewards)
            finished = finished[:remaining]

            ep_len = episode_lengths[finished].clamp(min=1.0)
            visible_count = episode_visible_sums[finished].clamp(min=1.0)

            completed_rewards.extend(episode_rewards[finished].cpu().tolist())
            completed_lengths.extend(episode_lengths[finished].cpu().tolist())
            completed_center_errors.extend(
                (episode_center_error_sums[finished] / visible_count).cpu().tolist()
            )
            completed_depth_errors.extend(
                (episode_depth_error_sums[finished] / visible_count).cpu().tolist()
            )
            completed_visible_rates.extend(
                (episode_visible_sums[finished] / ep_len).cpu().tolist()
            )
            completed_success_rates.extend(
                (episode_success_sums[finished] / ep_len).cpu().tolist()
            )

            timeout_count += int(truncated[finished].sum().item())
            died_count += int(terminated[finished].sum().item())

            episode_rewards[finished] = 0.0
            episode_lengths[finished] = 0.0
            episode_center_error_sums[finished] = 0.0
            episode_depth_error_sums[finished] = 0.0
            episode_visible_sums[finished] = 0.0
            episode_success_sums[finished] = 0.0
            controller_state.reset(finished)

            print(
                f"[INFO] Completed episodes: "
                f"{len(completed_rewards)} / {args_cli.num_eval_episodes}"
            )

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    def tensor(values: list[float]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32)

    rewards_tensor = tensor(completed_rewards)
    lengths_tensor = tensor(completed_lengths)
    center_tensor = tensor(completed_center_errors)
    depth_tensor = tensor(completed_depth_errors)
    visible_tensor = tensor(completed_visible_rates)
    success_tensor = tensor(completed_success_rates)

    completed_count = max(len(completed_rewards), 1)
    survival_rate = timeout_count / completed_count

    results = {
        "controller": args_cli.controller,
        "seed": args_cli.seed,
        "completed_episodes": len(completed_rewards),
        "mean_reward": rewards_tensor.mean().item(),
        "std_reward": rewards_tensor.std().item(),
        "mean_episode_length": lengths_tensor.mean().item(),
        "std_episode_length": lengths_tensor.std().item(),
        "mean_center_error": center_tensor.mean().item(),
        "std_center_error": center_tensor.std().item(),
        "mean_depth_error": depth_tensor.mean().item(),
        "std_depth_error": depth_tensor.std().item(),
        "mean_visible_rate": visible_tensor.mean().item(),
        "std_visible_rate": visible_tensor.std().item(),
        "mean_success_rate": success_tensor.mean().item(),
        "std_success_rate": success_tensor.std().item(),
        "died_count": died_count,
        "timeout_count": timeout_count,
        "survival_rate": survival_rate,
    }

    print("\n========================================")
    print("Classical Visual-Servo Evaluation Results")
    print("========================================")
    print(f"Controller              : {args_cli.controller}")
    print(f"Completed episodes      : {results['completed_episodes']}")
    print(f"Total simulation steps  : {total_steps}")
    print(f"Mean reward             : {results['mean_reward']:.4f}")
    print(f"Std reward              : {results['std_reward']:.4f}")
    print(f"Mean episode length     : {results['mean_episode_length']:.4f}")
    print(f"Std episode length      : {results['std_episode_length']:.4f}")
    print(f"Died count              : {results['died_count']}")
    print(f"Timeout count           : {results['timeout_count']}")
    print(f"Survival rate           : {results['survival_rate']:.4f}")
    print(f"Mean center error       : {results['mean_center_error']:.4f}")
    print(f"Std center error        : {results['std_center_error']:.4f}")
    print(f"Mean depth error        : {results['mean_depth_error']:.4f}")
    print(f"Std depth error         : {results['std_depth_error']:.4f}")
    print(f"Mean visible rate       : {results['mean_visible_rate']:.4f}")
    print(f"Std visible rate        : {results['std_visible_rate']:.4f}")
    print(f"Mean success rate       : {results['mean_success_rate']:.4f}")
    print(f"Std success rate        : {results['std_success_rate']:.4f}")
    print("========================================\n")

    if args_cli.output_csv:
        import csv

        output_path = os.path.abspath(args_cli.output_csv)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        fieldnames = list(results.keys())
        write_header = not os.path.exists(output_path)

        with open(output_path, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(results)

        print(f"[INFO] Appended results to: {output_path}")

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
