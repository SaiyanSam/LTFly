# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.markers import VisualizationMarkers
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip
from isaaclab.markers import CUBOID_MARKER_CFG  # isort: skip


class QuadcopterEnvWindow(BaseEnvWindow):
    """Window manager for the Quadcopter environment."""

    def __init__(self, env: "QuadcopterEnv", window_name: str = "IsaacLab"):
        super().__init__(env, window_name)

        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    self._create_debug_vis_ui_element("targets", self.env)


@configclass
class QuadcopterEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 10.0
    decimation = 2
    action_space = 4

    # -------------------------------------------------------------------------
    # Week-8 observation ablation settings
    # -------------------------------------------------------------------------
    # These switches change only what is exposed to the policy. The complete
    # visual observation [u, v, d] is still computed internally because reward
    # calculation and evaluation metrics depend on it.
    use_linear_velocity: bool = True
    use_angular_velocity: bool = True
    use_projected_gravity: bool = True
    use_image_offsets: bool = True
    use_depth: bool = True

    # Default full observation: 3 + 3 + 3 + 2 + 1 = 12 dimensions.
    # This value is updated automatically in __post_init__ for ablations.
    observation_space = 12
    state_space = 0
    debug_vis = False

    def __post_init__(self):
        """Set the policy observation dimension from enabled components."""
        super().__post_init__()

        observation_dim = 0
        observation_dim += 3 if self.use_linear_velocity else 0
        observation_dim += 3 if self.use_angular_velocity else 0
        observation_dim += 3 if self.use_projected_gravity else 0
        observation_dim += 2 if self.use_image_offsets else 0
        observation_dim += 1 if self.use_depth else 0

        if observation_dim <= 0:
            raise ValueError(
                "At least one policy observation component must be enabled."
            )

        self.observation_space = observation_dim

    ui_window_class_type = QuadcopterEnvWindow

    # -------------------------------------------------------------------------
    # Visual-servo curriculum
    # -------------------------------------------------------------------------

    adaptive_curriculum: bool = True
    curriculum_progress: float = 0.0

    min_target_depth: float = 2.0
    max_target_depth: float = 5.0

    min_lateral_range: float = 0.20
    max_lateral_range: float = 1.50

    min_vertical_range: float = 0.10
    max_vertical_range: float = 1.00

    desired_depth: float = 1.5

    curriculum_success_threshold: float = 0.75
    curriculum_center_error_threshold: float = 0.30
    curriculum_step_up: float = 0.025
    curriculum_step_down: float = 0.01

    success_center_error_threshold: float = 0.25
    success_depth_error_threshold: float = 0.75

    # -------------------------------------------------------------------------
    # Evaluation-only moving-target settings
    # -------------------------------------------------------------------------
    # The default "static" preserves all existing training and evaluation
    # behavior. Non-static modes are intended for zero-shot evaluation only.
    target_motion_mode: str = "static"
    target_motion_frequency_hz: float = 0.10
    target_motion_depth_amplitude: float = 0.25
    target_motion_lateral_amplitude: float = 0.35
    target_motion_vertical_amplitude: float = 0.20

    # -------------------------------------------------------------------------
    # Simulation
    # -------------------------------------------------------------------------

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096,
        env_spacing=2.5,
        replicate_physics=True,
        clone_in_fabric=False,
    )

    # robot
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    thrust_to_weight = 1.45
    moment_scale = 0.003

    # -------------------------------------------------------------------------
    # Dynamics curriculum
    # -------------------------------------------------------------------------
    # Week-6 extension: curriculum_progress can optionally control the
    # control/dynamics envelope in addition to visual target placement.

    use_dynamics_curriculum: bool = False

    # PPO action envelope. Early stages expose the UAV to smaller commands.
    min_action_limit: float = 0.35
    max_action_limit: float = 1.00

    # Moment authority. Lower values reduce aggressive roll/pitch/yaw motion early.
    min_moment_scale: float = 0.0015
    max_moment_scale: float = 0.0030

    # Action smoothing: a_t = alpha * a_{t-1} + (1 - alpha) * a_raw.
    # Easy stages use high smoothing; hard stages use lower smoothing.
    max_action_smoothing_alpha: float = 0.50
    min_action_smoothing_alpha: float = 0.10

    # Velocity envelope. This limits the reachable state distribution early.
    min_linear_velocity_limit: float = 0.60
    max_linear_velocity_limit: float = 4.00
    min_angular_velocity_limit: float = 1.00
    max_angular_velocity_limit: float = 8.00

    # If enabled, action/observation noise magnitudes are scaled by progress.
    curriculum_disturbances: bool = False

    # -------------------------------------------------------------------------
    # RGB-D camera attached to drone body
    # -------------------------------------------------------------------------

    front_camera: CameraCfg = CameraCfg(
        prim_path="/World/envs/env_.*/Robot/body/front_camera",
        update_period=0.0,
        height=32,
        width=32,
        
        data_types=["rgb"],
        #data_types=["rgb", "distance_to_image_plane"],
        
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=35.0,
            clipping_range=(0.1, 20.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.15, 0.0, 0.03),
            rot=(0.5, -0.5, 0.5, -0.5),
            convention="ros",
        ),
    )

    # -------------------------------------------------------------------------
    # Red visual target
    # -------------------------------------------------------------------------

    target: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Target",
        spawn=sim_utils.SphereCfg(
            radius=0.30,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.0, 0.0),
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.0, 0.0, 1.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    # robustness / perturbation settings
    action_noise_std = 0.0
    obs_noise_std = 0.0
    visual_center_noise_std = 0.0
    visual_depth_noise_std = 0.0
    visual_dropout_prob = 0.0
    
    # visibility persistence ablation
    use_visibility_memory: bool = True


class QuadcopterEnv(DirectRLEnv):
    cfg: QuadcopterEnvCfg

    def __init__(self, cfg: QuadcopterEnvCfg, render_mode: str | None = None, **kwargs):
        # Hydra command-line overrides are applied after the config class is
        # initially constructed. Recompute the policy observation dimension here
        # so observation_space always matches the enabled observation components.
        observation_dim = 0
        observation_dim += 3 if cfg.use_linear_velocity else 0
        observation_dim += 3 if cfg.use_angular_velocity else 0
        observation_dim += 3 if cfg.use_projected_gravity else 0
        observation_dim += 2 if cfg.use_image_offsets else 0
        observation_dim += 1 if cfg.use_depth else 0
    
        if observation_dim <= 0:
            raise ValueError(
                "At least one policy observation component must be enabled."
            )
    
        cfg.observation_space = observation_dim
    
        super().__init__(cfg, render_mode, **kwargs)
        
        self._visible_memory = torch.zeros(self.num_envs, device=self.device)
        
        # keep last good visual observation
        self._last_good_visual_obs = torch.zeros(self.num_envs, 3, device=self.device)
        self._last_good_visual_obs[:, 2] = self.cfg.desired_depth / 10.0
        
        print("\n================ BODY NAMES ================\n")
        print(self._robot.body_names)
        print("\n===========================================\n")

        self._actions = torch.zeros(
            self.num_envs,
            gym.spaces.flatdim(self.single_action_space),
            device=self.device,
        )
        self._previous_actions = torch.zeros_like(self._actions)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)

        # Visual-servo state
        self._target_pos_w = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_anchor_pos_w = torch.zeros(
            self.num_envs,
            3,
            device=self.device,
        )
        self._visual_obs = torch.zeros(self.num_envs, 3, device=self.device)
        self._target_visible = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self._desired_pos_w = torch.zeros(self.num_envs, 3, device=self.device)

        self.image_height = int(self.cfg.front_camera.height)
        self.image_width = int(self.cfg.front_camera.width)
        
        

        # reward logging
        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in [
                "center_reward",
                "depth_reward",
                "visible_reward",
                "ang_vel",
                "height",
            ]
        }

        # curriculum state
        self.curriculum_progress = float(self.cfg.curriculum_progress)

        # episode metric buffers
        self._episode_success = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._episode_center_error = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._episode_depth_error = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self._episode_visible = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # robot properties
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()
        
        

        self.set_debug_vis(self.cfg.debug_vis)

    # -------------------------------------------------------------------------
    # Curriculum helpers
    # -------------------------------------------------------------------------

    def _get_curriculum_target_limits(self) -> tuple[float, float, float]:
        """Return current depth, lateral, and vertical sampling limits."""

        if not self.cfg.adaptive_curriculum:
            return (
                float(self.cfg.max_target_depth),
                float(self.cfg.max_lateral_range),
                float(self.cfg.max_vertical_range),
            )

        p = float(self.curriculum_progress)

        depth_max = self.cfg.min_target_depth + p * (
            self.cfg.max_target_depth - self.cfg.min_target_depth
        )
        lateral_max = self.cfg.min_lateral_range + p * (
            self.cfg.max_lateral_range - self.cfg.min_lateral_range
        )
        vertical_max = self.cfg.min_vertical_range + p * (
            self.cfg.max_vertical_range - self.cfg.min_vertical_range
        )

        return float(depth_max), float(lateral_max), float(vertical_max)

    def _get_curriculum_dynamics_limits(self) -> tuple[float, float, float, float, float, float]:
        """Return current dynamics limits for the visual-dynamics curriculum.

        Returns:
            action_limit: maximum absolute PPO action exposed to the UAV.
            moment_scale: torque multiplier for roll/pitch/yaw actions.
            smoothing_alpha: previous-action weight for low-pass filtering.
            linear_velocity_limit: maximum linear speed allowed during easy stages.
            angular_velocity_limit: maximum angular speed allowed during easy stages.
            disturbance_scale: multiplier for optional action/observation noise.
        """

        if not self.cfg.use_dynamics_curriculum:
            return (
                float(self.cfg.max_action_limit),
                float(self.cfg.moment_scale),
                0.0,
                float(self.cfg.max_linear_velocity_limit),
                float(self.cfg.max_angular_velocity_limit),
                1.0,
            )

        p = float(self.curriculum_progress)

        action_limit = self.cfg.min_action_limit + p * (
            self.cfg.max_action_limit - self.cfg.min_action_limit
        )
        moment_scale = self.cfg.min_moment_scale + p * (
            self.cfg.max_moment_scale - self.cfg.min_moment_scale
        )
        smoothing_alpha = self.cfg.max_action_smoothing_alpha + p * (
            self.cfg.min_action_smoothing_alpha - self.cfg.max_action_smoothing_alpha
        )
        linear_velocity_limit = self.cfg.min_linear_velocity_limit + p * (
            self.cfg.max_linear_velocity_limit - self.cfg.min_linear_velocity_limit
        )
        angular_velocity_limit = self.cfg.min_angular_velocity_limit + p * (
            self.cfg.max_angular_velocity_limit - self.cfg.min_angular_velocity_limit
        )

        disturbance_scale = p if self.cfg.curriculum_disturbances else 1.0

        return (
            float(action_limit),
            float(moment_scale),
            float(smoothing_alpha),
            float(linear_velocity_limit),
            float(angular_velocity_limit),
            float(disturbance_scale),
        )

    def _apply_velocity_curriculum_limits(self):
        """Clamp UAV linear/angular velocity according to curriculum progress."""

        if not self.cfg.use_dynamics_curriculum:
            return

        _, _, _, linear_limit, angular_limit, _ = self._get_curriculum_dynamics_limits()

        root_vel_w = self._robot.data.root_vel_w.clone()
        lin_vel = root_vel_w[:, :3]
        ang_vel = root_vel_w[:, 3:]

        lin_norm = torch.norm(lin_vel, dim=-1, keepdim=True).clamp(min=1e-6)
        ang_norm = torch.norm(ang_vel, dim=-1, keepdim=True).clamp(min=1e-6)

        lin_scale = torch.clamp(float(linear_limit) / lin_norm, max=1.0)
        ang_scale = torch.clamp(float(angular_limit) / ang_norm, max=1.0)

        root_vel_w[:, :3] = lin_vel * lin_scale
        root_vel_w[:, 3:] = ang_vel * ang_scale

        self._robot.write_root_velocity_to_sim(root_vel_w)

    def _sample_visual_targets(self, env_ids: torch.Tensor):
        """Sample red target positions in front of the quadrotor."""

        num = len(env_ids)

        depth_max, lateral_max, vertical_max = self._get_curriculum_target_limits()

        x = torch.empty(num, device=self.device).uniform_(self.cfg.min_target_depth, depth_max)
        y = torch.empty(num, device=self.device).uniform_(-lateral_max, lateral_max)
        z_offset = torch.empty(num, device=self.device).uniform_(-vertical_max, vertical_max)

        root_pos_w = self._robot.data.root_pos_w[env_ids]

        target_pos = torch.zeros(num, 3, device=self.device)
        target_pos[:, 0] = root_pos_w[:, 0] + x
        target_pos[:, 1] = root_pos_w[:, 1] + y
        target_pos[:, 2] = torch.clamp(root_pos_w[:, 2] + z_offset, min=0.4, max=2.5)

        self._target_anchor_pos_w[env_ids] = target_pos
        self._target_pos_w[env_ids] = target_pos
        self._desired_pos_w[env_ids] = target_pos

        target_pose = torch.zeros(num, 7, device=self.device)
        target_pose[:, :3] = target_pos
        target_pose[:, 3] = 1.0

        self._target.write_root_pose_to_sim(target_pose, env_ids=env_ids)
        self._target.write_root_velocity_to_sim(torch.zeros(num, 6, device=self.device), env_ids=env_ids)

    def _update_moving_targets(self):
        """Update evaluation-only target motion around each reset anchor."""

        mode = str(self.cfg.target_motion_mode).lower()

        if mode == "static":
            return

        valid_modes = {"lateral_sine", "helix"}

        if mode not in valid_modes:
            raise ValueError(
                "Unsupported target_motion_mode "
                f"'{self.cfg.target_motion_mode}'. "
                "Expected one of: static, lateral_sine, helix."
            )

        frequency = float(self.cfg.target_motion_frequency_hz)

        if frequency < 0.0:
            raise ValueError(
                "target_motion_frequency_hz must be non-negative."
            )

        # Episode-local time means a reset naturally restarts the trajectory.
        time_s = self.episode_length_buf.float() * self.step_dt
        phase = 2.0 * torch.pi * frequency * time_s

        target_pos = self._target_anchor_pos_w.clone()

        if mode == "lateral_sine":
            target_pos[:, 1] += (
                float(self.cfg.target_motion_lateral_amplitude)
                * torch.sin(phase)
            )

        elif mode == "helix":
            target_pos[:, 0] += (
                float(self.cfg.target_motion_depth_amplitude)
                * torch.sin(phase)
            )
            target_pos[:, 1] += (
                float(self.cfg.target_motion_lateral_amplitude)
                * torch.cos(phase)
            )
            target_pos[:, 2] += (
                float(self.cfg.target_motion_vertical_amplitude)
                * torch.sin(phase)
            )

        target_pos[:, 2] = torch.clamp(
            target_pos[:, 2],
            min=0.4,
            max=2.5,
        )

        self._target_pos_w[:] = target_pos
        self._desired_pos_w[:] = target_pos

        target_pose = torch.zeros(
            self.num_envs,
            7,
            device=self.device,
        )
        target_pose[:, :3] = target_pos
        target_pose[:, 3] = 1.0

        self._target.write_root_pose_to_sim(target_pose)
        self._target.write_root_velocity_to_sim(
            torch.zeros(
                self.num_envs,
                6,
                device=self.device,
            )
        )

    def update_curriculum(self, success_rate: float, mean_center_error: float):
        """Update scalar curriculum progress from external training/eval loop."""

        if not self.cfg.adaptive_curriculum:
            return

        if (
            success_rate >= self.cfg.curriculum_success_threshold
            and mean_center_error <= self.cfg.curriculum_center_error_threshold
        ):
            self.curriculum_progress += self.cfg.curriculum_step_up
        else:
            self.curriculum_progress -= self.cfg.curriculum_step_down

        self.curriculum_progress = float(max(0.0, min(1.0, self.curriculum_progress)))

    # -------------------------------------------------------------------------
    # IsaacLab required methods
    # -------------------------------------------------------------------------

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        
        self._target = RigidObject(self.cfg.target)
        self.scene.rigid_objects["target"] = self._target
        
        self._front_camera = Camera(self.cfg.front_camera)
        self.scene.sensors["front_camera"] = self._front_camera
        
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        self.scene.clone_environments(copy_from_source=False)

        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(1.0, 1.0, 1.0))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._update_moving_targets()

        (
            action_limit,
            moment_scale,
            smoothing_alpha,
            _,
            _,
            disturbance_scale,
        ) = self._get_curriculum_dynamics_limits()

        # Clamp policy commands to the current curriculum action envelope.
        raw_actions = actions.clone().clamp(-action_limit, action_limit)

        # Optional action disturbance. If curriculum_disturbances=True, the
        # disturbance gradually increases with curriculum progress.
        action_noise_std = self.cfg.action_noise_std * disturbance_scale
        if action_noise_std > 0.0:
            raw_actions += torch.randn_like(raw_actions) * action_noise_std
            raw_actions = raw_actions.clamp(-action_limit, action_limit)

        # Low-pass command smoothing. Early stages suppress abrupt command changes.
        self._actions = (
            smoothing_alpha * self._previous_actions
            + (1.0 - smoothing_alpha) * raw_actions
        ).clamp(-action_limit, action_limit)
        self._previous_actions[:] = self._actions

        # Restrict early state distribution by clipping already-reached velocities.
        #self._apply_velocity_curriculum_limits()

        self._thrust[:, 0, 2] = (
            self.cfg.thrust_to_weight
            * self._robot_weight
            * (self._actions[:, 0] + 1.0)
            / 2.0
        )
        self._moment[:, 0, :] = moment_scale * self._actions[:, 1:]

    def _apply_action(self):
        self._robot.permanent_wrench_composer.set_forces_and_torques(
            body_ids=self._body_id,
            forces=self._thrust,
            torques=self._moment,
        )

    # -------------------------------------------------------------------------
    # Visual observation extraction
    # -------------------------------------------------------------------------

    def _compute_visual_obs(self):
        """Compute compact visual observation: [u_offset, v_offset, depth/10]."""

        camera = self.scene.sensors["front_camera"]

        rgb = camera.data.output["rgb"][..., :3].float()
        
        # Save one debug camera image to check camera direction and target visibility
        #if not hasattr(self, "_saved_debug_image"):
        #    import imageio
        #    import numpy as np
        #    img = rgb[0].detach().cpu().numpy().astype(np.uint8)
        #    imageio.imwrite("debug_camera.png", img)
        #    print("Saved debug image: debug_camera.png")
        #    print("RGB min/max:", img.min(), img.max())
        #    self._saved_debug_image = True
        
        if "distance_to_image_plane" in camera.data.output:
            depth = camera.data.output["distance_to_image_plane"]
            if depth.ndim == 4:
                depth = depth[..., 0]
        else:
            # fallback while debugging RGB-only camera:
            # approximate target depth from relative world x-distance
            rel_target_w = self._target_pos_w - self._robot.data.root_pos_w
            fallback_depth = torch.norm(rel_target_w, dim=-1).clamp(0.1, 20.0)
        
            h = rgb.shape[1]
            w = rgb.shape[2]
            depth = fallback_depth.view(-1, 1, 1).expand(-1, h, w)

        r = rgb[..., 0]
        g = rgb[..., 1]
        b = rgb[..., 2]

        # Red target segmentation
        mask = (r > 60.0) & (r > g + 20.0) & (r > b + 20.0)

        n, h, w = mask.shape

        ys = torch.arange(h, device=self.device).view(1, h, 1).expand(n, h, w)
        xs = torch.arange(w, device=self.device).view(1, 1, w).expand(n, h, w)

        mask_f = mask.float()
        area_raw = mask_f.sum(dim=(1, 2))
        area = area_raw.clamp(min=1.0)

        u = (xs.float() * mask_f).sum(dim=(1, 2)) / area
        v = (ys.float() * mask_f).sum(dim=(1, 2)) / area

        instant_visible = area_raw > 1.0

        # compute raw centroid/depth only for real visible frames
        raw_u_offset = (u - (w / 2.0)) / (w / 2.0)
        raw_v_offset = (v - (h / 2.0)) / (h / 2.0)
        raw_target_depth = (depth * mask_f).sum(dim=(1, 2)) / area
        raw_target_depth = raw_target_depth.clamp(0.1, 20.0)

        current_visual = torch.stack(
            [raw_u_offset, raw_v_offset, raw_target_depth / 10.0],
            dim=-1,
        )

        # -------------------------------------------------------------------------
        # Evaluation-time visual cue perturbations
        # -------------------------------------------------------------------------
        # These perturbations are disabled by default, so all existing training
        # and evaluation behavior is unchanged unless explicitly enabled.
        #
        # Noise is applied in the same normalized compact-cue space consumed by
        # both PPO and the classical visual-servo evaluator:
        #   [u_offset, v_offset, depth / 10].
        if self.cfg.visual_center_noise_std > 0.0:
            current_visual[:, :2] += (
                torch.randn_like(current_visual[:, :2])
                * self.cfg.visual_center_noise_std
            )
            current_visual[:, :2] = current_visual[:, :2].clamp(-2.0, 2.0)

        if self.cfg.visual_depth_noise_std > 0.0:
            current_visual[:, 2] += (
                torch.randn_like(current_visual[:, 2])
                * self.cfg.visual_depth_noise_std
            )
            current_visual[:, 2] = current_visual[:, 2].clamp(0.01, 2.0)

        # Intermittent visual dropout is modeled as an evaluation-time target
        # detection failure. Apply it before visibility-memory handling so both
        # the memory and no-memory variants observe the same dropped detections.
        if self.cfg.visual_dropout_prob > 0.0:
            dropout_mask = (
                torch.rand(self.num_envs, device=self.device)
                < self.cfg.visual_dropout_prob
            )
            instant_visible = instant_visible & (~dropout_mask)
        
        # -------------------------------------------------------------------------
        # Visibility persistence memory / ablation
        # -------------------------------------------------------------------------
        
        invalid_visual = torch.tensor([2.0, 2.0, 2.0], device=self.device).view(1, 3)
        
        if self.cfg.use_visibility_memory:
            # Update last valid compact visual observation only when target is truly visible
            self._last_good_visual_obs = torch.where(
                instant_visible.unsqueeze(-1),
                current_visual,
                self._last_good_visual_obs,
            )
        
            # Decaying visibility memory:
            # visible frame -> memory = 1
            # invisible frame -> memory decays gradually
            self._visible_memory = torch.where(
                instant_visible,
                torch.ones_like(self._visible_memory),
                0.95 * self._visible_memory,
            )
        
            target_visible = self._visible_memory > 0.2
        
            # If memory still believes target is visible, reuse last good observation.
            # Otherwise send invalid visual observation.
            self._visual_obs[:] = torch.where(
                target_visible.unsqueeze(-1),
                self._last_good_visual_obs,
                invalid_visual,
            )
        
            self._target_visible = target_visible
        
        else:
            # No-memory ablation:
            # target is visible only in the current frame.
            # No cached observation is reused during temporary loss/dropout.
            target_visible = instant_visible
        
            self._visual_obs[:] = torch.where(
                instant_visible.unsqueeze(-1),
                current_visual,
                invalid_visual,
            )
        
            self._target_visible = target_visible
        
        if not hasattr(self, "_visual_debug_counter"):
            self._visual_debug_counter = 0
                    
        if self._visual_debug_counter < 20:
            print(
                "VIS STEP",
                self._visual_debug_counter,
                "| u:", self._visual_obs[0, 0].item(),
                "v:", self._visual_obs[0, 1].item(),
                "depth:", (self._visual_obs[0, 2] * 10.0).item(),
                "visible:", target_visible[0].item(),
                "area:", area_raw[0].item(),
                "root_z:", self._robot.data.root_pos_w[0, 2].item(),
            )
        self._visual_debug_counter += 1

    def _get_observations(self) -> dict:
        self._compute_visual_obs()

        # Week-8 observation ablations change only the policy input. The full
        # compact visual observation remains available internally for rewards,
        # success computation, logging, and evaluation metrics.
        obs_parts = []

        if self.cfg.use_linear_velocity:
            obs_parts.append(self._robot.data.root_lin_vel_b)

        if self.cfg.use_angular_velocity:
            obs_parts.append(self._robot.data.root_ang_vel_b)

        if self.cfg.use_projected_gravity:
            obs_parts.append(self._robot.data.projected_gravity_b)

        if self.cfg.use_image_offsets:
            obs_parts.append(self._visual_obs[:, :2])

        if self.cfg.use_depth:
            obs_parts.append(self._visual_obs[:, 2:3])

        if not obs_parts:
            raise RuntimeError(
                "No policy observation components are enabled in QuadcopterEnvCfg."
            )

        obs = torch.cat(obs_parts, dim=-1)

        if obs.shape[-1] != self.cfg.observation_space:
            raise RuntimeError(
                "Policy observation dimension mismatch: "
                f"constructed {obs.shape[-1]}, configured {self.cfg.observation_space}."
            )

        _, _, _, _, _, disturbance_scale = self._get_curriculum_dynamics_limits()
        obs_noise_std = self.cfg.obs_noise_std * disturbance_scale
        if obs_noise_std > 0.0:
            obs += torch.randn_like(obs) * obs_noise_std

        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        #self._compute_visual_obs()

        u = self._visual_obs[:, 0]
        v = self._visual_obs[:, 1]
        depth = self._visual_obs[:, 2] * 10.0

        center_error = u**2 + v**2
        depth_error = torch.square(depth - self.cfg.desired_depth)

        center_reward = torch.exp(-4.0 * center_error)
        depth_reward = torch.exp(-0.5 * depth_error)
        visible_reward = self._target_visible.float()

        ang_vel = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)
        height_error = torch.square(self._robot.data.root_pos_w[:, 2] - 1.0)

        success = torch.logical_and(
            center_error < self.cfg.success_center_error_threshold,
            depth_error < self.cfg.success_depth_error_threshold,
        )
        success = torch.logical_and(success, self._target_visible)

        visible_f = self._target_visible.float()

        self._episode_center_error += center_error * visible_f
        self._episode_depth_error += torch.sqrt(depth_error) * visible_f
        
        self._episode_visible += self._target_visible.float()
        self._episode_success += success.float()

        rewards = {
            "center_reward": center_reward * 8.0 * self.step_dt,
            "depth_reward": depth_reward * 4.0 * self.step_dt,
            "visible_reward": visible_reward * 1.0 * self.step_dt,
            "ang_vel": ang_vel * (-0.05) * self.step_dt,
            "height": height_error * (-1.0) * self.step_dt,
        }

        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)

        for key, value in rewards.items():
            self._episode_sums[key] += value

        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        died = torch.logical_or(
            self._robot.data.root_pos_w[:, 2] < 0.1,
            self._robot.data.root_pos_w[:, 2] > 3.0,
        )

        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        # ---------------------------------------------------------------------
        # Logging before reset
        # ---------------------------------------------------------------------

        self.extras["log"] = {}

        final_center_error = torch.mean(
            torch.square(self._visual_obs[env_ids, 0]) + torch.square(self._visual_obs[env_ids, 1])
        )
        final_depth_error = torch.mean(
            torch.abs((self._visual_obs[env_ids, 2] * 10.0) - self.cfg.desired_depth)
        )
        final_visible_rate = torch.mean(self._target_visible[env_ids].float())

        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            self.extras["log"]["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0

        self.extras["log"]["Episode_Termination/died"] = torch.count_nonzero(
            self.reset_terminated[env_ids]
        ).item()

        self.extras["log"]["Episode_Termination/time_out"] = torch.count_nonzero(
            self.reset_time_outs[env_ids]
        ).item()

        self.extras["log"]["Metrics/final_center_error"] = final_center_error.item()
        self.extras["log"]["Metrics/final_depth_error"] = final_depth_error.item()
        self.extras["log"]["Metrics/final_visible_rate"] = final_visible_rate.item()

        ep_len = self.episode_length_buf[env_ids].float().clamp(min=1.0)

        mean_episode_center_error = torch.mean(self._episode_center_error[env_ids] / ep_len)
        mean_episode_depth_error = torch.mean(self._episode_depth_error[env_ids] / ep_len)
        mean_episode_visible_rate = torch.mean(self._episode_visible[env_ids] / ep_len)
        mean_episode_success_rate = torch.mean(self._episode_success[env_ids] / ep_len)

        depth_max, lateral_max, vertical_max = self._get_curriculum_target_limits()

        self.extras["log"]["Curriculum/progress"] = float(self.curriculum_progress)
        self.extras["log"]["Curriculum/depth_max"] = float(depth_max)
        self.extras["log"]["Curriculum/lateral_max"] = float(lateral_max)
        self.extras["log"]["Curriculum/vertical_max"] = float(vertical_max)
        
        # ---------------------------------------------------------
        # Dynamics curriculum logging
        # ---------------------------------------------------------
        
        action_limit, moment_scale, smooth_alpha, lin_vel, ang_vel, _ = (
            self._get_curriculum_dynamics_limits()
        )
        
        self.extras["log"]["Curriculum/action_limit"] = float(action_limit)
        self.extras["log"]["Curriculum/moment_scale"] = float(moment_scale)
        self.extras["log"]["Curriculum/smoothing_alpha"] = float(smooth_alpha)
        self.extras["log"]["Curriculum/lin_vel_limit"] = float(lin_vel)
        self.extras["log"]["Curriculum/ang_vel_limit"] = float(ang_vel)

        (
            action_limit,
            moment_scale,
            smoothing_alpha,
            linear_velocity_limit,
            angular_velocity_limit,
            disturbance_scale,
        ) = self._get_curriculum_dynamics_limits()

        self.extras["log"]["Curriculum/action_limit"] = float(action_limit)
        self.extras["log"]["Curriculum/moment_scale"] = float(moment_scale)
        self.extras["log"]["Curriculum/action_smoothing_alpha"] = float(smoothing_alpha)
        self.extras["log"]["Curriculum/linear_velocity_limit"] = float(linear_velocity_limit)
        self.extras["log"]["Curriculum/angular_velocity_limit"] = float(angular_velocity_limit)
        self.extras["log"]["Curriculum/disturbance_scale"] = float(disturbance_scale)

        self.extras["log"]["Curriculum/episode_center_error"] = mean_episode_center_error.item()
        self.extras["log"]["Curriculum/episode_depth_error"] = mean_episode_depth_error.item()
        self.extras["log"]["Curriculum/episode_visible_rate"] = mean_episode_visible_rate.item()
        self.extras["log"]["Curriculum/episode_success_rate"] = mean_episode_success_rate.item()

        self._episode_center_error[env_ids] = 0.0
        self._episode_depth_error[env_ids] = 0.0
        self._episode_visible[env_ids] = 0.0
        self._episode_success[env_ids] = 0.0
        
        self._visible_memory[env_ids] = 0.0
        self._last_good_visual_obs[env_ids, 0] = 0.0
        self._last_good_visual_obs[env_ids, 1] = 0.0
        self._last_good_visual_obs[env_ids, 2] = self.cfg.desired_depth / 10.0
        
        # ---------------------------------------------------------------------
        # Actual reset
        # ---------------------------------------------------------------------

        self._robot.reset(env_ids)
        self._target.reset(env_ids)
        super()._reset_idx(env_ids)

        if len(env_ids) == self.num_envs:
            self.episode_length_buf = torch.randint_like(
                self.episode_length_buf,
                high=int(self.max_episode_length),
            )

        self._actions[env_ids] = 0.0
        self._previous_actions[env_ids] = 0.0

        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]

        default_root_state = self._robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] += self._terrain.env_origins[env_ids]

        self._robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # Sample target after robot reset so target is in front of initial camera pose.
        self._sample_visual_targets(env_ids)

    # -------------------------------------------------------------------------
    # Debug visualization
    # -------------------------------------------------------------------------

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_pos_visualizer"):
                marker_cfg = CUBOID_MARKER_CFG.copy()
                marker_cfg.markers["cuboid"].size = (0.06, 0.06, 0.06)
                marker_cfg.prim_path = "/Visuals/Command/visual_target_position"
                self.goal_pos_visualizer = VisualizationMarkers(marker_cfg)

            self.goal_pos_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pos_visualizer"):
                self.goal_pos_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if hasattr(self, "goal_pos_visualizer"):
            self.goal_pos_visualizer.visualize(self._desired_pos_w)
