"""Backflip task configuration.

The reward schedule follows the compact Genesis backflip task: the policy gets
time-phase observations, is encouraged to jump, rotate about pitch during a short
window, then recover height and heading.
"""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import TerrainHeightSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.backflip import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig


@dataclass(frozen=True)
class BackflipTimingCfg:
  """Central timing knobs for the backflip phase schedule."""

  episode_length_s: float = 2.5
  reference_episode_length_s: float = 2.0

  @property
  def scale(self) -> float:
    return self.episode_length_s / self.reference_episode_length_s

  def seconds(self, value: float) -> float:
    return value * self.scale


DEFAULT_BACKFLIP_TIMING = BackflipTimingCfg()


def make_backflip_env_cfg(
  timing: BackflipTimingCfg = DEFAULT_BACKFLIP_TIMING,
) -> ManagerBasedRlEnvCfg:
  """Create a base flat-terrain backflip task configuration."""
  phase_period_s = timing.seconds(4.0)
  takeoff_start_s = timing.seconds(0.5)
  spin_end_s = timing.seconds(1.0)
  vertical_end_s = timing.seconds(0.75)
  spin_duration_s = timing.seconds(0.5)
  pre_jump_s = timing.seconds(0.5)
  height_before_s = timing.seconds(0.4)
  landing_prep_start_s = timing.seconds(1.1)
  stand_extend_start_s = timing.seconds(1.65)
  height_after_s = stand_extend_start_s
  landing_start_s = timing.seconds(0.9)
  stage_metric_params = {
    "takeoff_start_s": takeoff_start_s,
    "landing_start_s": landing_start_s,
  }

  foot_height_scan = TerrainHeightSensorCfg(
    name="foot_height_scan",
    frame=(),  # Set per robot.
    ray_alignment="yaw",
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),  # Terrain only.
    debug_vis=True,
  )

  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
      scale=0.25,
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.02, n_max=0.02),
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"biased": True},
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-0.5, n_max=0.5),
      scale=0.05,
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
    "previous_actions": ObservationTermCfg(func=mdp.previous_action),
    "phase": ObservationTermCfg(
      func=mdp.backflip_phase,
      params={"period_s": phase_period_s},
    ),
  }

  critic_terms = {
    **actor_terms,
    "root_height": ObservationTermCfg(func=mdp.root_height),
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
      scale=2.0,
    ),
    "foot_height": ObservationTermCfg(
      func=mdp.foot_height,
      params={"sensor_name": "foot_height_scan"},
    ),
    "foot_contact": ObservationTermCfg(
      func=mdp.foot_contact,
      params={"sensor_name": "feet_ground_contact"},
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
      nan_policy="sanitize",
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      nan_policy="sanitize",
    ),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.5,  # Override per robot.
      use_default_offset=True,
    )
  }

  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (0.0, 0.0),
          "y": (0.0, 0.0),
          "z": (0.0, 0.0),
          "yaw": (0.0, 0.0),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=()),  # Set per robot.
        "operation": "abs",
        "ranges": (0.3, 1.5),
        "shared_random": True,
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per robot.
        "operation": "add",
        "ranges": {
          0: (-0.025, 0.025),
          1: (-0.025, 0.025),
          2: (-0.03, 0.03),
        },
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.015, 0.015),
      },
    ),
  }

  rewards = {
    "pitch_ang_vel": RewardTermCfg(
      func=mdp.pitch_angular_velocity_reward,
      weight=5.0,
      params={"spin_start_s": takeoff_start_s, "spin_end_s": spin_end_s},
    ),
    "yaw_ang_vel": RewardTermCfg(
      func=mdp.yaw_angular_velocity_l1,
      weight=-1.0,
    ),
    "vertical_velocity": RewardTermCfg(
      func=mdp.vertical_velocity_reward,
      weight=20.0,
      params={"start_s": takeoff_start_s, "end_s": vertical_end_s, "max_velocity": 3.0},
    ),
    "orientation_control": RewardTermCfg(
      func=mdp.backflip_orientation_control,
      weight=-1.0,
      params={"spin_start_s": takeoff_start_s, "spin_duration_s": spin_duration_s},
    ),
    "feet_height_before_backflip": RewardTermCfg(
      func=mdp.feet_height_before_backflip,
      weight=-30.0,
      params={"sensor_name": "foot_height_scan", "before_s": pre_jump_s},
    ),
    "height_control": RewardTermCfg(
      func=mdp.height_control,
      weight=-10.0,
      params={
        "target_height": 0.76,
        "before_s": height_before_s,
        "after_s": height_after_s,
      },
    ),
    "mirrored_actions": RewardTermCfg(
      func=mdp.mirrored_action_l2,
      weight=-0.1,
      params={"action_name": "joint_pos"},
    ),
    "gravity_y": RewardTermCfg(func=mdp.gravity_y_l2, weight=-10.0),
    "air_tuck_pose": RewardTermCfg(
      func=mdp.timed_joint_pose_l2,
      weight=-0.4,
      params={
        "start_s": takeoff_start_s,
        "end_s": landing_prep_start_s,
        "target": {
          r".*_hip_pitch_joint": -0.85,
          r".*_knee_joint": 1.45,
          r".*_ankle_pitch_joint": -0.55,
        },
      },
    ),
    "landing_crouch_pose": RewardTermCfg(
      func=mdp.timed_joint_pose_l2,
      weight=-0.7,
      params={
        "start_s": landing_prep_start_s,
        "end_s": stand_extend_start_s,
        "target": {
          r".*_hip_pitch_joint": -0.55,
          r".*_knee_joint": 1.05,
          r".*_ankle_pitch_joint": -0.45,
        },
      },
    ),
    "stand_extend_pose": RewardTermCfg(
      func=mdp.timed_joint_pose_l2,
      weight=-0.5,
      params={
        "start_s": stand_extend_start_s,
        "end_s": timing.episode_length_s,
        "target": {
          r".*_hip_pitch_joint": -0.12,
          r".*_knee_joint": 0.35,
          r".*_ankle_pitch_joint": -0.22,
          r"waist_.*_joint": 0.0,
        },
      },
    ),
    "feet_distance": RewardTermCfg(
      func=mdp.feet_lateral_distance_l2,
      weight=-1.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
        "target_width": 0.22,
        "start_s": landing_prep_start_s,
      },
    ),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.001),
    "joint_limit": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-1.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "self_collisions": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-1.0,
      params={"sensor_name": "self_collision", "force_threshold": 10.0},
    ),
    "body_ground_contact_spike": RewardTermCfg(
      func=mdp.body_ground_contact_spike,
      weight=-5.0,
      params={
        "sensor_name": "body_ground_contact",
        "force_threshold": 1.0,
        "start_s": height_before_s,
      },
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "nan": TerminationTermCfg(func=mdp.nan_detection),
  }

  metrics = {
    "mean_action_acc": MetricsTermCfg(func=mdp.mean_action_acc),
    "fall": MetricsTermCfg(
      func=mdp.backflip_fall,
      params=stage_metric_params,
      reduce="last",
    ),
    "success": MetricsTermCfg(
      func=mdp.backflip_success,
      params=stage_metric_params,
      reduce="last",
    ),
    "progress": MetricsTermCfg(
      func=mdp.backflip_progress,
      params=stage_metric_params,
      reduce="last",
    ),
    "max_stage": MetricsTermCfg(
      func=mdp.backflip_max_stage,
      params=stage_metric_params,
      reduce="last",
    ),
    "stage_0_prep": MetricsTermCfg(
      func=mdp.backflip_stage_reached,
      params={**stage_metric_params, "stage": 0},
      reduce="last",
    ),
    "stage_1_takeoff": MetricsTermCfg(
      func=mdp.backflip_stage_reached,
      params={**stage_metric_params, "stage": 1},
      reduce="last",
    ),
    "stage_2_inverted": MetricsTermCfg(
      func=mdp.backflip_stage_reached,
      params={**stage_metric_params, "stage": 2},
      reduce="last",
    ),
    "stage_3_recovered": MetricsTermCfg(
      func=mdp.backflip_stage_reached,
      params={**stage_metric_params, "stage": 3},
      reduce="last",
    ),
    "stage_4_landed": MetricsTermCfg(
      func=mdp.backflip_stage_reached,
      params={**stage_metric_params, "stage": 4},
      reduce="last",
    ),
    "max_root_height": MetricsTermCfg(
      func=mdp.backflip_max_root_height,
      params=stage_metric_params,
      reduce="last",
    ),
    "max_pitch_speed": MetricsTermCfg(
      func=mdp.backflip_max_pitch_speed,
      params=stage_metric_params,
      reduce="last",
    ),
    "apex_time": MetricsTermCfg(
      func=mdp.backflip_apex_time,
      params=stage_metric_params,
      reduce="last",
    ),
    "apex_x": MetricsTermCfg(
      func=mdp.backflip_apex_x,
      params=stage_metric_params,
      reduce="last",
    ),
    "apex_y": MetricsTermCfg(
      func=mdp.backflip_apex_y,
      params=stage_metric_params,
      reduce="last",
    ),
    "apex_xy_drift": MetricsTermCfg(
      func=mdp.backflip_apex_xy_drift,
      params=stage_metric_params,
      reduce="last",
    ),
    "landing_time": MetricsTermCfg(
      func=mdp.backflip_landing_time,
      params=stage_metric_params,
      reduce="last",
    ),
    "final_joint_pose_error": MetricsTermCfg(
      func=mdp.final_joint_pose_error,
      reduce="last",
    ),
    "final_upright_error": MetricsTermCfg(
      func=mdp.final_upright_error,
      reduce="last",
    ),
    "final_height_error": MetricsTermCfg(
      func=mdp.final_height_error,
      reduce="last",
    ),
    "final_xy_drift": MetricsTermCfg(
      func=mdp.final_xy_drift,
      reduce="last",
    ),
    "final_root_speed": MetricsTermCfg(
      func=mdp.final_root_speed,
      reduce="last",
    ),
    "clean_landing_score": MetricsTermCfg(
      func=mdp.backflip_clean_landing_score,
      params=stage_metric_params,
      reduce="last",
    ),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=1,
      env_spacing=3.0,
      extent=2.0,
      sensors=(foot_height_scan,),
    ),
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per robot.
      distance=3.0,
      elevation=-5.0,
      azimuth=90.0,
      fovy=55.0,
    ),
    sim=SimulationCfg(
      nconmax=70,
      njmax=300,
      contact_sensor_maxmatch=128,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=50,
      ),
    ),
    decimation=4,
    episode_length_s=timing.episode_length_s,
  )
