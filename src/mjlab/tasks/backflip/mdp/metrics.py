from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.metrics_manager import MetricsTermCfg

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _time(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.episode_length_buf * env.step_dt


def _body_quat_w(asset: Entity, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  if isinstance(asset_cfg.body_ids, list):
    return asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
  return asset.data.root_link_quat_w


def _body_ang_vel_b(asset: Entity, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  if isinstance(asset_cfg.body_ids, list):
    body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
    body_ang_vel_w = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :].squeeze(1)
    return quat_apply_inverse(body_quat_w, body_ang_vel_w)
  return asset.data.root_link_ang_vel_b


def _projected_gravity_b(asset: Entity, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  body_quat_w = _body_quat_w(asset, asset_cfg)
  return quat_apply_inverse(body_quat_w, asset.data.gravity_vec_w)


def _contact_fraction(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  found = sensor.data.found
  assert found is not None
  return (found > 0).float().mean(dim=1)


def _contact_hit(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float,
) -> torch.Tensor:
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, ContactSensor)
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.linalg.vector_norm(data.force_history, dim=-1)
    return (force_mag > force_threshold).flatten(start_dim=1).any(dim=1)
  if data.force is not None:
    force_mag = torch.linalg.vector_norm(data.force, dim=-1)
    return (force_mag > force_threshold).any(dim=1)
  assert data.found is not None
  return (data.found > 0).any(dim=1)


def _final_joint_pose_error(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
  default_joint_pos = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  return torch.mean(torch.square(joint_pos - default_joint_pos), dim=1)


def _final_upright_error(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = _projected_gravity_b(asset, asset_cfg)
  return torch.sum(torch.square(projected_gravity[:, :2]), dim=1)


def _final_height_error(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  target_height: float,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.abs(asset.data.root_link_pos_w[:, 2] - target_height)


def _final_xy_drift(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  root_xy = asset.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  return torch.linalg.vector_norm(root_xy, dim=1)


def _final_root_speed(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  angular_velocity_scale: float,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  lin_speed = torch.linalg.vector_norm(asset.data.root_link_lin_vel_w, dim=1)
  ang_speed = torch.linalg.vector_norm(_body_ang_vel_b(asset, asset_cfg), dim=1)
  return lin_speed + angular_velocity_scale * ang_speed


def final_joint_pose_error(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Final joint deviation from the reset pose."""
  return _final_joint_pose_error(env, asset_cfg)


def final_upright_error(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Final root tilt error; lower means more upright."""
  return _final_upright_error(env, asset_cfg)


def final_height_error(
  env: ManagerBasedRlEnv,
  target_height: float = 0.76,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Final root-height error from the nominal standing height."""
  return _final_height_error(env, asset_cfg, target_height)


def final_xy_drift(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Final horizontal drift from the environment origin."""
  return _final_xy_drift(env, asset_cfg)


def final_root_speed(
  env: ManagerBasedRlEnv,
  angular_velocity_scale: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Final root speed, combining linear and scaled angular velocity."""
  return _final_root_speed(env, asset_cfg, angular_velocity_scale)


class _BackflipStageTracker:
  """Tracks episode-level backflip progress for W&B-friendly diagnostics.

  Stages intentionally mirror the coarse Stage-Wise-CMORL logging style:
  reached stage flags and fail/success rates are easier to read during training
  than dense reward terms.
  """

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    params = cfg.params
    self._asset_cfg: SceneEntityCfg = params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    self._feet_contact_sensor_name: str = params.get(
      "feet_contact_sensor_name", "feet_ground_contact"
    )
    self._body_contact_sensor_name: str = params.get(
      "body_contact_sensor_name", "body_ground_contact"
    )
    self._body_contact_force_threshold: float = params.get(
      "body_contact_force_threshold", 10.0
    )
    self._takeoff_start_s: float = params.get("takeoff_start_s", 0.5)
    self._takeoff_height: float = params.get("takeoff_height", 0.85)
    self._airborne_contact_fraction: float = params.get(
      "airborne_contact_fraction", 0.5
    )
    self._inverted_gravity_z: float = params.get("inverted_gravity_z", 0.0)
    self._upright_gravity_z: float = params.get("upright_gravity_z", -0.5)
    self._landing_start_s: float = params.get("landing_start_s", 0.9)
    self._landing_contact_fraction: float = params.get("landing_contact_fraction", 0.5)
    self._pitch_direction: float = params.get("pitch_direction", -1.0)
    self._target_height: float = params.get("target_height", 0.76)
    self._pose_weight: float = params.get("pose_weight", 4.0)
    self._upright_weight: float = params.get("upright_weight", 2.0)
    self._height_weight: float = params.get("height_weight", 8.0)
    self._drift_weight: float = params.get("drift_weight", 2.0)
    self._speed_weight: float = params.get("speed_weight", 0.5)
    self._angular_velocity_scale: float = params.get("angular_velocity_scale", 0.25)

    self._max_stage = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    self._max_root_height = torch.zeros_like(self._max_stage)
    self._max_pitch_speed = torch.zeros_like(self._max_stage)
    self._apex_time = torch.zeros_like(self._max_stage)
    self._apex_xy = torch.zeros(env.num_envs, 2, dtype=torch.float, device=env.device)
    self._landing_time = torch.zeros_like(self._max_stage)
    self._ever_inverted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self._ever_recovered = torch.zeros_like(self._ever_inverted)
    self._ever_landed = torch.zeros_like(self._ever_inverted)
    self._fell = torch.zeros_like(self._ever_inverted)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._max_stage[env_ids] = 0.0
    self._max_root_height[env_ids] = 0.0
    self._max_pitch_speed[env_ids] = 0.0
    self._apex_time[env_ids] = 0.0
    self._apex_xy[env_ids] = 0.0
    self._landing_time[env_ids] = 0.0
    self._ever_inverted[env_ids] = False
    self._ever_recovered[env_ids] = False
    self._ever_landed[env_ids] = False
    self._fell[env_ids] = False

  def _update(self, env: ManagerBasedRlEnv) -> None:
    asset: Entity = env.scene[self._asset_cfg.name]
    current_time = _time(env)
    root_height = asset.data.root_link_pos_w[:, 2]
    root_xy = asset.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    pitch_speed = self._pitch_direction * _body_ang_vel_b(asset, self._asset_cfg)[:, 1]
    projected_gravity_z = _projected_gravity_b(asset, self._asset_cfg)[:, 2]
    foot_contact_fraction = _contact_fraction(env, self._feet_contact_sensor_name)

    took_off = (current_time >= self._takeoff_start_s) & (
      (foot_contact_fraction < self._airborne_contact_fraction)
      | (root_height > self._takeoff_height)
    )
    inverted = projected_gravity_z > self._inverted_gravity_z
    recovered = self._ever_inverted & (projected_gravity_z < self._upright_gravity_z)
    landed = (
      self._ever_recovered
      & (current_time >= self._landing_start_s)
      & (foot_contact_fraction >= self._landing_contact_fraction)
    )
    just_landed = landed & ~self._ever_landed

    self._ever_inverted |= inverted
    self._ever_recovered |= recovered
    self._ever_landed |= landed
    self._fell |= _contact_hit(
      env,
      self._body_contact_sensor_name,
      self._body_contact_force_threshold,
    )

    stage = torch.zeros_like(self._max_stage)
    stage = torch.where(took_off, torch.ones_like(stage), stage)
    stage = torch.where(self._ever_inverted, torch.full_like(stage, 2.0), stage)
    stage = torch.where(self._ever_recovered, torch.full_like(stage, 3.0), stage)
    stage = torch.where(self._ever_landed, torch.full_like(stage, 4.0), stage)
    new_apex = root_height > self._max_root_height
    self._max_stage = torch.maximum(self._max_stage, stage)
    self._max_root_height = torch.maximum(self._max_root_height, root_height)
    self._max_pitch_speed = torch.maximum(self._max_pitch_speed, pitch_speed)
    self._apex_time = torch.where(new_apex, current_time, self._apex_time)
    self._apex_xy = torch.where(new_apex[:, None], root_xy, self._apex_xy)
    self._landing_time = torch.where(just_landed, current_time, self._landing_time)


class backflip_fall(_BackflipStageTracker):
  """Episode-level fall indicator from non-foot ground contacts."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return self._fell.float()


class backflip_success(_BackflipStageTracker):
  """Episode-level success indicator: recovered, landed, and avoided a fall."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return (self._ever_landed & ~self._fell).float()


class backflip_progress(_BackflipStageTracker):
  """Maximum normalized progress through the coarse backflip stages."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return self._max_stage / 4.0


class backflip_max_stage(_BackflipStageTracker):
  """Maximum discrete stage reached in the current episode."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return self._max_stage


class backflip_stage_reached(_BackflipStageTracker):
  """Binary indicator that a given coarse backflip stage was reached."""

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    stage: int,
    **_: object,
  ) -> torch.Tensor:
    self._update(env)
    return (self._max_stage >= float(stage)).float()


class backflip_max_root_height(_BackflipStageTracker):
  """Maximum root height reached during the episode."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return self._max_root_height


class backflip_max_pitch_speed(_BackflipStageTracker):
  """Maximum pitch speed in the intended backflip direction."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return self._max_pitch_speed


class backflip_apex_time(_BackflipStageTracker):
  """Time of maximum root height in the current episode."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return self._apex_time


class backflip_apex_x(_BackflipStageTracker):
  """Forward displacement at maximum root height."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return self._apex_xy[:, 0]


class backflip_apex_y(_BackflipStageTracker):
  """Lateral displacement at maximum root height."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return self._apex_xy[:, 1]


class backflip_apex_xy_drift(_BackflipStageTracker):
  """Horizontal displacement at maximum root height."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return torch.linalg.vector_norm(self._apex_xy, dim=1)


class backflip_landing_time(_BackflipStageTracker):
  """First landing time after recovery, or 0 if no landing happened."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    return self._landing_time


class backflip_clean_landing_score(_BackflipStageTracker):
  """Composite final-pose quality score, gated by a successful landing."""

  def __call__(self, env: ManagerBasedRlEnv, **_: object) -> torch.Tensor:
    self._update(env)
    pose_error = _final_joint_pose_error(env, self._asset_cfg)
    upright_error = _final_upright_error(env, self._asset_cfg)
    height_error = _final_height_error(env, self._asset_cfg, self._target_height)
    drift = _final_xy_drift(env, self._asset_cfg)
    speed = _final_root_speed(
      env,
      self._asset_cfg,
      self._angular_velocity_scale,
    )
    cost = (
      self._pose_weight * pose_error
      + self._upright_weight * upright_error
      + self._height_weight * torch.square(height_error)
      + self._drift_weight * torch.square(drift)
      + self._speed_weight * torch.square(speed)
    )
    landed_without_fall = (self._ever_landed & ~self._fell).float()
    return torch.exp(-cost) * landed_without_fall
