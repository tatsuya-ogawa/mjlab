from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, TerrainHeightSensor
from mjlab.utils.lab_api.math import (
  quat_apply_inverse,
  quat_from_angle_axis,
  quat_mul,
)
from mjlab.utils.string import resolve_expr

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


class _ActionWithTargets(Protocol):
  target_names: list[str]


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


def pitch_angular_velocity_reward(
  env: ManagerBasedRlEnv,
  spin_start_s: float,
  spin_end_s: float,
  max_abs_velocity: float = 7.2,
  direction: float = -1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward pitch angular velocity during the flip window."""
  asset: Entity = env.scene[asset_cfg.name]
  current_time = _time(env)
  ang_vel_y = _body_ang_vel_b(asset, asset_cfg)[:, 1]
  reward = direction * ang_vel_y.clamp(
    min=-max_abs_velocity,
    max=max_abs_velocity,
  )
  active = (current_time > spin_start_s) & (current_time < spin_end_s)
  return reward * active.float()


def yaw_angular_velocity_l1(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize yaw spin while flipping."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.abs(_body_ang_vel_b(asset, asset_cfg)[:, 2])


def vertical_velocity_reward(
  env: ManagerBasedRlEnv,
  start_s: float,
  end_s: float,
  max_velocity: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward upward velocity during takeoff."""
  asset: Entity = env.scene[asset_cfg.name]
  current_time = _time(env)
  lin_vel_z = asset.data.root_link_lin_vel_w[:, 2].clamp(max=max_velocity)
  active = (current_time > start_s) & (current_time < end_s)
  return lin_vel_z * active.float()


def backflip_orientation_control(
  env: ManagerBasedRlEnv,
  spin_start_s: float,
  spin_duration_s: float,
  direction: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from a scheduled full pitch rotation."""
  asset: Entity = env.scene[asset_cfg.name]
  current_time = _time(env)
  phase = (current_time - spin_start_s).clamp(min=0.0, max=spin_duration_s)
  angle = direction * 2.0 * torch.pi * phase / spin_duration_s
  axis = torch.tensor((0.0, 1.0, 0.0), device=env.device).repeat(env.num_envs, 1)
  pitch_quat = quat_from_angle_axis(angle, axis)
  initial_quat = asset.data.default_root_state[:, 3:7]
  desired_quat = quat_mul(pitch_quat, initial_quat)
  desired_projected_gravity = quat_apply_inverse(desired_quat, asset.data.gravity_vec_w)
  projected_gravity = _projected_gravity_b(asset, asset_cfg)
  return torch.sum(torch.square(projected_gravity - desired_projected_gravity), dim=1)


def feet_height_before_backflip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  before_s: float,
) -> torch.Tensor:
  """Keep feet low before takeoff, as in the Genesis backflip reward."""
  current_time = _time(env)
  height_sensor = env.scene[sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor)
  foot_height = height_sensor.data.heights.clamp(min=0.0)
  return torch.sum(foot_height, dim=1) * (current_time < before_s).float()


def height_control(
  env: ManagerBasedRlEnv,
  target_height: float,
  before_s: float,
  after_s: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Keep the root near nominal height before takeoff and after recovery."""
  asset: Entity = env.scene[asset_cfg.name]
  current_time = _time(env)
  active = (current_time < before_s) | (current_time > after_s)
  height_error = torch.square(target_height - asset.data.root_link_pos_w[:, 2])
  return height_error * active.float()


class mirrored_action_l2:
  """Penalize left/right action asymmetry for humanoid paired joints."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    term = env.action_manager.get_term(cfg.params.get("action_name", "joint_pos"))
    target_names = cast(_ActionWithTargets, term).target_names
    name_to_idx = {name: i for i, name in enumerate(target_names)}

    pair_indices: list[tuple[int, int]] = []
    pair_signs: list[float] = []
    for left_name, left_idx in name_to_idx.items():
      if not left_name.startswith("left_"):
        continue
      right_name = "right_" + left_name[len("left_") :]
      right_idx = name_to_idx.get(right_name)
      if right_idx is None:
        continue
      pair_indices.append((left_idx, right_idx))
      pair_signs.append(self._mirror_sign(left_name))

    self._left_ids = torch.tensor(
      [left for left, _ in pair_indices],
      device=env.device,
      dtype=torch.long,
    )
    self._right_ids = torch.tensor(
      [right for _, right in pair_indices],
      device=env.device,
      dtype=torch.long,
    )
    self._signs = torch.tensor(pair_signs, device=env.device, dtype=torch.float32)

  @staticmethod
  def _mirror_sign(joint_name: str) -> float:
    if any(axis_name in joint_name for axis_name in ("_roll_", "_yaw_")):
      return -1.0
    return 1.0

  def __call__(self, env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
    del action_name  # Resolved once in __init__.
    if len(self._left_ids) == 0:
      return torch.zeros(env.num_envs, device=env.device)
    actions = env.action_manager.action
    diff = actions[:, self._left_ids] - self._signs * actions[:, self._right_ids]
    return torch.mean(torch.square(diff), dim=1)


def gravity_y_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize lateral gravity projection."""
  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = _projected_gravity_b(asset, asset_cfg)
  return torch.square(projected_gravity[:, 1])


def feet_lateral_distance_l2(
  env: ManagerBasedRlEnv,
  target_width: float,
  asset_cfg: SceneEntityCfg,
  start_s: float = 0.0,
  end_s: float = float("inf"),
) -> torch.Tensor:
  """Penalize deviations from a symmetric foot stance width in body frame."""
  asset: Entity = env.scene[asset_cfg.name]
  foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
  root_pos_w = asset.data.root_link_pos_w[:, None, :]
  root_quat_w = asset.data.root_link_quat_w[:, None, :].expand(
    -1, foot_pos_w.shape[1], -1
  )
  foot_pos_b = quat_apply_inverse(root_quat_w, foot_pos_w - root_pos_w)
  desired_y = torch.tensor(
    (target_width / 2.0, -target_width / 2.0),
    device=env.device,
    dtype=foot_pos_b.dtype,
  )
  if foot_pos_b.shape[1] != 2:
    desired_y = torch.linspace(
      target_width / 2.0,
      -target_width / 2.0,
      foot_pos_b.shape[1],
      device=env.device,
      dtype=foot_pos_b.dtype,
    )
  current_time = _time(env)
  active = (current_time >= start_s) & (current_time < end_s)
  distance_error = torch.sum(torch.square(foot_pos_b[:, :, 1] - desired_y), dim=1)
  return distance_error * active.float()


class body_ground_contact_spike:
  """One-shot penalty when a non-foot body part first contacts the ground."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg  # Parameters are read at call time by the reward manager.
    self._penalized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._penalized[env_ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_threshold: float = 1.0,
    start_s: float = 0.0,
    end_s: float = float("inf"),
    normalize_by_dt: bool = True,
  ) -> torch.Tensor:
    current_time = _time(env)
    active = (current_time >= start_s) & (current_time < end_s)
    hit = _contact_hit(env, sensor_name, force_threshold)
    event = active & hit & ~self._penalized
    self._penalized |= event
    scale = 1.0 / env.step_dt if normalize_by_dt else 1.0
    return event.float() * scale


class timed_joint_pose_l2:
  """Penalize joint-pose error in a scheduled time window."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    asset: Entity = env.scene[self._asset_cfg.name]
    joint_ids = self._asset_cfg.joint_ids
    if isinstance(joint_ids, slice):
      joint_ids = list(range(asset.num_joints))
    self._joint_ids = torch.tensor(joint_ids, dtype=torch.long, device=env.device)

    target: dict[str, float] | None = cfg.params.get("target")
    if target is None:
      self._target_pos = asset.data.default_joint_pos[:, self._joint_ids]
    else:
      joint_names = tuple(asset.joint_names[i] for i in joint_ids)
      default_values = asset.data.default_joint_pos[0, self._joint_ids].tolist()
      target_values = resolve_expr(target, joint_names)
      merged_values = [
        default if target_value is None else target_value
        for default, target_value in zip(default_values, target_values, strict=True)
      ]
      self._target_pos = torch.tensor(
        merged_values,
        dtype=torch.float,
        device=env.device,
      ).expand(env.num_envs, -1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    start_s: float,
    end_s: float,
    **_: object,
  ) -> torch.Tensor:
    current_time = _time(env)
    active = (current_time >= start_s) & (current_time < end_s)
    asset: Entity = env.scene[self._asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, self._joint_ids]
    pose_error = torch.mean(torch.square(joint_pos - self._target_pos), dim=1)
    return pose_error * active.float()
