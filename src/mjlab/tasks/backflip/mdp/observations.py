from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def previous_action(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Previous raw policy action."""
  return env.action_manager.prev_action


def backflip_phase(
  env: "ManagerBasedRlEnv",
  period_s: float = 4.0,
) -> torch.Tensor:
  """Sinusoidal time features matching the Genesis backflip observation."""
  phase = torch.pi * env.episode_length_buf[:, None] * env.step_dt / period_s
  return torch.cat(
    [
      torch.sin(phase),
      torch.cos(phase),
      torch.sin(phase / 2.0),
      torch.cos(phase / 2.0),
      torch.sin(phase / 4.0),
      torch.cos(phase / 4.0),
    ],
    dim=-1,
  )


def root_height(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Root link height above the world frame."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2:3]
