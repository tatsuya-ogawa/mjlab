from mjlab.tasks.backflip.config.g1.env_cfgs import unitree_g1_flat_backflip_env_cfg
from mjlab.tasks.backflip.config.g1.rl_cfg import unitree_g1_backflip_ppo_runner_cfg
from mjlab.tasks.registry import register_mjlab_task

register_mjlab_task(
  task_id="Mjlab-Backflip-Flat-Unitree-G1",
  env_cfg=unitree_g1_flat_backflip_env_cfg(),
  play_env_cfg=unitree_g1_flat_backflip_env_cfg(play=True),
  rl_cfg=unitree_g1_backflip_ppo_runner_cfg(),
)
