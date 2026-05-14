"""Tests specific to backflip tasks."""

import pytest

from mjlab.asset_zoo.robots import G1_ACTION_SCALE
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg


def test_g1_backflip_task_registered() -> None:
  assert "Mjlab-Backflip-Flat-Unitree-G1" in list_tasks()


def test_g1_backflip_has_required_sensors() -> None:
  cfg = load_env_cfg("Mjlab-Backflip-Flat-Unitree-G1")

  assert cfg.scene.sensors is not None
  sensor_names = {sensor.name for sensor in cfg.scene.sensors}
  assert "foot_height_scan" in sensor_names
  assert "feet_ground_contact" in sensor_names
  assert "self_collision" in sensor_names
  assert "body_ground_contact" in sensor_names


def test_g1_backflip_has_correct_action_scale() -> None:
  cfg = load_env_cfg("Mjlab-Backflip-Flat-Unitree-G1")

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  assert joint_pos_action.scale == G1_ACTION_SCALE


def test_g1_backflip_allows_full_rotation() -> None:
  cfg = load_env_cfg("Mjlab-Backflip-Flat-Unitree-G1")

  assert cfg.episode_length_s == 2.5
  assert "fell_over" not in cfg.terminations
  assert "time_out" in cfg.terminations
  assert "orientation_control" in cfg.rewards
  assert "pitch_ang_vel" in cfg.rewards


def test_g1_backflip_scales_timing_with_episode_length() -> None:
  cfg = load_env_cfg("Mjlab-Backflip-Flat-Unitree-G1")

  assert cfg.observations["actor"].terms["phase"].params["period_s"] == pytest.approx(
    5.0
  )
  assert cfg.rewards["pitch_ang_vel"].params["spin_start_s"] == pytest.approx(0.625)
  assert cfg.rewards["pitch_ang_vel"].params["spin_end_s"] == pytest.approx(1.25)
  assert cfg.rewards["vertical_velocity"].params["end_s"] == pytest.approx(0.9375)
  assert cfg.rewards["height_control"].params["after_s"] == pytest.approx(2.0625)
  assert cfg.rewards["feet_distance"].params["start_s"] == pytest.approx(1.375)
  assert cfg.metrics["landing_time"].params["landing_start_s"] == pytest.approx(1.125)


def test_g1_backflip_stages_landing_posture() -> None:
  cfg = load_env_cfg("Mjlab-Backflip-Flat-Unitree-G1")

  assert cfg.rewards["air_tuck_pose"].params["start_s"] == pytest.approx(0.625)
  assert cfg.rewards["air_tuck_pose"].params["end_s"] == pytest.approx(1.375)
  assert cfg.rewards["landing_crouch_pose"].params["start_s"] == pytest.approx(1.375)
  assert cfg.rewards["landing_crouch_pose"].params["end_s"] == pytest.approx(2.0625)
  assert cfg.rewards["stand_extend_pose"].params["start_s"] == pytest.approx(2.0625)
  assert cfg.rewards["stand_extend_pose"].params["end_s"] == pytest.approx(2.5)


def test_g1_backflip_logs_episode_metrics() -> None:
  cfg = load_env_cfg("Mjlab-Backflip-Flat-Unitree-G1")

  expected_metrics = {
    "fall",
    "success",
    "progress",
    "max_stage",
    "stage_0_prep",
    "stage_1_takeoff",
    "stage_2_inverted",
    "stage_3_recovered",
    "stage_4_landed",
    "max_root_height",
    "max_pitch_speed",
    "apex_time",
    "apex_x",
    "apex_y",
    "apex_xy_drift",
    "landing_time",
    "final_joint_pose_error",
    "final_upright_error",
    "final_height_error",
    "final_xy_drift",
    "final_root_speed",
    "clean_landing_score",
  }

  assert expected_metrics.issubset(cfg.metrics)
  for metric_name in expected_metrics:
    assert cfg.metrics[metric_name].reduce == "last"


def test_g1_backflip_play_mode() -> None:
  cfg = load_env_cfg("Mjlab-Backflip-Flat-Unitree-G1", play=True)

  assert cfg.episode_length_s >= 1e9
  assert cfg.observations["actor"].enable_corruption is False
