"""Deployable observation terms for the 12-D trapping policy."""
from __future__ import annotations
import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

def _jrel(env, cfg: SceneEntityCfg):
    robot: Entity = env.scene[cfg.name]
    return robot.data.joint_pos[:, cfg.joint_ids] - robot.data.default_joint_pos[:, cfg.joint_ids]

def _jvel(env, cfg: SceneEntityCfg):
    robot: Entity = env.scene[cfg.name]
    return robot.data.joint_vel[:, cfg.joint_ids]

def leg_joint_pos(env, robot_cfg: SceneEntityCfg) -> torch.Tensor: return _jrel(env, robot_cfg)
def leg_joint_vel(env, robot_cfg: SceneEntityCfg) -> torch.Tensor: return _jvel(env, robot_cfg)
def upper_joint_pos(env, robot_cfg: SceneEntityCfg) -> torch.Tensor: return _jrel(env, robot_cfg)

def ball_pos_b(env, ball_cfg=None, robot_cfg=None):
    ball_cfg = ball_cfg or SceneEntityCfg("ball")
    robot_cfg = robot_cfg or SceneEntityCfg("robot")
    ball, robot = env.scene[ball_cfg.name], env.scene[robot_cfg.name]
    return quat_apply_inverse(robot.data.root_link_quat_w, ball.data.root_link_pos_w - robot.data.root_link_pos_w)

def ball_vel_b(env, ball_cfg=None, robot_cfg=None):
    ball_cfg = ball_cfg or SceneEntityCfg("ball")
    robot_cfg = robot_cfg or SceneEntityCfg("robot")
    ball, robot = env.scene[ball_cfg.name], env.scene[robot_cfg.name]
    return quat_apply_inverse(robot.data.root_link_quat_w, ball.data.root_link_lin_vel_w - robot.data.root_link_lin_vel_w)

def ball_speed(env, ball_cfg=None):
    ball = env.scene[(ball_cfg or SceneEntityCfg("ball")).name]
    return torch.linalg.vector_norm(ball.data.root_link_lin_vel_w[:, :2], dim=-1, keepdim=True)

def ball_visible(env, ball_cfg=None, robot_cfg=None):
    p = ball_pos_b(env, ball_cfg, robot_cfg)
    return ((p[:, 0] > 0.0) & torch.isfinite(p).all(-1)).float().unsqueeze(-1)

def foot_vel_xy(env, robot_cfg: SceneEntityCfg | None = None):
    robot_cfg = robot_cfg or SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))
    robot: Entity = env.scene[robot_cfg.name]
    return robot.data.site_lin_vel_w[:, robot_cfg.site_ids, :2]
