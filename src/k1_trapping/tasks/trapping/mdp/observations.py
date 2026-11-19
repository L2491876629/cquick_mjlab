"""停球任务的观测函数（球的相对位姿/速度，机身系）。

`u^*(t)` 的 5 维不在这里 —— 它由 command term 产生，用 mjlab 自带的
`mdp.generated_commands(command_name="u_star")` 取即可（见 env_cfgs.py）。

## 为什么球观测要「机身系」

机房系（base frame）比世界系可部署：真机上机器人的绝对航向经常不可靠（视觉定位会跳），
但"球在我前方 1.2 m、偏右 20°"是相机/检测器直接给得出的。判据见
`obs-contract-methodology.md`：重力投影类量天然与 yaw 无关 ⇒ 整套 obs 不依赖绝对航向。

## 延迟与噪声不写在这里

延迟（`delay_min_lag` / `delay_max_lag`）与噪声（`noise=Unoise(...)`）是 **cfg 的字段**，
在 env_cfgs.py 里声明。这样同一套函数能同时给 actor（延迟+噪声）和 critic（真值）用。
"""

from __future__ import annotations

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse


def _rel_pos_b(env, ball_name: str, robot_name: str) -> torch.Tensor:
  ball: Entity = env.scene[ball_name]
  robot: Entity = env.scene[robot_name]
  rel = ball.data.root_link_pos_w - robot.data.root_link_pos_w
  return quat_apply_inverse(robot.data.root_link_quat_w, rel)


def ball_pos_b(
  env,
  ball_cfg: SceneEntityCfg | None = None,
  robot_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
  """球心在机身系的位置 $[x,y,z]$（m）。"""
  ball_cfg = ball_cfg or SceneEntityCfg("ball")
  robot_cfg = robot_cfg or SceneEntityCfg("robot")
  return _rel_pos_b(env, ball_cfg.name, robot_cfg.name)


def ball_vel_b(
  env,
  ball_cfg: SceneEntityCfg | None = None,
  robot_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
  """球在机身系的速度 $[v_x,v_y,v_z]$（m/s）。

  真机上球速是**估计量**（连续两帧检测差分 + 卡尔曼），误差比位置大得多 ⇒
  cfg 里给它的噪声要比位置大。仿真里可以直接读真值，但要装作不知道。
  """
  ball_cfg = ball_cfg or SceneEntityCfg("ball")
  robot_cfg = robot_cfg or SceneEntityCfg("robot")
  ball: Entity = env.scene[ball_cfg.name]
  robot: Entity = env.scene[robot_cfg.name]
  rel = ball.data.root_link_lin_vel_w - robot.data.root_link_lin_vel_w
  return quat_apply_inverse(robot.data.root_link_quat_w, rel)


def ball_speed(env, ball_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
  """球速标量（给 critic / 指标用）。"""
  ball_cfg = ball_cfg or SceneEntityCfg("ball")
  ball: Entity = env.scene[ball_cfg.name]
  return torch.norm(ball.data.root_link_lin_vel_w[:, :2], dim=1, keepdim=True)


def foot_vel_xy(env, robot_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
  """两只脚 site 的世界系水平速度 $[N,2,2]$（诊断用，不进 actor obs）。"""
  robot_cfg = robot_cfg or SceneEntityCfg(
    "robot", site_names=("left_foot", "right_foot")
  )
  robot: Entity = env.scene[robot_cfg.name]
  return robot.data.site_lin_vel_w[:, robot_cfg.site_ids, :2]
