"""停球任务的 reset 事件：把球放到机器人前方并给一个朝向机器人的初速度。

## 为什么要自己写，不用 `mdp.reset_root_state_uniform`

它只支持"在默认位姿上加 xyz/yaw 偏移"，表达不出**极坐标**的来球条件
（距离 d、方位角 θ、球速 v 三者要一致：位置与速度方向必须是同一条射线）。
位置和速度不一致 ⇒ 球会"斜着滚过来"，接触时刻算不准，u* 的 t_c 全错。

## 为什么用 `env_origins` 而不是读机器人的当前位姿

在 reset 事件这一刻，派生量（`robot.data.root_link_pos_w`）**滞后一个物理子步**
（mj_step 先 forward 再积分），读到的是上一 episode 的残留。
而我们的 `reset_base` 把机器人固定在原点（见 env_cfgs），所以直接用
`env.scene.env_origins` 就精确等于机器人位置。这条是硬约束：
**改 reset_base 的 pose_range 就要同步改这个函数**。
"""

from __future__ import annotations

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg


def _resolve_env_ids(env, env_ids: torch.Tensor | None) -> torch.Tensor:
  if env_ids is None:
    return torch.arange(env.num_envs, device=env.device)
  return env_ids


def _stage_value(counter: int, stages: tuple[dict, ...], key: str):
  """按 `env.common_step_counter` 从阶段表里取当前值（取最后一个已越过的阶段）。"""
  value = stages[0][key]
  for st in stages:
    if counter >= st["step"]:
      value = st[key]
  return value


def reset_ball(
  env,
  env_ids: torch.Tensor | None,
  distance_range: tuple[float, float] = (1.0, 2.0),
  bearing_range: tuple[float, float] = (-0.785, 0.785),
  speed_range: tuple[float, float] = (0.5, 1.5),
  speed_stages: tuple[dict, ...] | None = None,
  ball_radius: float = 0.1032,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> None:
  """来球条件：距离 `distance_range`（m）、方位 `bearing_range`（rad，机体 +x 为 0）、
  速度 `speed_range`（m/s，**朝机器人**）。

  `speed_stages`：课程表，形如
      ({"step": 0, "speed_range": (0.5, 1.5)},
       {"step": 5000*24, "speed_range": (1.5, 2.5)},
       {"step": 15000*24, "speed_range": (2.5, 4.0)})
  `step` 单位是 **env step**（= 迭代数 × num_steps_per_env），不是迭代数。
  """
  idx = _resolve_env_ids(env, env_ids)
  n = len(idx)
  if n == 0:
    return

  if speed_stages is not None:
    speed_range = _stage_value(
      int(env.common_step_counter), tuple(speed_stages), "speed_range"
    )

  ball: Entity = env.scene[asset_cfg.name]
  device = env.device

  d = torch.empty(n, device=device).uniform_(float(distance_range[0]), float(distance_range[1]))
  th = torch.empty(n, device=device).uniform_(float(bearing_range[0]), float(bearing_range[1]))
  v = torch.empty(n, device=device).uniform_(float(speed_range[0]), float(speed_range[1]))

  origin = env.scene.env_origins[idx]
  radial = torch.stack([torch.cos(th), torch.sin(th)], dim=-1)  # [n,2] 球所在的方位

  pos = origin.clone()
  pos[:, :2] += d[:, None] * radial
  pos[:, 2] = origin[:, 2] + ball_radius

  quat = torch.zeros(n, 4, device=device)
  quat[:, 0] = 1.0  # 单位四元数（w,x,y,z）

  vel = torch.zeros(n, 6, device=device)
  vel[:, :2] = -v[:, None] * radial  # 朝机器人滚

  ball.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=idx)
  ball.write_root_link_velocity_to_sim(vel, env_ids=idx)


def reset_ball_stationary(
  env,
  env_ids: torch.Tensor | None,
  distance_range: tuple[float, float] = (0.6, 1.2),
  bearing_range: tuple[float, float] = (-0.785, 0.785),
  ball_radius: float = 0.1032,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> None:
  """静球工况（B0 对照：球不动，人走过去停）。速度全零。"""
  reset_ball(
    env,
    env_ids,
    distance_range=distance_range,
    bearing_range=bearing_range,
    speed_range=(0.0, 0.0),
    speed_stages=None,
    ball_radius=ball_radius,
    asset_cfg=asset_cfg,
  )
