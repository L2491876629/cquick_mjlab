"""K1 停球（trapping）环境配置 —— 在 booster_mjlab 的 K1 平地行走任务上改。

## 改动清单（对着立项书看）

| 面 | 改了什么 | 判据/出处 |
|---|---|---|
| 场景 | 加一个 FIFA 4 号球实体（`environment/ball`，物理已标定） | 附件3 §4.3 |
| 传感器 | 加 `ball_foot_contact`（球 ↔ 两只脚） | 奖励 27/29/31 都要它 |
| 动作 | 只动 **12 个腿关节**（22 → 12），臂/头保持默认站姿 | 立项书 §6.6 |
| 命令 | `twist`（速度指令）换成 **`u_star`**（5 维速度剖面） | 立项书 §6.1 |
| 观测 | 去掉 `command`，加 `u_star`(5) + 球位置(3) + 球速度(3) | 立项书 §6.2 |
| 奖励 | 去掉 2 项速度跟踪；换 3 项为**接触窗口门控**版；加 7 项停球奖励 | 附件3 §3、§4 |
| 事件 | `reset_base` 固定原点；加 `reset_ball`（极坐标来球）+ 球摩擦/惯量 DR | 附件3 §4.3 |
| 课程 | 去掉 `command_vel`（没有速度指令了），球速课程写在 `reset_ball` 的 `speed_stages` | 附件3 §6 |
| episode | 20 s → **4 s**（球 1–2 m、2.5 m/s：1 s 到位 + 1.5 s settle 足够） | — |

## ★ 权重口径换算（最容易错的地方）

mjlab 的权重是**每秒**口径：`每步奖励 = func() × weight × dt`，dt=0.02。
附件3 的权重是**每步**口径（B-Human 风格）。所以本文件的停球权重全部 ×50：

    附件3 的 +10（成功，一次） ⇒ 这里 500，×0.02 = **+10**

`_PER_SEC = 1/dt = 50.0` 就是为了这个，别把附件3 的数字直接抄进来。
"""

from __future__ import annotations

import math

from booster_mjlab.environment.ball.ball_constants import get_ball_cfg
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg
from booster_mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg
from cquick_mjlab.tasks.trapping.mdp.trapping_action import TrappingActionCfg

# 关节名 / 动作 scale / 默认站姿的唯一来源（部署契约也用这一份，见 trapping/contract.py）
from cquick_mjlab.tasks.trapping.contract import (
  ARM_JOINTS,
  LEG_ACTION_SCALE,
  LEG_JOINTS,
  HEAD_JOINTS,
)

import mjlab.envs.mdp as base_mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as vel_mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from cquick_mjlab.tasks.trapping.mdp import events as trap_events
from cquick_mjlab.tasks.trapping.mdp import observations as trap_obs
from cquick_mjlab.tasks.trapping.mdp import rewards as trap_rew
from cquick_mjlab.tasks.trapping.mdp.u_star import UStarCommandCfg


#: 1/dt：把附件3 的「每步」权重换成 mjlab 的「每秒」权重（见文件头）。
_PER_SEC: float = 50.0

#: FIFA 4 号球（HSL 2026 Middle 允许 3/4 号，见 config/ball_calib.py）。
BALL_SIZE: int = 4
BALL_RADIUS: float = 0.1032

#: 动作 scale 来自 contract.py（与导出 metadata 共用同一份，不再各写一份）。
#: 上游 K1_ACTION_SCALE 是「正则 → scale」，这里已经按 12 个腿关节展开好了。

_FEET_SITES = ("left_foot", "right_foot")


def make_trapping_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """构造停球任务的环境配置。"""
  cfg = booster_k1_flat_env_cfg(play=play)

  # ---------------------------------------------------------------- 场景
  if cfg.scene.entities is None:
    raise RuntimeError("上游 K1 平地任务没有 entities，配置基线变了，先看 env_cfgs.py")
  cfg.scene.entities["ball"] = get_ball_cfg(size=BALL_SIZE, ball_pos=(1.5, 0.0, None))

  # 球-脚接触传感器（奖励 27/29/31 与 u* 的 t_c 判定都要它）
  ball_foot_contact = ContactSensorCfg(
    name="ball_foot_contact",
    # ⚠️ 顺序不能反：secondary 在 mode="subtree" 下只把 pattern 当**字面名**返回、
    # 不做正则解析（contact_sensor.py::_resolve_single_secondary），所以"两只脚的
    # 正则"必须放在 primary 位；球放 secondary（单个 body 名）。
    primary=ContactMatch(
      mode="subtree", pattern=r"^(left_foot_link|right_foot_link)$", entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern="ball", entity="ball"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  cfg.scene.sensors = (*cfg.scene.sensors, ball_foot_contact)

  # 球会引入新的接触对 ⇒ 抬高每 world 的接触上限（超限是静默丢接触，不报错）
  cfg.sim.nconmax = max(cfg.sim.nconmax or 50, 80)

  # Final deployable contract: 12 leg joint targets only.
  # The custom term still writes all 22 physical joints every physics substep.
  cfg.actions = {
    "joint_pos": TrappingActionCfg(
      entity_name="robot",
      leg_scale={name: LEG_ACTION_SCALE[name] for name in LEG_JOINTS},
      ball_entity_name="ball",
    )
  }

  # ---------------------------------------------------------------- 命令
  # u_star 是我们的"脚速剖面"；twist 留一个**全零**的，因为上游有 7 项奖励是
  # "按速度指令条件化"的（upright / air_time / foot_clearance / foot_slip /
  # soft_landing / upper_body_posture / standing_pose_l1）。零指令 ⇒ 它们进"站定"档，
  # 正是我们要的（身体别乱走，脚在动）。删掉 twist 会直接 KeyError。
  cfg.commands = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      rel_standing_envs=1.0,
      rel_heading_envs=0.0,
      rel_forward_envs=0.0,
      heading_command=False,
      debug_vis=False,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(0.0, 0.0),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(0.0, 0.0),
        heading=None,  # heading_command=False 时必须为 None（上游会断言）
      ),
    ),
    "u_star": UStarCommandCfg(
      resampling_time_range=(1.0e9, 1.0e9),  # 只在 reset 时重采样（episode 内不变）
      debug_vis=False,
      ball_radius=BALL_RADIUS,
      perception_delay_steps=2,  # σ_t = 2 × 20 ms = 40 ms
      v_threshold=0.15,
      T_settle=1.5,
      max_ball_foot_dist=0.12,
      side_threshold=0.70,
    )
  }

  # Current runtime actor shape is derived from the terms below; the plan leaves
  # the final deployment observation dimension open until both endpoints are checked.
  # 3+3+12+12+12+5+3+3+10+1 = 64.
  leg_cfg = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
  upper_cfg = SceneEntityCfg("robot", joint_names=(*HEAD_JOINTS, *ARM_JOINTS))
  actor_terms = {
    "base_ang_vel": cfg.observations["actor"].terms["base_ang_vel"],
    "projected_gravity": cfg.observations["actor"].terms["projected_gravity"],
    "leg_joint_pos": ObservationTermCfg(func=trap_obs.leg_joint_pos, params={"robot_cfg": leg_cfg}),
    "leg_joint_vel": ObservationTermCfg(func=trap_obs.leg_joint_vel, params={"robot_cfg": leg_cfg}),
    # 名字用 last_action（= 观测内容），与 deployment_contract 的 64 维声明逐字一致；
    # 上游叫这个 term "actions"，改动只影响日志里的 term 名，不影响物理或网络输入。
    "last_action": ObservationTermCfg(func=base_mdp.last_action),
    "u_star": ObservationTermCfg(func=base_mdp.generated_commands, params={"command_name": "u_star"}),
    "ball_pos_b": ObservationTermCfg(func=trap_obs.ball_pos_b, noise=Unoise(n_min=-0.02, n_max=0.02), delay_min_lag=2, delay_max_lag=6, delay_hold_prob=0.5),
    "ball_vel_b": ObservationTermCfg(func=trap_obs.ball_vel_b, noise=Unoise(n_min=-0.15, n_max=0.15), delay_min_lag=2, delay_max_lag=6, delay_hold_prob=0.5),
    "upper_joint_pos": ObservationTermCfg(func=trap_obs.upper_joint_pos, params={"robot_cfg": upper_cfg}),
    "ball_visible": ObservationTermCfg(func=trap_obs.ball_visible),
  }
  critic_terms = dict(cfg.observations["critic"].terms)
  critic_terms.pop("command", None)
  critic_terms["u_star"] = ObservationTermCfg(func=base_mdp.generated_commands, params={"command_name": "u_star"})
  critic_terms["ball_pos_b"] = ObservationTermCfg(func=trap_obs.ball_pos_b)
  critic_terms["ball_vel_b"] = ObservationTermCfg(func=trap_obs.ball_vel_b)
  critic_terms["ball_speed"] = ObservationTermCfg(func=trap_obs.ball_speed)
  cfg.observations = {
    "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True, enable_corruption=True),
    "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True, enable_corruption=False),
  }

  # ---------------------------------------------------------------- 奖励
  rews = cfg.rewards
  # 1) 速度指令跟踪没了（换成脚速跟踪 u*）
  rews.pop("track_linear_velocity", None)
  rews.pop("track_angular_velocity", None)
  # standing_pose_l1 在"零指令"档会被激活（weight −0.5），它罚的是"腿部偏离默认站姿"
  # —— 正是我们要做的后撤动作 ⇒ 必须摘掉，否则机制被自己的奖励按住。
  rews.pop("standing_pose_l1", None)

  # 2) 三项步态奖励换成「接触窗口内归零」版（附件3 §3.2）
  #
  # 还有一个坑：这 5 项（air_time / foot_clearance / foot_swing_height / foot_slip /
  # soft_landing）上游都用 `active = (|cmd| > command_threshold)` 门控。我们把 twist
  # 指令设成**全零**（停球时身体不按速度指令走），于是它们会**全部静默失效**。
  # 但它们对 sim2real 有用（抬脚高度、支撑脚别打滑），所以这里把阈值改成 −1
  # ⇒ 恒定激活，只由我们的接触窗口 `m_win` 关掉。
  for _name in ("air_time", "foot_clearance", "foot_swing_height", "foot_slip", "soft_landing"):
    if _name in rews:
      rews[_name].params = {**rews[_name].params, "command_threshold": -1.0}

  if "air_time" in rews:
    rews["air_time"].func = trap_rew.feet_air_time_gated
    rews["air_time"].params = {**rews["air_time"].params, "command_name": "u_star"}
  if "foot_clearance" in rews:
    rews["foot_clearance"].func = trap_rew.feet_clearance_gated
    rews["foot_clearance"].params = {
      **rews["foot_clearance"].params,
      "command_name": "u_star",
    }
  if "foot_swing_height" in rews:
    rews["foot_swing_height"].func = trap_rew.feet_swing_height_gated
    rews["foot_swing_height"].params = {
      **rews["foot_swing_height"].params,
    }

  # 3) 停球 7 项（权重 = 附件3 的每步权重 × 50）
  robot_feet = SceneEntityCfg("robot", site_names=_FEET_SITES)
  rews["r_track"] = RewardTermCfg(
    func=trap_rew.track_foot_velocity,
    weight=-5.0 * _PER_SEC,
    params={"command_name": "u_star", "robot_cfg": robot_feet},
  )
  rews["r_decel"] = RewardTermCfg(
    func=trap_rew.ball_speed_reduction,
    weight=+5.0 * _PER_SEC,
    params={"command_name": "u_star"},
  )
  rews["r_align"] = RewardTermCfg(
    func=trap_rew.stay_with_ball,
    weight=-3.0 * _PER_SEC,
    params={"command_name": "u_star", "max_dist": 0.12},
  )
  rews["r_contact"] = RewardTermCfg(
    func=trap_rew.side_contact,
    weight=+2.0 * _PER_SEC,
    params={"command_name": "u_star"},
  )
  rews["r_settle"] = RewardTermCfg(
    func=trap_rew.settle_progress,
    weight=+3.0 * _PER_SEC,
    params={"command_name": "u_star"},
  )
  rews["r_rebound"] = RewardTermCfg(
    func=trap_rew.reverse_out,
    weight=-10.0 * _PER_SEC,
    params={"command_name": "u_star"},
  )
  rews["r_success"] = RewardTermCfg(
    func=trap_rew.trapping_success,
    weight=+10.0 * _PER_SEC,
    params={"command_name": "u_star"},
  )
  # 4) 摔了一次性扣 −10（与成功 +10 对称）—— 11-28 那次的死因就是"没有代价的摔倒"
  #    判据直接读 termination_manager 的非超时终止，不另写一套接触判断。
  rews["r_terminal"] = RewardTermCfg(
    func=trap_rew.terminal_fall_penalty,
    weight=-10.0 * _PER_SEC,
  )
  # 5) action_rate_l2 降权：它与"快速后撤吸能"直接冲突，且是最大的常规负项
  #    （−0.1 → −0.05）。若回放出现高频抖动，再加回去。
  if "action_rate_l2" in rews:
    rews["action_rate_l2"].weight = -0.05

  # ---------------------------------------------------------------- 事件
  # 机器人固定在原点朝向 +x：stop 类任务变量是球，不是地形/起点
  # ⚠️ 改这里就要同步改 mdp/events.py::reset_ball（它用 env_origins 当机器人位置）
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (0.0, 0.0),
    "y": (0.0, 0.0),
    "z": (0.01, 0.03),
    "yaw": (0.0, 0.0),
  }
  cfg.events["reset_base"].params["velocity_range"] = {
    "x": (0.0, 0.0),
    "y": (0.0, 0.0),
    "z": (0.0, 0.0),
    "roll": (0.0, 0.0),
    "pitch": (0.0, 0.0),
    "yaw": (0.0, 0.0),
  }

  cfg.events["reset_ball"] = EventTermCfg(
    func=trap_events.reset_ball,
    mode="reset",
    params={
      # 距离压到 0.9–1.6 m：stage0 球速 1.0–1.8 m/s ⇒ 0.5–1.6 s 到位，
      # 4 s 的 episode 里"等球"占不到一半（太远太慢 ⇒ 一个 episode 都在等）
      "distance_range": (0.9, 1.6),
      "bearing_range": (-math.pi / 4, math.pi / 4),  # ±45°
      "ball_radius": BALL_RADIUS,
      "asset_cfg": SceneEntityCfg("ball"),
      # 课程：球速 0.5–1.5 → 1.5–2.5 → 2.5–4.0（step 单位 = env step）
      "speed_stages": (
        {"step": 0, "speed_range": (1.0, 1.8)},
        {"step": 5000 * 24, "speed_range": (1.8, 2.6)},
        {"step": 15000 * 24, "speed_range": (2.6, 4.0)},
      ),
    },
  )

  # 球的物理 DR：摩擦三轴 ±20%，惯量 ±6%（C_r 决定球能滚多远，是最敏感的量）
  cfg.events["ball_friction"] = EventTermCfg(
    mode="startup",
    func=base_mdp.dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("ball", geom_names=("ball_collision",)),
      "operation": "scale",
      "ranges": (0.8, 1.2),
      "axes": [0, 1, 2],
      "shared_random": True,
    },
  )
  cfg.events["ball_inertia"] = EventTermCfg(
    mode="startup",
    func=base_mdp.dr.pseudo_inertia,
    params={
      "asset_cfg": SceneEntityCfg("ball", body_names=("ball",)),
      "alpha_range": (-0.06, 0.06),
      "t_range": (0.0, 0.0),
    },
  )

  # ---------------------------------------------------------------- 课程/时长
  cfg.curriculum.pop("command_vel", None)  # 没有速度指令
  cfg.episode_length_s = 4.0

  # ---------------------------------------------------------------- 自检
  _assert_reward_budget(cfg)
  return cfg


def _assert_reward_budget(cfg: ManagerBasedRlEnvCfg) -> None:
  """上线前的机械自检：踢球类奖励必须为零，且 8 项停球奖励都在表里。"""
  banned = ("track_linear_velocity", "track_angular_velocity", "ball_kick", "ball_walk")
  for name in cfg.rewards:
    assert not name.startswith(banned), (
      f"奖励表里还有 '{name}'：停球任务下它会把策略教成踢球/追球（附件3 §3）"
    )
  need = (
    "r_track",
    "r_align",
    "r_contact",
    "r_decel",
    "r_settle",
    "r_rebound",
    "r_success",
    "r_terminal",
  )
  for name in need:
    assert name in cfg.rewards, f"缺停球奖励项 '{name}'"
  assert "u_star" in cfg.commands, "命令项必须是 u_star"
  for name in ("ball_pos_b", "ball_vel_b", "u_star"):
    assert name in cfg.observations["actor"].terms, f"actor 观测缺 '{name}'"
