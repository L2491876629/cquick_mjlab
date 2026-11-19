"""u*(t) 速度剖面 —— 把立项书 §6.1 的解析生成器做成 mjlab 的 command term。

## 这个模块在做什么

停球的有效控制量是**接触期的脚速**。我们不把它交给网络"自己悟"，而是算一条
时变的参考曲线 $u^*(t)$，作为**观测**（5 维）和**奖励**（脚速跟踪项）喂给策略：

    u*(t) = v · s(t) · n̂

    s(t) = 0                          t < t_c - T_lead      （还没到时候）
           (t - (t_c - T_lead))/T_lead   t_c - T_lead ≤ t < t_c   （爬升）
           1 - (t - t_c)/T               t_c ≤ t ≤ t_c + T       （跟着球一起减速）
           0                          t > t_c + T            （窗口结束）

    T = clip(2·s_max / v, T_min, T_max)       （§6.1 三约束定的减速时长）

- $v$、$n̂$：来球速度大小与方向（**用感知到的球状态算，不是真值**）
- $t_c$：预测的接触时刻，由"球心到脚的距离 / 球速"估出来，每步重算
- $T_{lead}$：提前量，保证接触瞬间脚速已经到 $v$

## 为什么用 command term 而不是观测函数

因为它是**有状态**的（每个 episode 一条计划、要记 $t_c$／接触时刻／settle 计时），
而 mjlab 的观测项是无状态函数。command term 天生有 `reset()` 与 `compute()`，
且 `generated_commands` 观测函数能直接把它取出来进 obs。

## 五维命令（进 actor 观测）

    0: u*_x / v_obs_max
    1: u*_y / v_obs_max
    2: T_left / T          窗口剩余比例（1 → 0）
    3: phase_pre           接触前爬升相位（0 → 1）
    4: phase_post          接触后减速相位（0 → 1）

> 注意：除这 5 维外，本 term 还把**奖励要用的量**挂在自己身上（window_mask、
> ball_speed、contact_mask、first_contact…），奖励函数直接读 term 的属性，
> 不再各自维护状态（mjlab 的奖励项是无状态函数）。

## 感知延迟（σ_t）

计划用的是**延迟 k 步**的球状态（`perception_delay_steps`，默认 2 步 = 40 ms），
不是仿真真值 —— 这正是立项书 §12.1 的四级降级入口：改这个数就扫出一条 σ_t 曲线。
真值球状态只给 critic（特权观测）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse


def _ball_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("ball")


def _robot_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))


@dataclass(kw_only=True)
class UStarCommandCfg(CommandTermCfg):
  """$u^*(t)$ 生成器的配置。默认值全部来自立项书 §6.1 的算例（v=2.5 m/s）。"""

  ball_cfg: SceneEntityCfg = field(default_factory=_ball_cfg)
  robot_cfg: SceneEntityCfg = field(default_factory=_robot_cfg)
  contact_sensor_name: str = "ball_foot_contact"

  # --- 几何 ---
  ball_radius: float = 0.1032
  """FIFA 4 号球 r=0.1032 m（HSL 2026 Middle 允许 3/4 号，见 config/ball_calib.py）。"""
  contact_gap: float = 0.02
  """脚面到 `foot` site 原点的余量（估计值，P3 标定）。"""

  # --- 剖面参数 ---
  stroke_max: float = 0.22
  """单步行程上限 0.22 m（URDF 量出的腿可达后撤量）。"""
  acc_max: float = 46.0
  """腿末端加速度上限 46 m/s²（$a_{max}=|J^{-1}|\\tau_{max}/m$）。"""
  T_min: float = 0.054
  T_max: float = 0.18
  T_lead: float = 0.04
  """接触前提前量 40 ms（= 2 个策略步）。"""
  u_max: float = 6.1
  """脚末端速度上限 6.1 m/s（URDF 关节速度极限推出来的）。"""
  v_obs_max: float = 6.1
  """归一化除数（进 obs 用）。"""

  # --- 感知 ---
  perception_delay_steps: int = 2
  """球观测延迟步数 k：σ_t = k · dt。默认 2 步 = 40 ms（真机保守值）。"""

  # --- 判据（奖励里用，和附件3 一致）---
  v_threshold: float = 0.15
  """判据 R1：球速 < 0.15 m/s 算停住。"""
  T_settle: float = 1.5
  """settle 计时上限（课程里从 0.3 抬到 1.5）。"""
  max_ball_foot_dist: float = 0.12
  """"不分离"判据：球心到脚 site 的水平距离上限。"""
  reverse_check_delay: float = 0.10
  """接触后多久检查是否被弹回去（s）。"""
  side_threshold: float = 0.70
  """侧面接触判据 |u_y| ≤ c（课程 0 → 0.70，照 Joga 表 VII）。"""
  success_foot_dist: float = 0.6
  """R2：停住时球离触球脚多远算成功。"""

  def build(self, env) -> "UStarCommand":
    return UStarCommand(self, env)


class UStarCommand(CommandTerm):
  """时变速度剖面生成器。"""

  cfg: UStarCommandCfg

  def __init__(self, cfg: UStarCommandCfg, env):
    super().__init__(cfg, env)
    self._step_dt: float = float(env.step_dt)
    n, d = self.num_envs, self.device

    # 每个 episode 的计划
    self._t = torch.zeros(n, device=d)
    self._t_c = torch.zeros(n, device=d)
    self._T = torch.full((n,), cfg.T_max, device=d)
    self._v = torch.zeros(n, device=d)
    self._dir = torch.zeros(n, 2, device=d)
    self._foot_idx = torch.zeros(n, dtype=torch.long, device=d)
    self._warmup = torch.zeros(n, dtype=torch.long, device=d)

    # 输出（奖励与观测都读这些）
    self.u_star = torch.zeros(n, 2, device=d)
    self.window_mask = torch.zeros(n, device=d)
    self.phase_pre = torch.zeros(n, device=d)
    self.phase_post = torch.zeros(n, device=d)
    self.T_left_ratio = torch.zeros(n, device=d)

    # 球状态与接触
    self.ball_speed = torch.zeros(n, device=d)
    self.prev_ball_speed = torch.zeros(n, device=d)
    self.ball_foot_dist = torch.full((n,), 1.0, device=d)
    self.contact_mask = torch.zeros(n, device=d)
    self.contacted = torch.zeros(n, device=d)
    self.first_contact = torch.zeros(n, device=d)  # 本步是不是首次触球
    self.side_ok = torch.zeros(n, device=d)  # 首次触球时 |u_y| 是否够小
    self.reverse = torch.zeros(n, device=d)
    self.success = torch.zeros(n, device=d)
    # 转换沿（只在这一步为 1）：一次性奖励用它，避免"锁存后每步都付"
    self.reverse_new = torch.zeros(n, device=d)
    self.success_new = torch.zeros(n, device=d)
    self._reverse_prev = torch.zeros(n, device=d)
    self._success_prev = torch.zeros(n, device=d)
    self.t_settle = torch.zeros(n, device=d)
    self.v_in_unit = torch.zeros(n, 2, device=d)

    # 延迟缓冲（k+1 个快照，每个 [N,6]：pos3 + vel3）
    self._hist = [
      torch.zeros(n, 6, device=d) for _ in range(cfg.perception_delay_steps + 1)
    ]

    self.metrics = {
      "ball_speed": torch.zeros(n, device=d),
      "track_error": torch.zeros(n, device=d),
      "window_hit": torch.zeros(n, device=d),
    }

  # ------------------------------------------------------------------ 基础
  @property
  def command(self) -> torch.Tensor:
    return torch.stack(
      [
        self.u_star[:, 0] / self.cfg.v_obs_max,
        self.u_star[:, 1] / self.cfg.v_obs_max,
        self.T_left_ratio,
        self.phase_pre,
        self.phase_post,
      ],
      dim=-1,
    )

  @property
  def num_commands(self) -> int:
    return 5

  # ------------------------------------------------------------ 状态访问
  def _ball(self) -> Entity:
    return self._env.scene[self.cfg.ball_cfg.name]

  def _robot(self) -> Entity:
    return self._env.scene[self.cfg.robot_cfg.name]

  def _foot_pos_xy(self) -> torch.Tensor:
    """两只脚 site 的世界坐标（只取 xy）：[N, 2, 2]。"""
    robot = self._robot()
    pos = robot.data.site_pos_w[:, self.cfg.robot_cfg.site_ids, :]  # [N,2,3]
    return pos[..., :2]

  def _foot_vel_xy(self) -> torch.Tensor:
    robot = self._robot()
    vel = robot.data.site_lin_vel_w[:, self.cfg.robot_cfg.site_ids, :]
    return vel[..., :2]

  def _ball_state(self) -> torch.Tensor:
    ball = self._ball()
    pos = ball.data.root_link_pos_w
    vel = ball.data.root_link_lin_vel_w
    return torch.cat([pos, vel], dim=-1)  # [N,6]

  # -------------------------------------------------------------- 计划
  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    self._t[env_ids] = 0.0
    self._t_c[env_ids] = 0.0
    self._T[env_ids] = self.cfg.T_max
    self._v[env_ids] = 0.0
    self._dir[env_ids] = 0.0
    self._warmup[env_ids] = 2  # 等两拍再规划：reset 后派生量滞后一个子步
    self.u_star[env_ids] = 0.0
    self.window_mask[env_ids] = 0.0
    self.phase_pre[env_ids] = 0.0
    self.phase_post[env_ids] = 0.0
    self.T_left_ratio[env_ids] = 0.0
    self.contacted[env_ids] = 0.0
    self.first_contact[env_ids] = 0.0
    self.side_ok[env_ids] = 0.0
    self.reverse[env_ids] = 0.0
    self.success[env_ids] = 0.0
    self.reverse_new[env_ids] = 0.0
    self.success_new[env_ids] = 0.0
    self._reverse_prev[env_ids] = 0.0
    self._success_prev[env_ids] = 0.0
    self.t_settle[env_ids] = 0.0
    self.contact_mask[env_ids] = 0.0
    self.prev_ball_speed[env_ids] = 0.0
    cur = self._ball_state()
    for h in self._hist:
      h[env_ids] = cur[env_ids]

  def _plan(self, idx: torch.Tensor) -> None:
    """用**延迟后**的球状态规划：t_c、T、方向、用哪只脚。"""
    if len(idx) == 0:
      return
    seen = self._hist[0][idx]  # 最老的一帧 = 延迟 k 步
    pos, vel = seen[:, :3], seen[:, 3:]

    speed = torch.norm(vel[:, :2], dim=1)
    alive = speed > 0.05
    safe_speed = torch.clamp(speed, min=1e-3)
    n_hat = vel[:, :2] / safe_speed[:, None]

    feet = self._foot_pos_xy()[idx]  # [M,2,2]
    rel = feet - pos[:, None, :2]
    proj = (rel * n_hat[:, None, :]).sum(-1)  # 沿来球方向的投影
    k = torch.argmax(proj, dim=1)
    s_c = proj.gather(1, k[:, None])[:, 0] - (self.cfg.ball_radius + self.cfg.contact_gap)
    t_c_rel = torch.clamp(s_c / safe_speed, min=0.0)

    T = torch.clamp(2.0 * self.cfg.stroke_max / safe_speed, self.cfg.T_min, self.cfg.T_max)

    self._t_c[idx] = self._t[idx] + t_c_rel
    self._T[idx] = T
    self._v[idx] = torch.where(alive, torch.clamp(speed, max=self.cfg.u_max), 0.0)
    self._dir[idx] = torch.where(alive[:, None], n_hat, torch.zeros_like(n_hat))
    self._foot_idx[idx] = k
    self.v_in_unit[idx] = torch.where(alive[:, None], n_hat, torch.zeros_like(n_hat))

  def _refresh_amplitude(self, mask: torch.Tensor) -> None:
    """按最新（延迟）球状态更新 $v$ 与方向，$t_c$ 与 $T$ 保持不动。"""
    if not bool(mask.any()):
      return
    seen = self._hist[0]
    speed = torch.norm(seen[:, 3:5], dim=1)
    alive = mask & (speed > 0.05)
    idx = alive.nonzero().flatten()
    if len(idx) == 0:
      return
    self._v[idx] = torch.clamp(speed[idx], max=self.cfg.u_max)
    self._dir[idx] = seen[idx, 3:5] / torch.clamp(speed[idx], min=1e-3)[:, None]

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    # 1) 时钟与观测缓冲
    if env_ids is None:
      self._t += self._step_dt
      cur = self._ball_state()
      self._hist = self._hist[1:] + [cur]
    else:
      cur = self._ball_state()
      for h in self._hist:
        h[env_ids] = cur[env_ids]
      self._warmup[env_ids] = torch.clamp(self._warmup[env_ids] - 1, min=0)

    # 2) warmup 递减（**两条路径都要减**：只在 reset 路径减的话，单步路径永远等不到 0，
    #    u* 会全程为 0 —— 这正是第一版冒烟时踩的坑，训练照样不报错）
    self._warmup = torch.clamp(self._warmup - 1, min=0)

    # 该规划的规划（还没规划过 = _v 仍为 0）
    need = (self._warmup == 0) & (self._v <= 0.0)
    if need.any():
      self._plan(need.nonzero().flatten())

    # 计划已定（t_c 不动），但"幅度与方向"按最新测量更新：球在滚阻下会一路减速，
    # u* 的幅值必须跟着它走，否则接触瞬间就是速度失配 Δ（= 我们最想消灭的那个量）。
    self._refresh_amplitude((self._v > 0.0) & (self.contacted < 0.5))

    # 3) 沿剖面推进
    tau = self._t - self._t_c
    T, v = self._T, self._v
    lead = self.cfg.T_lead
    ramp = torch.clamp((tau + lead) / lead, 0.0, 1.0)
    decay = torch.clamp(1.0 - tau / T, 0.0, 1.0)
    s = torch.where(tau < -lead, torch.zeros_like(tau), torch.where(tau < 0.0, ramp, decay))
    self.u_star = v[:, None] * s[:, None] * self._dir
    self.window_mask = ((tau >= -lead) & (tau <= T)).float()
    self.phase_pre = torch.clamp((tau + lead) / lead, 0.0, 1.0) * (
      tau < 0.0
    ).float()
    self.phase_post = torch.clamp(tau / T, 0.0, 1.0)
    self.T_left_ratio = torch.clamp((self._t_c + T - self._t) / T, 0.0, 1.0)

    # 4) 球状态、接触、判定
    ball = self._ball()
    self.prev_ball_speed = self.ball_speed
    self.ball_speed = torch.norm(ball.data.root_link_lin_vel_w[:, :2], dim=1)

    feet = self._foot_pos_xy()
    ball_xy = ball.data.root_link_pos_w[:, :2]
    d = torch.norm(feet - ball_xy[:, None, :], dim=-1)  # [N,2]
    self.ball_foot_dist = d.min(dim=1).values

    sensor = self._env.scene.sensors.get(self.cfg.contact_sensor_name)
    if sensor is not None and sensor.data.found is not None:
      found = (sensor.data.found > 0).any(dim=-1).float()
    else:
      found = torch.zeros(self.num_envs, device=self.device)
    self.contact_mask = found

    first = (found > 0) & (self.contacted < 0.5)
    self.first_contact = first.float()
    if first.any():
      self.side_ok = torch.where(
        first, (self.u_star[:, 1].abs() <= self.cfg.side_threshold).float(), self.side_ok
      )
      self.v_in_unit = torch.where(
        first[:, None], self._dir, self.v_in_unit
      )
    self.contacted = torch.clamp(self.contacted + self.first_contact, max=1.0)

    # settle 计时：接触后、球速低于阈值时累加
    settling = (self.contacted > 0.5) & (self.ball_speed < self.cfg.v_threshold)
    self.t_settle = torch.where(
      settling, torch.clamp(self.t_settle + self._step_dt, max=self.cfg.T_settle), self.t_settle
    )

    # 反向出球判定：接触后过一小段再看球速方向
    after = (self.contacted > 0.5) & (tau > T + self.cfg.reverse_check_delay)
    dot = (ball.data.root_link_lin_vel_w[:, :2] * self.v_in_unit).sum(-1)
    self.reverse = torch.where(after & (dot < 0.0), torch.ones_like(dot), self.reverse)

    # 成功：停住 + 球还在脚边 + 没被弹回去（只记一次）
    ok = (
      (self.contacted > 0.5)
      & (self.ball_speed < self.cfg.v_threshold)
      & (self.ball_foot_dist < self.cfg.success_foot_dist)
      & (self.reverse < 0.5)
    )
    self.success = torch.where(ok, torch.ones_like(dot), self.success)

    self.reverse_new = ((self.reverse > 0.5) & (self._reverse_prev < 0.5)).float()
    self._reverse_prev = self.reverse.clone()
    self.success_new = ((self.success > 0.5) & (self._success_prev < 0.5)).float()
    self._success_prev = self.success.clone()

    # 5) 指标
    track_err = torch.norm(self._foot_vel_xy() - self.u_star[:, None, :], dim=-1).min(dim=1).values
    self.metrics["ball_speed"] += self.ball_speed * self._step_dt
    self.metrics["track_error"] += track_err * self.window_mask * self._step_dt
    self.metrics["window_hit"] += self.window_mask * self._step_dt

  def _update_metrics(self) -> None:
    pass  # 在 _update_command 里累加，reset() 时由基类取均值并清零
