"""停球任务的奖励函数（附件3 的 D 组 7 项 + 1 项摔倒终止惩罚 + 两个「窗口门控」包装）。

## 单位口径（容易搞错，先说清）

mjlab 的奖励权重是**每秒**口径：`cfg.scale_rewards_by_dt=True` 时
`每步奖励 = func() × weight × dt`（dt = 0.02 s）。

附件3 里的权重是 **B-Human 那种「每步」口径**。所以本文件的权重全部写在
`config/k1/env_cfgs.py` 里，并且**乘了 50（= 1/dt）**换算：

    附件3 的 −5（每步）  ≡  本框架的 −250（每秒）  ⇒ 每步仍是 −5·err²

举例：成功项附件3 是 +10（一次），这里写 +500，×0.02 = **+10**，一分不差。

## 8 项（附件3 §4 的 7 项 + 1 项摔倒终止惩罚）

| 函数 | 附件3 编号 | 一句话 |
|---|---|---|
| `track_foot_velocity` | 26 | 脚速贴住 u*(t)，窗口内才算 |
| `ball_speed_reduction` | 27 | 接触中球速的**逐帧**下降量 |
| `stay_with_ball` | 28 | 球离脚太远就罚 |
| `side_contact` | 29 | 首次触球时 u* 的横向分量够小 |
| `settle_progress` | 30 | 球停住后「待住」的持续时间 |
| `reverse_out` | 31 | 被弹回去（反向出球）罚一次 |
| `trapping_success` | 32 | R1–R4 同时满足，只付一次 |
| `terminal_fall_penalty` | — | 非超时终止（摔倒）一次性扣分，防「靠早点死少扣分」 |

## 两个门控包装（附件3 §3.2 那条最容易被漏掉的）

`feet_air_time_gated` / `feet_clearance_gated`：在接触窗口内**置 0**。
理由：这两项逼着机器人迈步（air_time 每步给正分），而停球要接球脚定住；
10 步窗口里 air_time 能刷到 +30，是成功奖励的 3 倍 ⇒ 不禁用它，网络宁可踢球也要迈步。
"""

from __future__ import annotations

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import feet_swing_height as _BaseSwingHeight

_DEFAULT_ROBOT = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))


def _term(env, command_name: str):
  return env.command_manager.get_term(command_name)


# ---------------------------------------------------------------- 26 脚速跟踪
def track_foot_velocity(
  env,
  command_name: str = "u_star",
  robot_cfg: SceneEntityCfg = _DEFAULT_ROBOT,
) -> torch.Tensor:
  """$\\min_f\\lVert v_f - u^*\\rVert^2 \\cdot m_{win}$ —— **返回正代价，权重写负**。

  ⚠️ 符号约定（踩过一次）：mjlab 里 `每步贡献 = func() × weight × dt`。
  所以惩罚项必须"函数返回正数、权重为负"。若函数里也写负号，两个负号相乘就变成
  **奖励误差**（第一版就是这么错的：日志里 `Episode_Reward/track_foot_velocity`
  是 +3.89，等于教机器人"离 u* 越远越好"）。

  为什么对两只脚取 min：策略自己决定用哪只脚接，罚"最近的那只"而不是罚"指定的那只"。
  为什么用平方不用绝对值：要的是"全程贴着走"，不是"偶尔很准"（0.3 m/s 误差罚 0.09，
  0.05 的误差只罚 0.0025，比值 36:1；用绝对值只有 6:1）。
  """
  t = _term(env, command_name)
  robot: Entity = env.scene[robot_cfg.name]
  v = robot.data.site_lin_vel_w[:, robot_cfg.site_ids, :2]  # [N,2,2]
  err_sq = torch.sum(torch.square(v - t.u_star[:, None, :]), dim=-1)  # [N,2]
  return err_sq.min(dim=1).values * t.window_mask


# ------------------------------------------------------------ 27 球速消减
def ball_speed_reduction(env, command_name: str = "u_star") -> torch.Tensor:
  """$+[\\lVert v_b\\rVert_{t-1}-\\lVert v_b\\rVert_t]_+$，仅在接触中计分。

  逐帧差分而不是"末值 − 初值"：用末值差会让网络学会"最后一帧把球按住"。
  """
  t = _term(env, command_name)
  return torch.clamp(t.prev_ball_speed - t.ball_speed, min=0.0) * t.contact_mask


# --------------------------------------------------------- 28 不分离
def stay_with_ball(
  env, command_name: str = "u_star", max_dist: float = 0.12
) -> torch.Tensor:
  """$\\max(0, d_{bf}-d_{max})\\cdot m_{win}$ —— **也是正代价 + 负权重**（同上）。"""
  t = _term(env, command_name)
  return torch.clamp(t.ball_foot_dist - max_dist, min=0.0) * t.window_mask


# --------------------------------------------------------- 29 侧面接触
def side_contact(env, command_name: str = "u_star") -> torch.Tensor:
  """$\\mathbb 1[\\lvert u^*_y\\rvert \\le c]$ 且发生在**首次触球**那一帧。

  为什么用脚侧面：Hertz 接触斑直径只有 ~6 mm，与脚面大小无关（增大面积不成立）；
  真正的理由是法向水平（不挑球）+ 平面接触稳 + 摆位容错。
  """
  t = _term(env, command_name)
  return t.first_contact * t.side_ok


# --------------------------------------------------------- 30 settle
def settle_progress(env, command_name: str = "u_star") -> torch.Tensor:
  """球速低于判据后，每步给 1（"待住"的持续奖励），最多到 T_settle。

  不做成"进度条差值"是因为那会奖励"越来越接近阈值"而不是"真的停住"。
  """
  t = _term(env, command_name)
  settled = (t.contacted > 0.5) & (t.ball_speed < t.cfg.v_threshold)
  return settled.float() * (t.t_settle > 0.0).float()


# --------------------------------------------------------- 31 反向出球
def reverse_out(env, command_name: str = "u_star") -> torch.Tensor:
  """被弹回去时罚 1，**只在翻转那一步**付（否则锁存后每步都罚，直接把策略打崩）。"""
  return _term(env, command_name).reverse_new


# --------------------------------------------------------- 32 成功
def trapping_success(env, command_name: str = "u_star") -> torch.Tensor:
  """R1 停住 ∧ R2 球在脚边 ∧ R3 没被弹回，只付一次。"""
  return _term(env, command_name).success_new


# ------------------------------------------------- 33 摔倒终止惩罚（一次性）
def terminal_fall_penalty(env, exclude: tuple[str, ...] = ()) -> torch.Tensor:
  """非超时终止（摔倒 / 自碰撞 / 出界）记 1，其余记 0 —— **一次性**扣分。

  为什么必须一次性：mjlab 的每步奖励 = `func() × weight × dt`。权重写 −10/dt = −500，
  终止那一步只扣 −10，与"成功一次 +10"对称。若改成"逐步扣小分"，
  策略会发现"早点结束少扣分"——11-28 那 2000 迭代学会摔倒，就是这个机制。

  为什么读 termination_manager 而不是自己判接触：
  1. 判据只有一个来源，改了终止条件不会两边不一致；
  2. mjlab 的 `step()` 是**先算终止、再算奖励**（`manager_based_rl_env.py`），
     所以这里读到的就是"这一步会不会终止"，时序天然正确，不会晚一步也不会重复扣；
  3. `time_out` 项在 termination_manager 里被归到 `_truncated_buf`，天然不计入
     ⇒ 跑满 4 s 不会被罚（跑满不是坏事）。

  ⚠️ 前提：本任务所有非超时终止都是"坏事"。以后若加了"成功即刻终止"，
  必须把它的名字写进 `exclude`。
  """
  term_mgr = env.termination_manager
  fired = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for name in term_mgr.active_terms:
    if name in exclude:
      continue
    if term_mgr.get_term_cfg(name).time_out:
      continue
    fired |= term_mgr.get_term(name).bool()
  return fired.float()


# ------------------------------------------------- 门控包装（附件3 §3.2）
def feet_air_time_gated(env, command_name: str = "u_star", **kwargs) -> torch.Tensor:
  """`feet_air_time` 在接触窗口内归零——不然它每步 +0.1，窗口 10 步就把成功奖励盖过去。"""
  from mjlab.tasks.velocity.mdp import feet_air_time

  t = _term(env, command_name)
  return feet_air_time(env, **kwargs) * (1.0 - t.window_mask)


def feet_clearance_gated(env, command_name: str = "u_star", **kwargs) -> torch.Tensor:
  """`feet_clearance` 在接触窗口内归零——同理，它逼着抬脚迈步。"""
  from mjlab.tasks.velocity.mdp import feet_clearance

  t = _term(env, command_name)
  return feet_clearance(env, **kwargs) * (1.0 - t.window_mask)


class feet_swing_height_gated(_BaseSwingHeight):
  """`feet_swing_height` 的门控版。

  ⚠️ 上游这一项是**类**（有状态：记摆动峰值高度，落地时结算），不是函数
  —— 直接 `func(env, **params)` 会报
  `feet_swing_height.__init__() got an unexpected keyword argument`。
  所以这里必须**继承**：manager 会用 (cfg, env) 实例化它，再每次 step 调用 `__call__`。
  """

  def __call__(self, env, **kwargs) -> torch.Tensor:
    t = _term(env, "u_star")
    return super().__call__(env, **kwargs) * (1.0 - t.window_mask)
