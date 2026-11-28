"""20 项奖励的**单一视图**：每项谁负责、干什么、期望贡献多少、怎么判断它还活着。

## 为什么不把上游那 12 项抄进 `mdp/rewards.py`

1. **`third_party/` 只读**是铁律。抄一份进来说明我们维护两份实现，上游修 bug 我们收不到，
   版本一升级就分叉。
2. **抄代码不会生效**。mjlab 的奖励是"按名字注册的 dict"：`cfg.rewards[name] = RewardTermCfg(func=..., weight=...)`。
   真正决定行为的只有两件事——`func` 指向谁、`weight` 多少。把上游函数复制进我们仓库，
   反而要再多维护一份"哪个名字现在指向哪个版本"的映射。
3. 你真正要的是"**一处能看全、且不会漏**"。那是**清单**的活，不是代码副本的活。

所以这里的做法是：
    定性信息（谁的、干什么、判据）→ 本文件的 MANIFEST
    定量信息（权重）            → `config/k1/env_cfgs.py`（唯一来源，不在这里重复）
    `render()` 把两者合起来打印一张表；`tests/test_registry.py::test_reward_manifest_matches_cfg`
    保证"cfg 里的每一项都在清单里、且归属分类与真实来源一致" —— 谁加了/删了奖励没更新清单，测试会红。

## 归属分类（owner）

- ``inherited``       上游定义、权重也照抄，我们一个字没改（12 项中的 9 项）
- ``inherited-gated`` 上游定义、但我们把 `func` 换成了"接触窗口内归零"的包装（3 项）
- ``ours``            我们自己写的（`mdp/rewards.py` 里的 8 项）

跑 `python -m cquick_mjlab.tasks.trapping.reward_manifest` 打印当前生效的完整表。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

Owner = Literal["inherited", "inherited-gated", "ours"]
Role = Literal["任务目标", "塑形/引导", "灾难惩罚", "可行性/安全", "平滑/能效", "接触/步态"]


@dataclass(frozen=True)
class RewardSpec:
  name: str
  owner: Owner
  role: Role
  purpose: str
  """这一项在教什么（一句话，必须能对应到一个可观测的行为）。"""
  budget: str
  """期望的每回合贡献（设计目标，不是实测值；长训前用回放/指标校准）。"""
  live_check: str
  """怎么判断它还活着 / 有没有在帮倒忙。"""
  source: str = ""
  """代码位置（便于点回去看实现）。"""


MANIFEST: tuple[RewardSpec, ...] = (
  # ---------------------------------------------------------------- 上游原样 9 项
  RewardSpec(
    "upright", "inherited", "可行性/安全",
    "躯干保持竖直（上游按速度缩放，站定时等价于 \u201c别倒\u201d）",
    "正贡献很小（本项目停球时几乎站着不动，≈ +0.05/回合）",
    "它与 illegal_contact 同时变差 = 身体姿态在崩，先查奖励冲突再查控制",
    "booster_mjlab.tasks.velocity.mdp.rewards.variable_upright",
  ),
  RewardSpec(
    "body_ang_vel", "inherited", "平滑/能效",
    "躯干角速度平方惩罚（抑制抖动）",
    "每回合 −0.004 量级",
    "长期为 0 ⇒ 机器人静止不动（可能已经躺平）；突然变大 = 动作在抖",
    "mjlab.tasks.velocity.mdp.rewards.body_angular_velocity_penalty",
  ),
  RewardSpec(
    "angular_momentum", "inherited", "平滑/能效",
    "角动量惩罚（抑制大摆腿/甩臂）",
    "每回合 −0.002 量级",
    "它与 action_rate_l2 同时高 ⇒ 动作太猛；但快速后撤需要它让步，是**已知冲突项**",
    "mjlab.tasks.velocity.mdp.rewards.angular_momentum_penalty",
  ),
  RewardSpec(
    "dof_pos_limits", "inherited", "可行性/安全",
    "关节接近限位时的惩罚",
    "应为 0；非 0 说明动作 scale 或姿态不合理",
    "> 0 且持续 ⇒ 先查 action_scale 与默认站姿，不要调权重掩盖",
    "mjlab.envs.mdp.rewards.joint_pos_limits",
  ),
  RewardSpec(
    "action_rate_l2", "inherited", "平滑/能效",
    "相邻两步动作的差值惩罚",
    "每回合 −0.19 量级（**当前最大的常规负项**）",
    "它是\u201c快速摆腿\u201d的头号对手：跟踪误差下不去时先看这一项，再考虑降权",
    "mjlab.envs.mdp.rewards.action_rate_l2",
  ),
  RewardSpec(
    "foot_slip", "inherited", "接触/步态",
    "支撑脚打滑的速度惩罚（站定工况应接近 0）",
    "应为小负值；站定工况应接近 0",
    "站定时仍大 ⇒ 接触求解/摩擦参数有问题（不是策略问题）",
    "mjlab.tasks.velocity.mdp.rewards.feet_slip",
  ),
  RewardSpec(
    "soft_landing", "inherited", "平滑/能效",
    "落地冲击惩罚（有课程，权重随训练放大）",
    "随课程变化，见 Curriculum/soft_landing_weight",
    "课程权重已放大而它仍很小 ⇒ 说明没有踩踏冲击，正常",
    "mjlab.tasks.velocity.mdp.rewards.soft_landing",
  ),
  RewardSpec(
    "self_collisions", "inherited", "可行性/安全",
    "自碰撞惩罚（手臂/腿互相穿）",
    "应为 0",
    "非 0 先查头臂关键帧（protect 关键帧可能与躯干交叉）",
    "mjlab.tasks.velocity.mdp.rewards.self_collision_cost",
  ),
  RewardSpec(
    "upper_body_posture", "inherited", "平滑/能效",
    "上臂/头相对默认姿态的偏离惩罚",
    "每回合 −0.15 量级",
    "它偏大 ⇒ 头臂确定性控制器选的关键帧不自然；注意它不是策略在控制的东西",
    "booster_mjlab.tasks.velocity.mdp.rewards.upper_body_posture_penalty",
  ),
  # ---------------------------------------------------------------- 上游 + 我们的门控 3 项
  RewardSpec(
    "air_time", "inherited-gated", "接触/步态",
    "腾空时间奖励（鼓励迈步）；**接触窗口内被置 0**",
    "窗口外 +0.005/回合；窗口内必须是 0",
    "窗口内若不为 0 ⇒ 门控没接上，停球会被\u201c迈步奖励\u201d盖过去（附件3 §3.2 的坑）",
    "cquick_mjlab.tasks.trapping.mdp.rewards.feet_air_time_gated",
  ),
  RewardSpec(
    "foot_clearance", "inherited-gated", "接触/步态",
    "抬脚高度偏离期望的惩罚；窗口内置 0",
    "窗口外小幅负值",
    "同上：窗口内必须为 0",
    "cquick_mjlab.tasks.trapping.mdp.rewards.feet_clearance_gated",
  ),
  RewardSpec(
    "foot_swing_height", "inherited-gated", "接触/步态",
    "摆动峰值高度（上游是**类**，有状态）；窗口内置 0",
    "窗口外小幅负值",
    "窗口内必须为 0；这一项的实现是类不是函数，改它要动类",
    "cquick_mjlab.tasks.trapping.mdp.rewards.feet_swing_height_gated",
  ),
  # ---------------------------------------------------------------- 我们自己的 7 项
  RewardSpec(
    "r_track", "ours", "任务目标",
    "窗口内两只脚的 |v_f − u*|² 取较小者（$\\\\min_f\\\\lVert v_f-u^*\\\\rVert^2$）",
    "成功回合里应是最大的负项（≈ −1~−3/回合）；失败回合也应有值",
    "≈0 且 window_hit 也 ≈0 ⇒ 窗口从没打开，这项等于没接（11-28 那次就是这样）",
    "cquick_mjlab.tasks.trapping.mdp.rewards.track_foot_velocity",
  ),
  RewardSpec(
    "r_decel", "ours", "任务目标",
    "接触中球速的**逐帧**下降量（吸能）",
    "成功回合应有明显正贡献；未接触时必须为 0",
    "恒 0 ⇒ 从没发生接触；接触了仍为 0 ⇒ 球没被减速（脚在推球而不是挡球）",
    "cquick_mjlab.tasks.trapping.mdp.rewards.ball_speed_reduction",
  ),
  RewardSpec(
    "r_align", "ours", "任务目标",
    "球离脚超过 0.12 m 的超出量（窗口内）",
    "成功回合接近 0；失败回合是主要负项（−0.6~−0.8）",
    "它比 r_track 还大 ⇒ 球根本没到脚边，先解决\u201c能不能接触到\u201d",
    "cquick_mjlab.tasks.trapping.mdp.rewards.stay_with_ball",
  ),
  RewardSpec(
    "r_contact", "ours", "塑形/引导",
    "首次触球且 |u*_y| ≤ 0.7（正面接）",
    "触发一次（成功回合 ≈ +100×0.02×1 = +2）",
    "恒 0 ⇒ **最该先看的一项**：先解决接触，再谈别的",
    "cquick_mjlab.tasks.trapping.mdp.rewards.side_contact",
  ),
  RewardSpec(
    "r_settle", "ours", "任务目标",
    "球速低于阈值后每步给 1（持续到 T_settle）",
    "成功回合的主体正贡献（最多 1.5 s ≈ +4.5）",
    "恒 0 而 r_contact 已触发 ⇒ 球没停住（在滚），查摩擦/减速",
    "cquick_mjlab.tasks.trapping.mdp.rewards.settle_progress",
  ),
  RewardSpec(
    "r_rebound", "ours", "灾难惩罚",
    "被弹回去（反向出球），只在翻转那一步罚一次",
    "应为 0；出现一次 = −10，会把整回合打成负分",
    "频繁出现 ⇒ 接球点太高/太硬，或被弹开后没吸收动能",
    "cquick_mjlab.tasks.trapping.mdp.rewards.reverse_out",
  ),
  RewardSpec(
    "r_success", "ours", "任务目标",
    "R1–R4 同时满足（停住 ∧ 脚边 ∧ 未弹回），只付一次",
    "成功回合 +10（500×0.02），应≈成功判断的主导项",
    "成功率 >0 而它为 0 ⇒ 判据(success_new)没接通；恒 0 ⇒ 从来没有成功回合",
    "cquick_mjlab.tasks.trapping.mdp.rewards.trapping_success",
  ),
  RewardSpec(
    "r_terminal", "ours", "灾难惩罚",
    "非超时终止（摔倒/自碰撞）在终止那一步扣一次，堵住\u201c早点死少扣分\u201d这条路",
    "−10/次（500×0.02），与成功 +10 对称",
    "它 ≈0 而 illegal_contact 占多数 ⇒ 判据没接上；回合长度反而变长 ⇒ 策略在\u201c拖时间\u201d，要查这一项是否被别处压过",
    "cquick_mjlab.tasks.trapping.mdp.rewards.terminal_fall_penalty",
  ),
)

BY_NAME: dict[str, RewardSpec] = {spec.name: spec for spec in MANIFEST}


# ------------------------------------------------------------------ 校验 / 渲染
def check(cfg_rewards: dict) -> list[str]:
  """清单 vs 实际 cfg 的一致性检查。返回问题列表（空 = 一致）。"""
  problems: list[str] = []
  cfg_names = list(cfg_rewards)
  manifest_names = [spec.name for spec in MANIFEST]
  missing = [n for n in cfg_names if n not in BY_NAME]
  extra = [n for n in manifest_names if n not in cfg_names]
  if missing:
    problems.append(f"cfg 里有 {missing} 但清单里没有（新增奖励必须补清单）")
  if extra:
    problems.append(f"清单里有 {extra} 但 cfg 里没有（删了奖励要同步删清单）")
  return problems


def ownership_of(cfg_rewards: dict, base_rewards: dict) -> dict[str, Owner]:
  """按"与上游基线比"事实判定归属，供测试核对清单里的分类。"""
  out: dict[str, Owner] = {}
  for name, term in cfg_rewards.items():
    base = base_rewards.get(name)
    if base is None:
      out[name] = "ours"
    elif getattr(term.func, "__module__", "").startswith("cquick_mjlab"):
      out[name] = "inherited-gated"
    else:
      out[name] = "inherited"
  return out


def render(cfg_rewards: dict | None = None, *, weights: bool = True) -> str:
  """打印合并表：清单（定性） + 当前 weight（定量）。"""
  rows = []
  for spec in MANIFEST:
    weight = ""
    if weights and cfg_rewards is not None and spec.name in cfg_rewards:
      w = cfg_rewards[spec.name].weight
      weight = f"{w:+.4g}"
      if abs(w) > 1e-12:
        weight += f"  (每步 {w * 0.02:+.3g})"
    rows.append((spec.name, spec.owner, spec.role, weight, spec.purpose))

  head = f"{'奖励项':24s} {'归属':16s} {'类别':10s} {'权重(每秒)':22s} 作用"
  lines = [head, "-" * len(head)]
  for name, owner, role, weight, purpose in rows:
    lines.append(f"{name:24s} {owner:16s} {role:10s} {weight:22s} {purpose}")
  if cfg_rewards is not None:
    lines.append("")
    problems = check(cfg_rewards)
    lines.append("清单与 cfg 一致 ✅" if not problems else "\n".join(f"⚠️ {p}" for p in problems))
  return "\n".join(lines)


def by_owner(owner: Owner) -> Sequence[RewardSpec]:
  return tuple(spec for spec in MANIFEST if spec.owner == owner)


def main() -> int:
  """打印当前生效的完整奖励表（含权重与每步折算）。"""
  import mjlab.tasks  # noqa: F401  触发任务注册
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg("Mjlab-Trapping-Flat-Booster-K1")
  print(render(cfg.rewards))
  print()
  print(f"合计 {len(cfg.rewards)} 项："
        f"上游原样 {len(by_owner('inherited'))}、"
        f"上游+门控 {len(by_owner('inherited-gated'))}、"
        f"自有 {len(by_owner('ours'))}")
  weights = {n: t.weight for n, t in cfg.rewards.items()}
  pos = sum(w for w in weights.values() if w > 0)
  neg = sum(w for w in weights.values() if w < 0)
  print(f"权重和（每秒口径）：正 {pos:+.1f}  负 {neg:+.1f}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())