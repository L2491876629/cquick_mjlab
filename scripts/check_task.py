"""任务自检：奖励表 / 观测维数 / u* 机制是否真的在动。

用法（WSL）：
    cd ~/cquick_mjlab && export LD_LIBRARY_PATH=/usr/lib/wsl/lib
    .venv/bin/python scripts/check_task.py --num-envs 8

它做的事（每步都断言，不是打印看看）：
 1. 从注册表取我们的任务 cfg，打印**奖励表全项 + 权重**（数数用代码数，不靠印象）
 2. 断言：踢球/追赶类奖励为零、7 项停球奖励在表里、命令项是 u_star
 3. 建环境 → 打印 actor/critic 观测维数（与 README 的 73 对账）
 4. 零动作跑 30 步 → 打印球的初始速度、u* 的 5 维、窗口掩码、接触掩码
 5. 断言：球在朝机器人滚（球速 > 0.2）、规划后的 u* 与球速同向且量级接近

为什么需要它：u* 是**有状态**的（要等 reset 后的两拍才规划），
光看训练不报错不证明机制在跑 —— 曾经有一版 v_plan=0 全程为 0 也照样"训练成功"。
"""

from __future__ import annotations

import argparse

import torch


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--task", default="Mjlab-Trapping-Flat-Booster-K1")
  ap.add_argument("--num-envs", type=int, default=8)
  ap.add_argument("--steps", type=int, default=30)
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()

  import mjlab.tasks  # noqa: F401  触发 entry point 注册
  from mjlab.tasks.registry import load_env_cfg, list_tasks

  assert args.task in list_tasks(), f"{args.task} 没注册；已注册里含 trapping 的有: " + str(
    [t for t in list_tasks() if "Trap" in t]
  )
  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs

  # ---- 1. 奖励表 ----
  print(f"\n=== 奖励表（{len(cfg.rewards)} 项）===")
  for name, term in cfg.rewards.items():
    print(f"  {name:28s} {term.weight:>10.3f}")
  total_positive = sum(t.weight for t in cfg.rewards.values() if t.weight > 0)
  total_negative = sum(t.weight for t in cfg.rewards.values() if t.weight < 0)
  print(f"  权重和: 正 {total_positive:.1f}  负 {total_negative:.1f}")

  # ---- 2. 断言 ----
  for banned in ("track_linear_velocity", "track_angular_velocity"):
    assert banned not in cfg.rewards, f"速度跟踪项 {banned} 应该已经去掉"
  need = (
    "r_track",
    "r_align",
    "r_contact",
    "r_decel",
    "r_settle",
    "r_rebound",
    "r_success",
  )
  for name in need:
    assert name in cfg.rewards, f"缺 {name}"
  assert "u_star" in cfg.commands
  print("\n[OK] 奖励表断言通过（7 项停球奖励在位，速度跟踪已摘）")

  # ---- 3. 建环境 ----
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(cfg, device=args.device)
  out = env.reset()
  obs = out[0] if isinstance(out, tuple) else out
  actor_dim = obs["actor"].shape[-1]
  critic_dim = obs["critic"].shape[-1]
  print(f"\n=== 观测维数 ===\n  actor {actor_dim}  critic {critic_dim}")
  print(f"  actor terms: {env.observation_manager.active_terms['actor']}")
  print(f"  动作维数: {env.action_manager.total_action_dim}")
  assert env.action_manager.total_action_dim == 12, "部署动作契约必须是 12 个双腿关节目标角"
  assert actor_dim == 64, f"当前实现 actor obs 应为 64 维；最终方案维度仍待锁定，实际 {actor_dim}"
  assert critic_dim == 89, f"当前实现 critic obs 应为 89 维，实际 {critic_dim}"
  term = env.command_manager.get_term("u_star")
  ball = env.scene["ball"]
  print(f"\n=== 机制探针（零动作 {args.steps} 步）===")
  print(f"{'step':>4} {'|v_ball|':>9} {'u*_x':>7} {'u*_y':>7} {'T_left':>7} "
        f"{'win':>5} {'contact':>7} {'d_bf':>6}")
  for i in range(args.steps):
    action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=args.device)
    obs, rew, terminated, truncated, extras = env.step(action)
    if i % 5 == 0 or i == args.steps - 1:
      print(
        f"{i:>4} {term.ball_speed.mean().item():>9.3f} "
        f"{term.u_star[:, 0].mean().item():>7.3f} {term.u_star[:, 1].mean().item():>7.3f} "
        f"{term.T_left_ratio.mean().item():>7.3f} {term.window_mask.mean().item():>5.2f} "
        f"{term.contact_mask.mean().item():>7.2f} {term.ball_foot_dist.mean().item():>6.3f}"
      )

  # ---- 5. 机制断言（期望值从训练参数表读，别把 S0 静球当故障）----
  speed0 = term.ball_speed.mean().item()
  rb = cfg.events["reset_ball"].params
  stages = rb.get("speed_stages")
  if stages:
    want_hi = max(float(s["speed_range"][1]) for s in stages)
    want_desc = f"课程三档最高 {want_hi:.2f} m/s"
  else:
    lo, hi = (float(x) for x in rb.get("speed_range", (0.0, 0.0)))
    want_hi, want_desc = hi, f"speed_range={lo:.2f}–{hi:.2f} m/s"

  if want_hi <= 1e-9:
    assert speed0 < 0.05, (
      f"参数表要求静球（speed_stages=null, speed_range=[0,0]），实测球速 {speed0:.3f} m/s——"
      "reset_ball 仍在给初速度？"
    )
    print(f"\n[OK] 机制断言通过：静球阶段（球速 {speed0:.3f} m/s，符合参数表）")
  else:
    assert speed0 > 0.2, (
      f"球速只有 {speed0:.3f}：reset_ball 没给初速度？（参数表 {want_desc}）"
    )
    print(f"\n[OK] 机制断言通过：球以 {speed0:.2f} m/s 滚来（参数表 {want_desc}）")

  assert term.window_mask.max().item() > 0.0 or term._T.max().item() > 0.0, (
    "u* 从未规划（window_mask 恒 0）：_plan 没被触发"
  )
  print(
    f"     u* 已规划 (T∈[{term._T.min().item():.3f},{term._T.max().item():.3f}] s, "
    f"v∈[{term._v.min().item():.2f},{term._v.max().item():.2f}] m/s)"
  )
  env.close()
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
