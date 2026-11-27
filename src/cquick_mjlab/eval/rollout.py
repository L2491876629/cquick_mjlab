"""在仿真里跑一批 episode 并算指标 —— 训练产物唯一的"行为验收"手段。

用法（库级，与任务无关；任务只需要有 ``u_star`` 这类命令项就能被识别出停球指标）::

    python -m cquick_mjlab.eval rollout --task Mjlab-Trapping-Flat-Booster-K1 \\
        --onnx logs/rsl_rl/k1_trapping/<run>/<run>.onnx --episodes 40 --num-envs 4

设计要点（都是踩过的坑）：

1. **不开 auto-reset**：``cfg.auto_reset = False``，episode 边界由这里显式控制，
   否则终止瞬间环境已经被重置，读到的是下一局的球状态（"最终残余球速"会变成新球速）。
2. **用 ONNX 推理**：跑的是要上真机的那一份产物，顺便验证"部署口径能不能动"。
3. **种子固定**：同一 seed 下球速/方位分布可复现，两组策略才可比。
4. **判据来自任务本身**：``success`` / ``rebound`` 直接读命令项里已经存在的量，
   评测不再自己造一套判据（否则训练说成功、评测说失败）。
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Protocol

import torch

from .metrics import EpisodeResult, summarize


class Policy(Protocol):
  def act(self, obs) -> Any: ...


def _cmd_term(env, name: str = "u_star"):
  try:
    if name in (env.command_manager.active_terms or []):
      return env.command_manager.get_term(name)
  except Exception:
    pass
  return None


def _float(tensor, i: int, default: float = math.nan) -> float:
  try:
    return float(tensor[i])
  except Exception:
    return default


def _termination_cause(env, term, trunc, i: int) -> str:
  if bool(trunc[i]):
    return "time_out"
  try:
    for name in env.termination_manager.active_terms:
      if bool(env.termination_manager.get_term(name)[i]):
        return name
  except Exception:
    pass
  return "unknown"


def _foot_track_error(env, cmd) -> torch.Tensor | None:
  """窗口内两只脚的 |v_foot - u*| 取较小者（与奖励里同一套定义）。"""
  if cmd is None:
    return None
  try:
    robot = env.scene["robot"]
    ids, _ = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)
    v = robot.data.site_lin_vel_w[:, ids, :2]
    err = torch.linalg.vector_norm(v - cmd.u_star[:, None, :], dim=-1).min(dim=1).values
    return err
  except Exception:
    return None


def rollout(
  policy: Policy,
  task_id: str,
  *,
  episodes: int = 20,
  num_envs: int = 1,
  seed: int = 0,
  device: str = "cuda:0",
  max_steps: int | None = None,
  verbose: bool = True,
) -> dict:
  """跑 ``episodes`` 个 episode，返回 ``{"summary":..., "per_episode":[...]}``。"""
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.tasks.registry import load_env_cfg

  import mjlab.tasks  # noqa: F401  触发 entry point 注册

  cfg = load_env_cfg(task_id)
  cfg.scene.num_envs = num_envs
  cfg.auto_reset = False  # 关键：episode 边界自己管
  env = ManagerBasedRlEnv(cfg, device=device)
  step_dt = float(env.step_dt)
  hard_max = max_steps or int(env.max_episode_length) + 10

  cmd = _cmd_term(env)
  results: list[EpisodeResult] = []

  obs, _ = env.reset(seed=seed)
  t_start = time.time()

  acc = [dict(steps=0, reward=0.0, speed_min=math.inf, dist_min=math.inf,
              contact=0, window=0, err_sum=0.0, err_n=0, sat_sum=0.0, sat_n=0) for _ in range(num_envs)]

  while len(results) < episodes:
    obs_np = obs["actor"].cpu().numpy()
    actions = policy.act(obs_np)
    import numpy as np

    act = torch.as_tensor(np.asarray(actions, dtype=np.float32), device=device).reshape(num_envs, -1)
    sat = float((act.abs() > 1.0).float().mean())

    obs, rew, terminated, truncated, _ = env.step(act)

    if cmd is not None:
      speed = getattr(cmd, "ball_speed", None)
      dist = getattr(cmd, "ball_foot_dist", None)
      contact = getattr(cmd, "contact_mask", None)
      window = getattr(cmd, "window_mask", None)
      err = _foot_track_error(env, cmd)
    else:
      speed = dist = contact = window = err = None

    done_ids: list[int] = []
    for i in range(num_envs):
      a = acc[i]
      a["steps"] += 1
      a["reward"] += float(rew[i])
      a["sat_sum"] += sat
      a["sat_n"] += 1
      if speed is not None:
        s = _float(speed, i)
        if not math.isnan(s):
          a["speed_min"] = min(a["speed_min"], s)
      if dist is not None:
        d = _float(dist, i)
        if not math.isnan(d):
          a["dist_min"] = min(a["dist_min"], d)
      if contact is not None and float(contact[i]) > 0.5:
        a["contact"] += 1
      if window is not None and float(window[i]) > 0.5:
        a["window"] += 1
      if err is not None:
        e = _float(err, i)
        if not math.isnan(e):
          a["err_sum"] += e
          a["err_n"] += 1

      if bool(terminated[i]) or bool(truncated[i]):
        cause = _termination_cause(env, terminated, truncated, i)
        success = bool(getattr(cmd, "success", torch.zeros(num_envs))[i]) if cmd is not None else False
        rebound = bool(getattr(cmd, "reverse", torch.zeros(num_envs))[i]) if cmd is not None else False
        side_ok = _float(getattr(cmd, "side_ok", torch.full((num_envs,), math.nan)), i) if cmd is not None else math.nan
        results.append(EpisodeResult(
          index=len(results),
          steps=a["steps"],
          duration_s=round(a["steps"] * step_dt, 4),
          total_reward=round(a["reward"], 4),
          termination=cause,
          success=success,
          rebound=rebound,
          side_ok=side_ok,
          ball_speed_final=_float(speed, i) if speed is not None else math.nan,
          ball_speed_min=a["speed_min"] if math.isfinite(a["speed_min"]) else math.nan,
          ball_foot_dist_min=a["dist_min"] if math.isfinite(a["dist_min"]) else math.nan,
          contact_steps=a["contact"],
          window_steps=a["window"],
          track_error_mean=(a["err_sum"] / a["err_n"]) if a["err_n"] else math.nan,
          action_saturation=(a["sat_sum"] / a["sat_n"]) if a["sat_n"] else math.nan,
        ))
        done_ids.append(i)
        if verbose and len(results) % 10 == 0:
          print(f"  episode {len(results)}: {cause}, {a['steps']} 步, "
                f"残余球速 {results[-1].ball_speed_final if hasattr(results[-1], 'ball_speed_final') else math.nan}")
        acc[i] = dict(steps=0, reward=0.0, speed_min=math.inf, dist_min=math.inf,
                      contact=0, window=0, err_sum=0.0, err_n=0, sat_sum=0.0, sat_n=0)
      if a["steps"] >= hard_max and i not in done_ids:
        done_ids.append(i)
        results.append(EpisodeResult(
          index=len(results), steps=a["steps"], duration_s=round(a["steps"] * step_dt, 4),
          total_reward=round(a["reward"], 4), termination="max_steps",
          ball_speed_final=_float(speed, i) if speed is not None else math.nan,
          ball_speed_min=a["speed_min"] if math.isfinite(a["speed_min"]) else math.nan,
          ball_foot_dist_min=a["dist_min"] if math.isfinite(a["dist_min"]) else math.nan,
          contact_steps=a["contact"], window_steps=a["window"],
        ))
        acc[i] = dict(steps=0, reward=0.0, speed_min=math.inf, dist_min=math.inf,
                      contact=0, window=0, err_sum=0.0, err_n=0, sat_sum=0.0, sat_n=0)

    if done_ids:
      ids = torch.tensor(done_ids, dtype=torch.int64, device=device)
      obs, _ = env.reset(env_ids=ids)  # auto_reset=False ⇒ 必须显式重置
      if len(results) >= episodes:
        break

  results = results[:episodes]  # 多环境同一步可能一起结束，超出的部分丢掉

  env.close()
  return {
    "task_id": task_id,
    "policy": getattr(policy, "path", repr(policy)),
    "episodes_requested": episodes,
    "num_envs": num_envs,
    "seed": seed,
    "wall_time_s": round(time.time() - t_start, 2),
    "summary": summarize(results),
    "per_episode": [ep.to_row() for ep in results],
    "_results": results,
  }


def save_outputs(payload: dict, out_json: str | Path, out_csv: str | Path | None = None) -> dict:
  """落盘（json 给人看，csv 给 pandas/Excel）。返回写出的路径。"""
  from .metrics import write_csv, write_json

  data = {k: v for k, v in payload.items() if k != "_results"}
  paths = {"json": str(write_json(out_json, data))}
  if out_csv:
    results = payload.get("_results")
    if results is not None:
      paths["csv"] = str(write_csv(out_csv, results))
  return paths