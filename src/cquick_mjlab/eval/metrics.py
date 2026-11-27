"""评测指标：一个 episode 记什么、一批 episode 怎么汇总。

指标挑的原则：**能判死因、能对照立项判据**，不是越多越好。

| 指标 | 回答什么问题 |
|---|---|
| ``success`` | 停住了没有（走任务自己的判据，见 ``u_star`` 命令项） |
| ``ball_speed_final`` | 停完球还在以多快速度滚（残余球速，越小越好） |
| ``ball_foot_dist_min`` | 球最近时离脚多远（判"有没有真的接触"） |
| ``contact_steps`` / ``window_steps`` | 接触了多久 / 落在 u\\* 窗口里多久 |
| ``track_error_mean`` | 窗口内脚速与 $u^*$ 的平均偏差（机制有没有被执行） |
| ``rebound`` | 被弹回去（越位进球） |
| ``termination`` | 怎么结束的（非法接触=摔倒 / 超时 / 其他） |
| ``action_saturation`` | 网络输出顶到 ±1 的比例（再大就没控制力了） |

NaN 表示"这一项拿不到"（任务没有对应观测量），汇总时跳过，不当作 0。
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class EpisodeResult:
  index: int
  steps: int
  duration_s: float
  total_reward: float
  termination: str
  success: bool = False
  rebound: bool = False
  side_ok: float = math.nan
  ball_speed_final: float = math.nan
  ball_speed_min: float = math.nan
  ball_foot_dist_min: float = math.nan
  contact_steps: int = 0
  window_steps: int = 0
  track_error_mean: float = math.nan
  action_saturation: float = math.nan

  def to_row(self) -> dict:
    row = asdict(self)
    for key, value in list(row.items()):
      if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        row[key] = None
    return row


def _clean(values) -> list[float]:
  return [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]


def _stats(values) -> dict:
  vals = _clean(values)
  if not vals:
    return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
  return {
    "n": len(vals),
    "mean": round(statistics.fmean(vals), 4),
    "median": round(statistics.median(vals), 4),
    "min": round(min(vals), 4),
    "max": round(max(vals), 4),
  }


def summarize(episodes: list[EpisodeResult]) -> dict:
  """汇总一批 episode。"""
  n = len(episodes)
  if n == 0:
    return {"n_episodes": 0}
  causes: dict[str, int] = {}
  for ep in episodes:
    causes[ep.termination] = causes.get(ep.termination, 0) + 1

  def rate(pred) -> float:
    return round(sum(1 for ep in episodes if pred(ep)) / n, 4)

  return {
    "n_episodes": n,
    "success_rate": rate(lambda e: e.success),
    "rebound_rate": rate(lambda e: e.rebound),
    "termination_rate": {k: round(v / n, 4) for k, v in sorted(causes.items())},
    "steps": _stats(e.steps for e in episodes),
    "duration_s": _stats(e.duration_s for e in episodes),
    "total_reward": _stats(e.total_reward for e in episodes),
    "ball_speed_final": _stats(e.ball_speed_final for e in episodes),
    "ball_speed_min": _stats(e.ball_speed_min for e in episodes),
    "ball_foot_dist_min": _stats(e.ball_foot_dist_min for e in episodes),
    "contact_frac": _stats(e.contact_steps / e.steps if e.steps else 0.0 for e in episodes),
    "window_frac": _stats(e.window_steps / e.steps if e.steps else 0.0 for e in episodes),
    "track_error_mean": _stats(e.track_error_mean for e in episodes),
    "action_saturation": _stats(e.action_saturation for e in episodes),
  }


def write_csv(path: str | Path, episodes: list[EpisodeResult]) -> Path:
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  rows = [ep.to_row() for ep in episodes]
  names = [f.name for f in fields(EpisodeResult)]
  with path.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=names)
    writer.writeheader()
    writer.writerows(rows)
  return path


def write_json(path: str | Path, payload: dict) -> Path:
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
  return path


def format_report(payload: dict) -> str:
  """把 rollout 结果排成人读的一段话（CLI 和实验记录都直接用）。"""
  s = payload.get("summary", {})
  lines = [
    f"任务: {payload.get('task_id')}   策略: {payload.get('policy')}   "
    f"episodes: {s.get('n_episodes')}   seed: {payload.get('seed')}",
    "",
    f"成功率        {s.get('success_rate')}",
    f"被弹回率      {s.get('rebound_rate')}",
    f"终止原因      {s.get('termination_rate')}",
    f"回合步数      {s.get('steps')}",
  ]
  for key, label in (
    ("ball_speed_final", "终止时球速 (m/s)"),
    ("ball_speed_min", "回合内最低球速 (m/s)"),
    ("ball_foot_dist_min", "球脚最近距离 (m)"),
    ("contact_frac", "接触时间占比"),
    ("window_frac", "落在 u* 窗口占比"),
    ("track_error_mean", "窗口内脚速误差 (m/s)"),
    ("action_saturation", "动作饱和比例"),
  ):
    value = s.get(key)
    if isinstance(value, dict) and value.get("n"):
      lines.append(
        f"{label:<18} mean {value['mean']}  median {value['median']}  "
        f"[{value['min']}, {value['max']}]"
      )
  return "\n".join(lines)