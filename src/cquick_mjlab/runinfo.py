"""一次训练的全部参数快照 —— 写进 run 目录的 ``params/summary.json``。

## 为什么要有它

mjlab 自己会 dump ``params/env.yaml`` 与 ``params/agent.yaml``，但那两份是**全量反射**：
几千行，翻一个"球摩擦是多少"要滚很久，而且看不出哪些数是这次真正生效的。
复盘真正要问的只有那几十个数 —— 机器人 PD、球半径/滚阻、奖励权重、PPO、seed、代码版本。
所以这里把**决定这次结果的那一层**单独抽出来，人读、可 diff、可贴进实验记录。

## 参数分别住在哪一层（对着这份 json 找）

| 层 | 住在哪 | 例子 |
|---|---|---|
| ``env.sim`` | ``cfg.sim``（上游 K1 平地任务继承来的） | ``timestep=0.005``、``decimation=4``、``nconmax``、solver |
| ``robot`` | ``booster_mjlab/robots/booster_k1/k1_constants.py`` → ``env.scene["robot"]`` | 关节名/顺序、默认站姿、限位、执行器 kp/kd/力矩/速度、执行器延迟 |
| ``ball`` | ``booster_mjlab/environment/ball/ball_constants.py`` + ``config/ball_calib.py`` | 半径、质量、三轴摩擦、滚阻 C_r、DR 区间 |
| ``task`` | ``tasks/<task>/config/<robot>/env_cfgs.py`` | 动作维数与 scale、观测布局、命令项、终止条件、episode 长度 |
| ``rewards`` | 同上 ``cfg.rewards`` | 19 项逐项权重（每秒口径，×dt 才是每步） |
| ``train`` | ``tasks/<task>/config/<robot>/rl_cfg.py`` | PPO 网络、学习率、KL、gamma、步数、迭代上限、seed |
| ``code`` | git | commit、是否有未提交改动、包版本、任务 ID |
| ``host`` | 运行时 | GPU、torch/CUDA 版本 |

## 纪律

- 快照写失败**不许**影响训练：调用方（runner）用 try/except 包住，只打印警告。
- 只记录"能影响结果"的数，不记录用于显示的数（比如可视化开关）。
"""

from __future__ import annotations

import json
import math
import os
import platform
import socket
import subprocess
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_MAX_DEPTH = 7


# ------------------------------------------------------------------ 序列化
def _jsonable(obj: Any, depth: int = 0) -> Any:
  """把配置对象转成能进 json 的东西；认不出的降级成字符串，绝不抛异常。"""
  # 标量永远不截断（否则最里层的数值会变成 "..."）
  if obj is None or isinstance(obj, (bool, int, str)):
    return obj
  if isinstance(obj, float):
    return None if (math.isnan(obj) or math.isinf(obj)) else obj
  if depth > _MAX_DEPTH:
    return "..."
  if isinstance(obj, (list, tuple, set)):
    return [_jsonable(x, depth + 1) for x in obj]
  if isinstance(obj, dict):
    return {str(k): _jsonable(v, depth + 1) for k, v in obj.items()}
  if is_dataclass(obj) and not isinstance(obj, type):
    try:
      return {str(k): _jsonable(v, depth + 1) for k, v in asdict(obj).items()}
    except Exception:
      return repr(obj)
  if hasattr(obj, "tolist"):  # torch / numpy
    try:
      return obj.tolist()
    except Exception:
      return str(obj)
  return str(obj)


def _func_name(fn: Any) -> str:
  name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None)
  if name is None:
    name = type(fn).__qualname__  # 类形式的奖励项
  module = getattr(fn, "__module__", None) or type(fn).__module__
  return f"{module}.{name}" if module else str(name)


def _git(root: Path | None = None) -> dict:
  def run(*args: str) -> str | None:
    try:
      out = subprocess.run(
        ["git", *args], cwd=str(root) if root else None,
        capture_output=True, text=True, timeout=5,
      )
      return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
      return None

  commit = run("rev-parse", "HEAD")
  dirty = run("status", "--porcelain")
  return {
    "commit": commit,
    "dirty": bool(dirty),
    "dirty_files": len(dirty.splitlines()) if dirty else 0,
    "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
  }


def _host() -> dict:
  info = {
    "hostname": socket.gethostname(),
    "platform": platform.platform(),
    "python": platform.python_version(),
  }
  try:
    import torch

    info["torch"] = torch.__version__
    info["cuda"] = getattr(torch.version, "cuda", None)
    if torch.cuda.is_available():
      info["gpu"] = torch.cuda.get_device_name(0)
      info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
  except Exception:
    pass
  return info


# ------------------------------------------------------------------ 各层
def _sim_layer(cfg) -> dict:
  sim = cfg.sim
  out = {
    "nconmax": getattr(sim, "nconmax", None),
    "njmax": getattr(sim, "njmax", None),
    "contact_sensor_maxmatch": getattr(sim, "contact_sensor_maxmatch", None),
    "broadphase": getattr(sim, "broadphase", None),
    "nan_guard": getattr(sim, "nan_guard", None),
  }
  mujoco = getattr(sim, "mujoco", None)
  if mujoco is not None:
    out["mujoco"] = _jsonable(mujoco)
  out["decimation"] = getattr(cfg, "decimation", None)
  out["step_dt"] = (
    getattr(mujoco, "timestep", None) * getattr(cfg, "decimation", 1)
    if mujoco is not None else None
  )
  out["episode_length_s"] = getattr(cfg, "episode_length_s", None)
  terrain = getattr(getattr(cfg, "scene", None), "terrain", None)
  if terrain is not None:
    out["terrain_type"] = getattr(terrain, "terrain_type", None)
  return _jsonable(out)


def _robot_layer(env) -> dict:
  try:
    robot = env.scene["robot"]
  except Exception:
    return {}
  out: dict = {}
  try:
    _, names = robot.find_joints(".*", preserve_order=True)
    out["joint_names"] = list(names)
  except Exception:
    pass
  for key in ("default_joint_pos", "joint_pos_limits", "default_joint_vel"):
    try:
      out[key] = getattr(robot.data, key)[0].tolist()
    except Exception:
      pass
  art = getattr(getattr(robot, "cfg", None), "articulation", None)
  if art is not None:
    actuators = []
    for act in getattr(art, "actuators", ()) or ():
      item = {
        "target": getattr(act, "target_names_expr", None),
        "stiffness_kp": getattr(act, "stiffness", None),
        "damping_kd": getattr(act, "damping", None),
        "effort_limit_Nm": getattr(act, "effort_limit", None),
        "armature": getattr(act, "armature", None),
        "delay_lag": [
          getattr(act, "delay_min_lag", None), getattr(act, "delay_max_lag", None)
        ],
        "delay_hold_prob": getattr(act, "delay_hold_prob", None),
      }
      motor = getattr(act, "motor", None)
      if motor is not None:
        item["velocity_limit"] = getattr(motor, "velocity_limit", None)
        item["knee_point_velocity"] = getattr(motor, "knee_point_velocity", None)
      actuators.append(item)
    out["actuators"] = actuators
    out["soft_joint_pos_limit_factor"] = getattr(art, "soft_joint_pos_limit_factor", None)
  return _jsonable(out)


def _ball_layer(env, cfg) -> dict:
  out: dict = {}
  try:
    entity = cfg.scene.entities["ball"]
    out["init_state"] = _jsonable(getattr(entity, "init_state", None))
  except Exception:
    pass
  try:
    from booster_mjlab.environment.ball import ball_constants as bc

    size = int(getattr(cfg, "_cq_ball_size", 4))
    out["nominal"] = {
      "size": size,
      "radius_m": bc.get_ball_radius(size),
      "mass_kg": bc.get_ball_mass(size),
      "friction_slide_torsion_roll": list(bc.get_ball_friction(size)),
      "rolling_resistance_Cr": getattr(bc, "BALL_ROLLING_RESISTANCE", None),
    }
  except Exception:
    pass
  events = getattr(cfg, "events", {}) or {}
  for name, params in (
    ("ball_friction", "geom_friction DR"),
    ("ball_inertia", "pseudo-inertia DR"),
  ):
    term = events.get(name)
    if term is not None:
      out.setdefault("randomization", {})[name] = {
        "func": _func_name(getattr(term, "func", None)),
        "mode": getattr(term, "mode", None),
        "params": _jsonable(getattr(term, "params", {})),
      }
  return _jsonable(out)


def _task_layer(env, cfg) -> dict:
  out: dict = {}
  actions = getattr(cfg, "actions", {}) or {}
  out["actions"] = {
    name: {
      "type": type(term).__name__,
      "params": _jsonable(getattr(term, "params", {})),
      "config": _jsonable(
        {k: v for k, v in vars(term).items() if not k.startswith("_")}
        if hasattr(term, "__dict__") else {}
      ),
    }
    for name, term in actions.items()
  }
  try:
    om = env.observation_manager
    out["observations"] = {
      group: {
        "terms": list(om.active_terms[group]),
        "dims": [list(d) for d in om.group_obs_term_dim[group]],
        "total_dim": int(sum(int(max(d)) if d else 0 for d in om.group_obs_term_dim[group])),
      }
      for group in om.active_terms
    }
  except Exception:
    out["observations"] = {}
  commands = getattr(cfg, "commands", {}) or {}
  out["commands"] = {
    name: {"type": type(term).__name__, "config": _jsonable(term)} for name, term in commands.items()
  }
  terminations = getattr(cfg, "terminations", {}) or {}
  out["terminations"] = {
    name: {
      "func": _func_name(getattr(term, "func", None)),
      "time_out": bool(getattr(term, "time_out", False)),
      "params": _jsonable(getattr(term, "params", {})),
    }
    for name, term in terminations.items()
  }
  events = getattr(cfg, "events", {}) or {}
  out["events"] = {
    name: {
      "mode": getattr(term, "mode", None),
      "func": _func_name(getattr(term, "func", None)),
      "params": _jsonable(getattr(term, "params", {})),
    }
    for name, term in events.items()
  }
  curriculum = getattr(cfg, "curriculum", {}) or {}
  out["curriculum"] = {
    name: {"func": _func_name(getattr(term, "func", None)), "params": _jsonable(getattr(term, "params", {}))}
    for name, term in curriculum.items()
  }
  return _jsonable(out)


def _reward_layer(cfg) -> dict:
  rows = {}
  for name, term in (getattr(cfg, "rewards", {}) or {}).items():
    rows[name] = {
      "weight_per_sec": getattr(term, "weight", None),
      "approx_per_step_at_50Hz": round(float(getattr(term, "weight", 0.0)) * 0.02, 6)
      if getattr(term, "weight", None) is not None else None,
      "func": _func_name(getattr(term, "func", None)),
      "params": _jsonable(getattr(term, "params", {})),
    }
  positive = sum(t["weight_per_sec"] for t in rows.values() if (t["weight_per_sec"] or 0) > 0)
  negative = sum(t["weight_per_sec"] for t in rows.values() if (t["weight_per_sec"] or 0) < 0)
  return {
    "terms": rows,
    "weight_sum_positive": round(positive, 3),
    "weight_sum_negative": round(negative, 3),
  }


def _train_layer(train_cfg: Any, cfg, env) -> dict:
  data = _jsonable(train_cfg) if not isinstance(train_cfg, dict) else _jsonable(train_cfg)
  out = {"rl_cfg": data}
  out["num_envs"] = getattr(getattr(cfg, "scene", None), "num_envs", None)
  out["seed"] = getattr(cfg, "seed", None)
  for key in ("num_steps_per_env", "max_iterations", "save_interval", "experiment_name", "run_name"):
    try:
      out[key] = data[key]
    except Exception:
      pass
  try:
    out["device"] = env.device
  except Exception:
    pass
  return out


# ------------------------------------------------------------------ 主入口
def collect_run_params(
  env,
  train_cfg: Any,
  *,
  task_id: str | None = None,
  code_root: str | Path | None = None,
  extra: dict | None = None,
) -> dict:
  """把一次训练生效的参数按层抽出来。"""
  env_u = getattr(env, "unwrapped", env)
  cfg = env_u.cfg
  package_version = None
  try:
    import cquick_mjlab

    package_version = cquick_mjlab.__version__
  except Exception:
    pass

  return {
    "schema": "cquick-mjlab/run-summary-v1",
    "written_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    "task_id": task_id,
    "package_version": package_version,
    "code": _git(Path(code_root) if code_root else Path(__file__).resolve().parents[2]),
    "host": _host(),
    "env": {"sim": _sim_layer(cfg)},
    "robot": _robot_layer(env_u),
    "ball": _ball_layer(env_u, cfg),
    "task": _task_layer(env_u, cfg),
    "rewards": _reward_layer(cfg),
    "train": _train_layer(train_cfg, cfg, env_u),
    "extra": _jsonable(extra or {}),
  }


def _write_effective_table(env, train_cfg: Any, params_dir: Path, extra: dict | None) -> dict:
  """写 ``params/train_config.json``：**字段与参数表一一对应，值是实际生效值**。

  为什么不再拷表原文：表只说明"希望配置成什么"，命令行还能盖掉它；run 目录要留的是
  "这轮到底用了什么"。拷原文会让复盘时看着像命令行没生效（踩过）。

  数据来源：``config_override.LAST_APPLIED``（注册时叠加参数表的记录）+ 活配置
  （``env.cfg`` 与 ``train_cfg``，两者都已是命令行解析后的实例）。
  """
  merged = dict(extra or {})
  try:
    from cquick_mjlab import config_override
  except Exception as exc:  # noqa: BLE001  参数表模块缺了也不该拖垮训练
    merged["override"] = {"file": None, "note": f"参数表模块导入失败: {exc}"}
    return merged

  info = config_override.LAST_APPLIED
  if not info:
    merged["override"] = {"file": None, "note": "没有训练参数表（全部用代码默认值）"}
    return merged

  info = dict(info)
  source = Path(info.get("file") or "")
  data: dict | None = None
  if source.is_file():
    try:
      data = config_override.load_yaml(source)
    except Exception as exc:  # noqa: BLE001
      info["read_error"] = str(exc)
  if data is None:
    merged["override"] = info
    return merged

  env_cfg = getattr(env, "cfg", None)
  effective, cli, missing = config_override.effective_table(env_cfg, train_cfg, data)
  payload = {
    "_meta": {
      "what": "本轮训练实际生效的参数（命令行覆盖之后）；字段与参数表一一对应，值不是表里的值",
      "table": info.get("file"),
      "stage": info.get("stage"),
      "note": info.get("note"),
      "cli_overrides": cli,
      "missing_in_cfg": missing,
      "table_changes": info.get("changes"),
      "same_as_default": info.get("same_as_default"),
    },
    **effective,
  }
  target = params_dir / "train_config.json"
  try:
    target.write_text(
      json.dumps(_jsonable(payload), indent=2, ensure_ascii=False, default=str) + "\n",
      encoding="utf-8",
    )
    info["effective_file"] = str(target)
    info["cli_overrides"] = [c["path"] for c in cli]
    if missing:
      info["missing_in_cfg"] = missing
  except OSError as exc:  # 写不动不算错，只留痕
    info["write_error"] = str(exc)
  merged["override"] = info
  return merged


def write_run_params(
  env,
  train_cfg: Any,
  log_dir: str | Path,
  *,
  task_id: str | None = None,
  code_root: str | Path | None = None,
  extra: dict | None = None,
) -> Path:
  """写 ``<log_dir>/params/summary.json``，返回路径。"""
  log_dir = Path(log_dir)
  log_dir.mkdir(parents=True, exist_ok=True)
  params_dir = log_dir / "params"
  params_dir.mkdir(parents=True, exist_ok=True)
  data = collect_run_params(
    env, train_cfg, task_id=task_id, code_root=code_root, extra=_write_effective_table(env, train_cfg, params_dir, extra)
  )
  path = params_dir / "summary.json"
  path.write_text(
    json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
  )
  return path


def main(argv: list[str] | None = None) -> int:
  """从已有的 ``params/env.yaml`` / ``agent.yaml`` 反推一份 summary（老 run 补档用）。

    python -m cquick_mjlab.runinfo --run-dir logs/rsl_rl/k1_trapping/<run>
  """
  import argparse

  from mjlab.tasks.registry import load_env_cfg, list_tasks  # noqa: F401  触发注册

  ap = argparse.ArgumentParser(description="从 run 目录重建参数快照")
  ap.add_argument("--run-dir", required=True)
  ap.add_argument("--task", default=None, help="任务 ID；不给就用 summary 里的 task_id")
  args = ap.parse_args(argv)

  run_dir = Path(args.run_dir)
  summary = run_dir / "params" / "summary.json"
  if summary.exists() and args.task is None:
    print(f"{summary} 已存在（{summary.stat().st_size} 字节）")
    return 0
  print(
    "历史 run 的全量参数在 params/env.yaml 与 params/agent.yaml；"
    "summary.json 只能在新训练开始时由 runner 生成（那时才拿得到活的环境对象）。"
  )
  return 1


if __name__ == "__main__":
  raise SystemExit(main())