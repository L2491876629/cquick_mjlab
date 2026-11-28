r"""YAML 覆盖层：把任务级训练参数表叠到「任务默认配置」实例上，命令行仍可再覆盖。

## 参数表是**任务级**的：`<repo>/configs/<任务名>/train_config.yaml`（复数 configs，与包内 `config/` 区分）

库里可以有很多任务，每个任务一套训练参数，所以表按任务分目录：

    config/
      k1_trapping/
        train_config.yaml     ← 停球任务的奖励权重 + PPO + 环境规模

停球这张表在**任务注册时**（`tasks/trapping/config/k1/__init__.py`）自动加载，所以原生
`train Mjlab-Trapping-Flat-Booster-K1 …` 直接生效，**不需要额外的训练入口**。

课程分阶段 = 把对应阶段的数值抄进这张表（各阶段取值表存在项目文档
`D:\K1机器人项目\K1停球策略训练\训练侧\07-训练参数表-五阶段.md`），改完直接 `train`。

## 优先级（这是本模块存在的唯一目的）

    命令行  >  yaml  >  代码默认（env_cfgs.py / rl_cfg.py）

## 为什么要这么实现

mjlab 的 `train` 本来就是这么调 tyro 的：

    tyro.cli(TrainConfig, default=TrainConfig.from_task(task_id))

即 **"实例就是命令行默认值"**。所以我们只要把 yaml 打到那个实例上、再交给 tyro，
就天然得到上面那个优先级：命令行给了的参数覆盖 yaml，没给的沿用 yaml。
不需要去猜"哪个参数是显式设置的"（那件事很容易错）。

## yaml 长什么样（键名 = 配置对象的字段名，逐层对应）

只有两个顶层段：`env:` 与 `agent:`（下划线开头的键只作备注）。

```yaml
_stage: S1                 # 只作备注，不参与解析
env:
  episode_length_s: 4.0
  scene:
    num_envs: 256
  rewards:
    r_track: -250.0        # 标量简写 = 设 weight
    r_contact: {weight: 100.0}     # 也可以写全
    r_settle:
      weight: 150.0
      params: {command_name: u_star}   # params 是普通 dict，可合并/新增键
  events:
    reset_ball:
      params:
        speed_stages: null          # 关掉自动课程
        speed_range: [0.0, 0.0]     # list 会自动转回 tuple
agent:
  max_iterations: 400
  seed: 42
  algorithm:
    learning_rate: 1.0e-3
```

规则（全部是**严格**的：写错键名直接报错并列出可选项，不会静默忽略）：

1. 键名先按「当前对象的 dataclass 字段」匹配，再按「当前 dict 的键」匹配；
2. 奖励/事件/命令/终止/观测这些 dict，**只能改已存在的项**（新建项要写 func，yaml 表达不了）；
3. 奖励项给标量 = 设 `weight`；给 `{weight, params}` 走字段递归；
4. `func` 一律不许在 yaml 里设（函数无法用文本表达）；
5. list 会自动转成 tuple（配置里大量区间是 tuple）；
6. 任何一层遇到未知键都直接 `KeyError`，并在报错里列出可用项；报错带表的完整路径。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Change:
  """一处覆盖（old → new），用于打印与写进 summary.json。"""

  path: str
  old: Any
  new: Any

  def __str__(self) -> str:
    return f"{self.path}: {_short(self.old)} → {_short(self.new)}"

  @property
  def is_noop(self) -> bool:
    """yaml 里写了、但和代码默认一样 —— 不算覆盖。"""
    try:
        return bool(self.old == self.new)
    except Exception:  # noqa: BLE001  不可比的类型一律当"真改动"
        return False


def _short(value: Any, limit: int = 56) -> str:
  if dataclasses.is_dataclass(value):
    return f"<{type(value).__name__}>"
  text = repr(value)
  return text if len(text) <= limit else text[: limit - 1] + "…"


def load_yaml(path: str | Path) -> dict:
  """读 yaml（顶层必须是 mapping）。"""
  import yaml  # 延迟导入：纯探索配置时不必装

  p = Path(path).expanduser()
  data = yaml.safe_load(p.read_text(encoding="utf-8"))
  if data is None:
    return {}
  if not isinstance(data, dict):
    raise ValueError(f"{p}: 顶层必须是 mapping（键值对），现在是 {type(data).__name__}")
  return data


def apply_overrides(cfg: Any, data: dict, *, source: str = "<yaml>", prefix: str = "") -> list[Change]:
  """把 ``data`` 叠到 ``cfg``（原地修改），返回逐项改动清单。"""
  changes: list[Change] = []
  _apply(cfg, data, prefix, changes, source)
  return changes


# --------------------------------------------------------------------- 内部
def _field_names(obj: Any) -> set[str]:
  return {f.name for f in dataclasses.fields(obj)} if dataclasses.is_dataclass(obj) else set()


_REGISTRY_ATTRS = ("func", "weight", "terms", "time_out")


def _looks_like_terms(mapping: dict) -> bool:
  """dict 的值是"按名字注册的配置项" ⇒ 键必须已存在，不许凭空新建。

  典型：``rewards`` / ``events`` / ``commands`` / ``curriculum`` / ``observations``
  （值是 RewardTermCfg / EventTermCfg / CurriculumTermCfg / ObservationGroupCfg）。

  反例：``EventTermCfg.params``（普通 dict，值是 SceneEntityCfg、float、tuple 混在一起），
  那些必须允许新增键 —— 否则像 ``reset_ball`` 的 ``speed_range``（函数默认参数，
  没写在 params 里）就改不了了。
  """
  values = [v for v in mapping.values() if v is not None]
  if not values:
    return False
  return all(
    dataclasses.is_dataclass(v) and any(hasattr(v, attr) for attr in _REGISTRY_ATTRS)
    for v in values
  )


def _apply(obj: Any, data: dict, prefix: str, changes: list[Change], source: str) -> None:
  for key, value in data.items():
    if not isinstance(key, str):
      raise ValueError(f"{source}: 键必须是字符串，遇到 {key!r}")
    if key.startswith("_"):
      continue  # _stage / _note 之类的备注
    path = f"{prefix}{key}"

    # 1) dataclass 字段
    fields = _field_names(obj)
    if key in fields:
      _set_field(obj, key, value, path, changes, source)
      continue

    # 2) 字典里的键（rewards / events / commands / terminations / observations / curriculum / params）
    if isinstance(obj, dict):
      if key not in obj:
        if _looks_like_terms(obj) or not obj:
          raise KeyError(
            f"{source}: {path} 不存在。{prefix or '<cfg>'} 下可用的项：{sorted(map(str, obj))}"
          )
        # params 之类的自由 dict：允许新增键（只记一条，标成「新键」）
        before = len(changes)
        new = _merge(None, value, path, changes, source)
        obj[key] = new
        if len(changes) > before:
          last = changes[-1]
          changes[-1] = Change(last.path, "<新键>", last.new)
        else:
          changes.append(Change(path, "<新键>", new))
        continue
      obj[key] = _merge(obj[key], value, path, changes, source)
      continue

    raise KeyError(
      f"{source}: {path} 在 {type(obj).__name__} 上找不到。可用字段：{sorted(fields)}"
    )


def _set_field(obj: Any, key: str, value: Any, path: str, changes: list[Change], source: str) -> None:
  if key == "func":
    raise ValueError(f"{source}: {path} 不能设——函数（func）无法用文本表达，请在代码里换")
  current = getattr(obj, key)
  new = _merge(current, value, path, changes, source)
  if new is current:
    return  # 嵌套 dataclass / dict 是**原地**改的，不需要重新赋值（也避免动 frozen 外层）
  try:
    setattr(obj, key, new)
  except dataclasses.FrozenInstanceError:
    # TrainConfig 是 frozen dataclass（例如 video / gpu_ids 这种顶层开关）。
    # 它在我们手里只作为"tyro 的默认值"用一次，绕过 frozen 是安全的；
    # 注意**不许**用这种方式改别的对象的内部字段——嵌套层本来就可变。
    object.__setattr__(obj, key, new)


def _merge(current: Any, value: Any, path: str, changes: list[Change], source: str) -> Any:
  """把 ``value`` 合进 ``current``，返回新值。"""
  # 目标本身是配置对象（如奖励项），给了标量 ⇒ 简写为 weight
  if dataclasses.is_dataclass(current):
    if not isinstance(value, dict):
      if hasattr(current, "weight") and isinstance(value, (int, float)) and not isinstance(value, bool):
        changes.append(Change(f"{path}.weight", current.weight, float(value)))
        current.weight = float(value)
        return current
      raise ValueError(
        f"{source}: {path} 是配置对象，只能给标量（设 weight）或 {{字段: 值}}，收到 {value!r}"
      )
    _apply(current, value, path + ".", changes, source)
    return current

  if isinstance(value, dict):
    if isinstance(current, dict):
      _apply(current, value, path + ".", changes, source)
      return current
    if current is None:
      return value
    raise ValueError(
      f"{source}: {path} 目前是标量 {current!r}，不能再展开子键 {sorted(value)}"
    )

  # 标量 / 列表 / 元组：整体替换；list → 原类型是 tuple 时转回 tuple
  new = value
  if isinstance(current, tuple) and isinstance(value, list):
    new = tuple(value)
  changes.append(Change(path, current, new))
  return new


# ------------------------------------------------------------------- 展示
def counts(changes: list[Change]) -> tuple[int, int]:
  """(真改动数, 与默认相同的数)。"""
  real = [c for c in changes if not c.is_noop]
  return len(real), len(changes) - len(real)


def format_changes(changes: list[Change]) -> str:
  real = [c for c in changes if not c.is_noop]
  same = [c for c in changes if c.is_noop]
  if not real:
    return "（没有实际改动：yaml 与代码默认一致）"
  width = max(len(c.path) for c in real)
  lines = [f"{'参数':{width}s}  旧值 → 新值", "-" * (width + 26)]
  for c in real:
    lines.append(f"{c.path:{width}s}  {_short(c.old)} → {_short(c.new)}")
  if same:
    lines.append(f"（另有 {len(same)} 项与默认相同，略：{', '.join(c.path for c in same[:6])}"
                 + ("…）" if len(same) > 6 else "）"))
  return "\n".join(lines)


# ------------------------------------------------- 训练参数表（任务级，每个任务一张）
TABLE_DIR = "configs"
"""仓库根的 `configs/`（复数）：里面一个任务一个子目录。包内另有代码目录 `src/cquick_mjlab/config/`，别混。"""

TABLE_NAME = "train_config.yaml"
"""每个任务子目录下的这一份，就是这个任务的训练参数唯一来源。"""

DEFAULT_TASK_CONFIG = "k1_trapping"
"""默认任务名（= 停球的 experiment_name）。"""

LAST_APPLIED: dict[str, Any] | None = None
"""最近一次加载的结果：{file, stage, changes[], same_as_default}。

`runinfo` 用它把"这一轮用了哪份表、改了哪些项"写进 `<run>/params/summary.json`。
"""


def table_path(name: str = DEFAULT_TASK_CONFIG, root: str | Path | None = None) -> Path:
  """`<repo>/configs/<name>/train_config.yaml`（本文件在 ``<repo>/src/cquick_mjlab/``）。

  表**随仓库走**：`pip install -e .` 时这个路径就是仓库里的真文件。
  若把本包装成 wheel 装进 site-packages，按仓库相对路径就找不到表了——
  那种情况会**静默退回代码默认**（`apply_training_table` 返回空），训练照跑但参数不是表里的。
  训练一律用仓库里的 editable 安装。
  """
  base = Path(root).expanduser() if root is not None else Path(__file__).resolve().parents[2]
  return base / TABLE_DIR / name / TABLE_NAME


def apply_training_table(
  env_cfg: Any,
  rl_cfg: Any,
  play_cfg: Any | None = None,
  *,
  name: str = DEFAULT_TASK_CONFIG,
  path: str | Path | None = None,
) -> list[Change]:
  """读该任务的 `train_config.yaml`，把 ``env:`` / ``agent:`` 两段分别叠到配置实例上。

  在**任务注册时**调用一次（见 `tasks/trapping/config/k1/__init__.py`）。
  命令行仍能覆盖，因为 mjlab 把 ``TrainConfig.from_task()`` 返回的实例当作 tyro 的默认值。

  文件不存在时**跳过**（刚 clone 下来还没建表也能跑 `list-envs`）；
  文件写错（未知键、试图设 func、顶层多出别的段）则直接抛错，报错里带**表的完整路径**。
  """
  global LAST_APPLIED

  table = Path(path) if path is not None else table_path(name)
  if not table.exists():
    LAST_APPLIED = None
    return []

  data = load_yaml(table)
  unknown = {k for k in data if not isinstance(k, str) or not k.startswith("_")} - {"env", "agent"}
  if unknown:
    raise KeyError(
      f"{table}: 顶层只认 `env` / `agent`（以及 `_` 开头的备注），收到 {sorted(unknown)}"
    )

  changes: list[Change] = []
  if "env" in data:
    changes += apply_overrides(env_cfg, data["env"], source=f"{table}[env]", prefix="env.")
    if play_cfg is not None:
      # 回放用的副本跟着一起改，但只记一遍日志
      apply_overrides(play_cfg, data["env"], source=f"{table}[env]", prefix="env.")
  if "agent" in data:
    changes += apply_overrides(rl_cfg, data["agent"], source=f"{table}[agent]", prefix="agent.")

  real = [c for c in changes if not c.is_noop]
  LAST_APPLIED = {
    "file": str(table),
    "stage": data.get("_stage"),
    "note": data.get("_note"),
    "changes": [str(c) for c in real],
    "same_as_default": len(changes) - len(real),
  }
  return changes


def describe(env_cfg: Any, rl_cfg: Any) -> dict[str, Any]:
  """给人看的一行摘要（注册时打印 / 排查时调用）。"""
  rewards = getattr(env_cfg, "rewards", None) or {}
  active = sum(1 for t in rewards.values() if abs(getattr(t, "weight", 0.0)) > 1e-12)
  return {
    "奖励项": f"{active}/{len(rewards)} 项非零",
    "num_envs": getattr(getattr(env_cfg, "scene", None), "num_envs", None),
    "episode_length_s": getattr(env_cfg, "episode_length_s", None),
    "max_iterations": getattr(rl_cfg, "max_iterations", None),
    "seed": getattr(rl_cfg, "seed", None),
  }


# ------------------------------------------------- 回读：表的字段结构 + 实际生效值
_MISSING = object()


def _child(node: Any, key: str) -> Any:
  if isinstance(node, dict):
    return node[key] if key in node else _MISSING
  return getattr(node, key, _MISSING)


def _plain(value: Any) -> Any:
  """把张量 / numpy 标量 / tuple 化成 JSON 能吃的原生类型。"""
  if isinstance(value, (str, int, float, bool)) or value is None:
    return value
  if isinstance(value, (list, tuple)):
    return [_plain(v) for v in value]
  if isinstance(value, dict):
    return {str(k): _plain(v) for k, v in value.items()}
  for attr in ("item", "tolist"):
    fn = getattr(value, attr, None)
    if callable(fn):
      try:
        return _plain(fn())
      except Exception:  # noqa: BLE001  张量有多元素时 .item() 会抛，退回 repr
        return repr(value)
  return value if isinstance(value, (str, int, float, bool)) else repr(value)


def _same(a: Any, b: Any) -> bool:
  """宽松比较：列表逐项、浮点给容差、张量转原生再比。"""
  try:
    if isinstance(b, (list, tuple)) and isinstance(a, (list, tuple)):
      return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
      return False
    if isinstance(a, float) or isinstance(b, float):
      return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))
    return bool(a == b)
  except Exception:  # noqa: BLE001
    return False


def _walk(node: Any, spec: Any, path: str, cli: list[dict], missing: list[str]) -> Any:
  if isinstance(spec, dict):
    out: dict[str, Any] = {}
    for key, sub in spec.items():
      if isinstance(key, str) and key.startswith("_"):
        continue  # 表里的 `_note` / `_stage` 是备注，不是参数
      kid = _child(node, key)
      sub_path = f"{path}.{key}"
      if kid is _MISSING:
        out[key] = None
        missing.append(sub_path)
        continue
      out[key] = _walk(kid, sub, sub_path, cli, missing)
    return out
  # 表里对配置对象用标量简写（`r_track: -250.0` = 只改 weight），回读也按标量给
  if dataclasses.is_dataclass(node) and hasattr(node, "weight") and not isinstance(spec, (dict, list, tuple)):
    weight = getattr(node, "weight")
    if not _same(weight, spec):
      cli.append({"path": f"{path}.weight", "table": _plain(spec), "effective": _plain(weight)})
    return _plain(weight)
  if not _same(node, spec):
    cli.append({"path": path, "table": _plain(spec), "effective": _plain(node)})
  return _plain(node)


def effective_table(env_cfg: Any, rl_cfg: Any, data: dict) -> tuple[dict, list[dict], list[str]]:
  """按参数表的**字段结构**回读「实际生效值」（命令行已覆盖过配置实例）。

  返回 ``(effective, cli_overrides, missing)``：

  - ``effective``：与表同构的嵌套 dict，值取自活配置（`env.cfg` / `rl_cfg`）；
  - ``cli_overrides``：``[{path, table, effective}]`` —— 表里写了但活配置不是这个值，
    说明这一项被命令行改过（优先级 命令行 > 表）；
  - ``missing``：表里有、活配置里找不到的路径（表写错键或上游删字段的信号）。
  """
  effective: dict[str, Any] = {}
  cli: list[dict] = []
  missing: list[str] = []
  for section in ("env", "agent"):
    if section not in data:
      continue
    root = env_cfg if section == "env" else rl_cfg
    if root is None:
      missing.append(section)
      continue
    effective[section] = _walk(root, data[section], section, cli, missing)
  return effective, cli, missing


def main(argv: list[str] | None = None) -> int:
  """打印训练参数表相对代码默认改了哪些项：``python -m cquick_mjlab.config_override``。"""
  import argparse

  ap = argparse.ArgumentParser(description="查看训练参数表的效果（不训练）")
  ap.add_argument("--name", default=DEFAULT_TASK_CONFIG, help="任务配置名，默认 k1_trapping")
  ap.add_argument("--table", default=None, help="直接指定文件（默认 configs/<name>/train_config.yaml）")
  args = ap.parse_args(argv)

  import mjlab.tasks  # noqa: F401  触发任务注册

  from cquick_mjlab.tasks.trapping.config.k1.env_cfgs import make_trapping_env_cfg
  from cquick_mjlab.tasks.trapping.config.k1.rl_cfg import trapping_ppo_runner_cfg

  target = Path(args.table) if args.table else table_path(args.name)
  if not Path(target).exists():
    print(f"没有找到参数表：{target}")
    return 1

  env_cfg = make_trapping_env_cfg()
  play_cfg = make_trapping_env_cfg(play=True)
  rl_cfg = trapping_ppo_runner_cfg()
  changes = apply_training_table(env_cfg, rl_cfg, play_cfg, name=args.name, path=target)

  info = LAST_APPLIED or {}
  print(f"参数表：{info.get('file')}")
  print(f"阶段：  {info.get('stage') or '（未写 _stage）'}")
  if info.get("note"):
    print(f"备注：  {info['note']}")
  print()
  print(format_changes(changes))
  print()
  for key, value in describe(env_cfg, rl_cfg).items():
    print(f"  {key:18s} = {value}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())