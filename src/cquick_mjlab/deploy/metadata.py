"""任务无关的导出契约：ONNX 旁边那套「这个模型怎么用」的说明。

一个训练产物要能被别人（部署侧、队友、B-Human）正确使用，必须固定四件事：

1. 输入是什么、按什么顺序拼（``observation_names``，写成 ``name[dim]``）；
2. 输出是什么、每个数对应哪个关节（``action_names``）；
3. 输出怎么变成关节目标（``target = default_joint_pos + clip(a) * action_scale``）；
4. 哪些关节不由策略控制（``excluded_joint_names``，由确定性控制器补齐）。

本模块只提供机制；具体数值由任务填（见
``tasks/trapping/deployment_contract.py``）。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

_LAYOUT_RE = re.compile(r"^(?P<name>.+?)\[(?P<dim>\d+)\]$")


def parse_observation_layout(names: Sequence[str]) -> list[tuple[str, int]]:
  """把 ``("base_ang_vel[3]", ...)`` 解析成 ``[("base_ang_vel", 3), ...]``。"""
  layout: list[tuple[str, int]] = []
  for item in names:
    m = _LAYOUT_RE.match(str(item).strip())
    if m is None:
      raise ValueError(f"观测项 '{item}' 必须写成 name[dim]，例如 'u_star[5]'")
    layout.append((m.group("name"), int(m.group("dim"))))
  return layout


def observation_dim_of(names: Sequence[str]) -> int:
  return sum(dim for _, dim in parse_observation_layout(names))


@dataclass(frozen=True)
class ExportMetadata:
  """一个策略产物的部署契约。"""

  contract: str
  """契约名 + 版本，例如 ``k1-trapping-v2``。改动作顺序/scale/观测布局必须升版本。"""

  action_names: tuple[str, ...]
  action_scale: tuple[float, ...]
  default_joint_pos: tuple[float, ...]
  observation_names: tuple[str, ...]
  action_range: tuple[float, float] = (-1.0, 1.0)
  excluded_joint_names: tuple[str, ...] = ()
  notes: Mapping[str, str] = field(default_factory=dict)
  """人读的补充说明（写进 json，不进 ONNX）。"""

  # ---------------------------------------------------------------- 派生量
  @property
  def action_dim(self) -> int:
    return len(self.action_names)

  @property
  def observation_dim(self) -> int:
    return observation_dim_of(self.observation_names)

  @property
  def observation_layout(self) -> list[tuple[str, int]]:
    return parse_observation_layout(self.observation_names)

  # ---------------------------------------------------------------- 校验
  def validate(self) -> None:
    assert self.contract, "契约名不能为空"
    assert self.action_dim > 0, "动作维数必须 > 0"
    assert len(set(self.action_names)) == self.action_dim, "动作关节名有重复"
    assert len(self.action_scale) == self.action_dim, (
      f"action_scale 有 {len(self.action_scale)} 项，动作有 {self.action_dim} 个"
    )
    assert all(math.isfinite(s) and abs(s) > 1e-9 for s in self.action_scale), (
      "action_scale 出现 0/NaN：该关节会完全不可控（历史事故）"
    )
    assert len(self.default_joint_pos) == self.action_dim, "默认站姿数量与动作维数不一致"
    assert self.action_range == (-1.0, 1.0), "策略输出约定为 [-1, 1]"
    assert not set(self.action_names) & set(self.excluded_joint_names), (
      "动作关节与被排除关节重叠"
    )
    assert self.observation_dim > 0, "观测维数必须 > 0"
    for name, dim in self.observation_layout:
      assert dim > 0, f"观测项 '{name}' 维数必须 > 0"

  # ---------------------------------------------------------------- 序列化
  def to_dict(self) -> dict:
    d = asdict(self)
    for key in (
      "action_names", "action_scale", "default_joint_pos", "observation_names",
      "excluded_joint_names",
    ):
      d[key] = list(d[key])
    d["action_range"] = list(self.action_range)
    d["action_dim"] = self.action_dim
    d["observation_dim"] = self.observation_dim
    d["notes"] = dict(self.notes)
    return d

  @classmethod
  def from_dict(cls, data: Mapping) -> "ExportMetadata":
    return cls(
      contract=str(data["contract"]),
      action_names=tuple(data["action_names"]),
      action_scale=tuple(float(x) for x in data["action_scale"]),
      default_joint_pos=tuple(float(x) for x in data["default_joint_pos"]),
      observation_names=tuple(data["observation_names"]),
      action_range=tuple(data.get("action_range", (-1.0, 1.0))),  # type: ignore[arg-type]
      excluded_joint_names=tuple(data.get("excluded_joint_names", ())),
      notes=dict(data.get("notes", {})),
    )


# -------------------------------------------------------------------- 落盘
def write_metadata(meta: ExportMetadata, path: str | Path) -> Path:
  """把契约写成 json（人可读、可 diff、可入 git）。"""
  meta.validate()
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(meta.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
  return path


def load_metadata(path: str | Path) -> ExportMetadata:
  meta = ExportMetadata.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
  meta.validate()
  return meta


def validate_metadata_file(path: str | Path, expect: ExportMetadata | None = None) -> dict:
  """校验 json 契约；给了 ``expect`` 就逐项比对（防止任务侧改了数值没升版本）。"""
  data = json.loads(Path(path).read_text(encoding="utf-8"))
  required = {
    "contract", "action_dim", "action_names", "action_range", "action_scale",
    "default_joint_pos", "observation_dim", "observation_names",
  }
  assert required <= set(data), f"metadata 缺字段: {sorted(required - set(data))}"
  meta = ExportMetadata.from_dict(data)
  meta.validate()
  assert data["action_dim"] == meta.action_dim
  assert data["observation_dim"] == meta.observation_dim
  if expect is not None:
    expect.validate()
    assert meta.contract == expect.contract, f"契约名不一致: {meta.contract} != {expect.contract}"
    assert meta.action_names == expect.action_names, "动作关节顺序不一致"
    assert all(
      abs(a - b) < 1e-9 for a, b in zip(meta.action_scale, expect.action_scale)
    ), "action_scale 不一致"
    assert meta.observation_names == expect.observation_names, "观测布局不一致"
  return data