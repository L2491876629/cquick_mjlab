"""按导出契约把命名观测拼成一个向量 —— 部署侧最容易拼错的地方。

B-Human / 任何宿主程序手里是一堆命名量（球位、关节角、IMU…），而网络要的是一条
按固定顺序拼好的 64 维向量。顺序错了不会报错，只会**安静地跑出错误动作**。
所以拼接这件事只有一个入口::

    builder = ObsBuilder(meta.observation_names)
    obs = builder.build({
        "base_ang_vel": gyro,            # (3,)
        "projected_gravity": grav,       # (3,)
        "leg_joint_pos": q_leg - q0_leg, # (12,)
        ...
    })                                   # -> (64,) float32

``build`` 会检查：名字缺没缺、每个量维数对不对、拼出来的总维数等于契约。
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .metadata import parse_observation_layout


class ObsBuilder:
  def __init__(self, observation_names: Sequence[str]):
    self._layout = parse_observation_layout(observation_names)
    self._names = tuple(n for n, _ in self._layout)
    self._dims = tuple(d for _, d in self._layout)

  # ------------------------------------------------------------------ 属性
  @property
  def names(self) -> tuple[str, ...]:
    return self._names

  @property
  def dims(self) -> tuple[int, ...]:
    return self._dims

  @property
  def total_dim(self) -> int:
    return int(sum(self._dims))

  def __len__(self) -> int:
    return len(self._names)

  def __repr__(self) -> str:
    return f"ObsBuilder({self.total_dim}D: {', '.join(f'{n}[{d}]' for n, d in self._layout)})"

  # ------------------------------------------------------------------ 校验
  def check(self, values: Mapping[str, object]) -> list[str]:
    """返回问题列表（空 = 可拼接）。不抛异常，便于一次性把所有缺项报全。"""
    problems: list[str] = []
    for name, dim in self._layout:
      if name not in values:
        problems.append(f"缺观测项 '{name}'（需要 {dim} 维）")
        continue
      arr = np.asarray(values[name], dtype=np.float32)
      if arr.ndim == 0:
        problems.append(f"观测项 '{name}' 是标量，需要 {dim} 维")
      elif arr.shape[-1] != dim:
        problems.append(f"观测项 '{name}' 最后一维是 {arr.shape[-1]}，契约要求 {dim}")
    extra = sorted(set(values) - set(self._names))
    if extra:
      problems.append(f"多给了契约里没有的观测项: {extra}（会被忽略，但通常意味着拼错了）")
    return problems

  # ------------------------------------------------------------------ 拼接
  def build(self, values: Mapping[str, object]) -> np.ndarray:
    """按契约顺序拼成 ``(..., total_dim)`` 的 float32 数组。"""
    problems = self.check(values)
    if problems:
      raise ValueError("观测拼装失败:\n  - " + "\n  - ".join(problems))
    parts = []
    for name in self._names:
      arr = np.asarray(values[name], dtype=np.float32)
      parts.append(arr)
    out = np.concatenate(parts, axis=-1)
    if out.shape[-1] != self.total_dim:  # 理论上不会走到，留着防以后改 layout
      raise AssertionError(f"拼出来 {out.shape[-1]} 维，契约是 {self.total_dim} 维")
    return out


def split_observation(obs: np.ndarray, observation_names: Sequence[str]) -> dict[str, np.ndarray]:
  """``build`` 的逆操作：把一条观测拆回命名量（排查"第几位是谁"时用）。"""
  layout = parse_observation_layout(observation_names)
  arr = np.asarray(obs, dtype=np.float32)
  out: dict[str, np.ndarray] = {}
  start = 0
  for name, dim in layout:
    out[name] = arr[..., start : start + dim]
    start += dim
  if start != arr.shape[-1]:
    raise ValueError(f"观测长度 {arr.shape[-1]} 与契约 {start} 不一致")
  return out