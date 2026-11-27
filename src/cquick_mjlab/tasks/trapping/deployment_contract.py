"""停球任务的部署契约（12 维腿动作 / 64 维 actor 观测）。

机制在库级的 ``cquick_mjlab.deploy``；本文件只负责**填数字**，并保持老导入路径可用：

    from cquick_mjlab.tasks.trapping.deployment_contract import METADATA, write_metadata

契约内容（改任何一项都必须升 ``CONTRACT_NAME`` 的版本号，真机侧按版本号对齐）：

    输入  obs[1,64]  顺序见 OBSERVATION_NAMES（= env_cfgs 里 actor 的 term 顺序）
    输出  actions[1,12]  顺序 = LEG_JOINTS（= 真机写入顺序）
    执行  target = default_joint_pos + clip(a, -1, 1) * action_scale   （单位 rad）
    补齐  头 2 + 臂 8 个关节由确定性控制器给，不由策略输出

数值全部来自 ``contract.py``（单一来源），本文件不再手抄 scale / 默认站姿。
"""

from __future__ import annotations

from pathlib import Path

from cquick_mjlab.deploy.metadata import (
  ExportMetadata,
  load_metadata,
  validate_metadata_file as _validate_file,
  write_metadata as _write,
)
from cquick_mjlab.deploy.onnx_tools import annotate_onnx as _annotate
from cquick_mjlab.deploy.onnx_tools import check_onnx_with_metadata_file

from .contract import (
  ACTION_DIM,
  ARM_JOINTS,
  DEFAULT_LEG_JOINT_POS,
  HEAD_JOINTS,
  LEG_ACTION_SCALE_ORDERED,
  LEG_JOINTS,
)

CONTRACT_NAME = "k1-trapping-v2"

#: actor 观测的拼装顺序（进 ONNX 的 64 维，顺序不许改）。
OBSERVATION_NAMES: tuple[str, ...] = (
  "base_ang_vel[3]",
  "projected_gravity[3]",
  "leg_joint_pos[12]",
  "leg_joint_vel[12]",
  "last_action[12]",
  "u_star[5]",
  "ball_pos_b[3]",
  "ball_vel_b[3]",
  "upper_joint_pos[10]",
  "ball_visible[1]",
)

METADATA = ExportMetadata(
  contract=CONTRACT_NAME,
  action_names=LEG_JOINTS,
  action_scale=LEG_ACTION_SCALE_ORDERED,
  default_joint_pos=DEFAULT_LEG_JOINT_POS,
  observation_names=OBSERVATION_NAMES,
  excluded_joint_names=HEAD_JOINTS + ARM_JOINTS,
  notes={
    "obs_normalization": "已并进 ONNX（/obs_normalizer/Sub|Div）；部署侧喂原始观测，不要再归一化",
    "action_clip": "部署侧对网络输出先 clip 到 [-1,1] 再乘 scale；训练侧 TrappingAction 同样先 clamp",
    "control_hz": "策略 50 Hz（0.02 s），低层 PD 500 Hz；头臂由确定性控制器每子步补齐",
    "units": "关节角 rad；动作 scale 单位 rad/单位动作",
  },
)
METADATA.validate()

__all__ = [
  "ACTION_DIM",
  "ARM_JOINTS",
  "CONTRACT_NAME",
  "HEAD_JOINTS",
  "LEG_JOINTS",
  "METADATA",
  "OBSERVATION_NAMES",
  "annotate_onnx",
  "check_onnx_with_metadata_file",
  "metadata_dict",
  "read_metadata",
  "validate_metadata_file",
  "write_metadata",
]


def metadata_dict() -> dict:
  return METADATA.to_dict()


def write_metadata(path: str | Path) -> Path:
  """写出契约 json（训练结束时 runner 会自动写一份到 run 目录）。"""
  return _write(METADATA, path)


def read_metadata(path: str | Path) -> ExportMetadata:
  meta = load_metadata(path)
  assert meta.contract == CONTRACT_NAME, (
    f"这份 json 的契约是 {meta.contract}，当前代码是 {CONTRACT_NAME}（代码与产物版本不匹配）"
  )
  return meta


def annotate_onnx(path: str | Path) -> Path:
  """把契约写进 ONNX metadata（保留上游 booster_mjlab 的 joint_names 等）。"""
  return _annotate(path, METADATA)


def validate_metadata_file(path: str | Path) -> dict:
  """校验 json 契约，并与当前代码的 METADATA 逐项比对。"""
  return _validate_file(path, expect=METADATA)