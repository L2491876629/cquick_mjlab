"""ONNX 读写：把导出契约写进模型、校验模型与契约是否自洽。

约定（rsl_rl 导出）：单输入 ``obs`` ``[1, observation_dim]``、单输出 ``actions``
``[1, action_dim]``，且 **obs 归一化已经并进模型**（导出图里有
``/obs_normalizer/Sub`` 与 ``/obs_normalizer/Div``）——部署侧喂原始观测即可，不要再归一化一次。
"""

from __future__ import annotations

import json
from pathlib import Path

from .metadata import ExportMetadata, load_metadata


def _require_onnx():
  try:
    import onnx  # noqa: F401
  except ImportError as exc:  # pragma: no cover - 环境问题
    raise RuntimeError("需要 onnx：`uv pip install onnx`（setup.sh 已含）") from exc
  import onnx as _onnx

  return _onnx


def _dims(value_info) -> list[int]:
  return [d.dim_value for d in value_info.type.tensor_type.shape.dim]


def _dtype(value_info) -> str:
  _require_onnx()
  from onnx import TensorProto

  return TensorProto.DataType.Name(value_info.type.tensor_type.elem_type)


def summarize_onnx(path: str | Path) -> dict:
  """读模型结构，不改文件。"""
  onnx = _require_onnx()
  model = onnx.load(str(path))
  inputs = [(i.name, _dims(i), _dtype(i)) for i in model.graph.input]
  outputs = [(o.name, _dims(o), _dtype(o)) for o in model.graph.output]
  meta_props = {p.key: p.value for p in model.metadata_props}
  return {
    "path": str(path),
    "size_bytes": Path(path).stat().st_size,
    "inputs": inputs,
    "outputs": outputs,
    "nodes": len(model.graph.node),
    "opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in model.opset_import],
    "metadata": meta_props,
  }


def annotate_onnx(
  path: str | Path,
  meta: ExportMetadata,
  keep_existing: bool = True,
) -> Path:
  """把契约写进 ONNX 的 metadata_props。

  ``keep_existing=True``（默认）保留上游 booster_mjlab 写的
  ``joint_names`` / ``joint_stiffness`` / ``observation_names`` 等，只覆盖本契约的键。
  之前那版直接 ``del model.metadata_props[:]`` 会把上游信息一起抹掉。
  """
  onnx = _require_onnx()
  meta.validate()
  path = Path(path)
  model = onnx.load(str(path))

  ours = {
    "contract": meta.contract,
    "action_dim": str(meta.action_dim),
    "observation_dim": str(meta.observation_dim),
    "action_names": ",".join(meta.action_names),
    "action_scale": ",".join(f"{s:.7g}" for s in meta.action_scale),
    "action_range": ",".join(f"{x:.3g}" for x in meta.action_range),
    "default_joint_pos": ",".join(f"{x:.7g}" for x in meta.default_joint_pos),
    "observation_names": ",".join(meta.observation_names),
    "excluded_joint_names": ",".join(meta.excluded_joint_names),
  }
  if meta.notes:
    ours["notes"] = json.dumps(dict(meta.notes), ensure_ascii=False)

  if keep_existing:
    existing = {p.key: p.value for p in model.metadata_props}
    existing.update(ours)
    kept = existing
  else:
    kept = ours

  del model.metadata_props[:]
  for key in sorted(kept):
    prop = model.metadata_props.add()
    prop.key, prop.value = key, kept[key]

  onnx.save(model, str(path))
  return path


def check_onnx(
  path: str | Path,
  expect: ExportMetadata | None = None,
  *,
  require_metadata: bool = False,
) -> dict:
  """校验模型与契约自洽；不自洽直接抛 AssertionError（不要静默通过）。

  检查项：单输入单输出、float32、观测维数、动作维数、元数据（若存在/被要求）。
  """
  info = summarize_onnx(path)
  assert len(info["inputs"]) == 1, f"期望单输入，实际 {info['inputs']}"
  assert len(info["outputs"]) == 1, f"期望单输出，实际 {info['outputs']}"

  in_name, in_dims, in_dtype = info["inputs"][0]
  out_name, out_dims, out_dtype = info["outputs"][0]
  assert in_dtype == "FLOAT", f"输入 {in_name} dtype={in_dtype}，部署侧按 float32 喂"
  assert out_dtype == "FLOAT", f"输出 {out_name} dtype={out_dtype}"
  assert len(in_dims) == 2 and in_dims[0] == 1, (
    f"输入 {in_name} shape={in_dims}；导出约定是 [1, obs_dim]（batch 固定 1）"
  )
  assert len(out_dims) == 2 and out_dims[0] == 1, f"输出 {out_name} shape={out_dims}"
  if expect is not None:
    assert in_dims[1] == expect.observation_dim, (
      f"输入维数 {in_dims[1]} != 契约 {expect.observation_dim}"
    )
    assert out_dims[1] == expect.action_dim, (
      f"输出维数 {out_dims[1]} != 契约 {expect.action_dim}"
    )
    got = info["metadata"]
    if require_metadata:
      assert "contract" in got, "ONNX 里没有本契约的 metadata（先跑 deploy annotate）"
    if "contract" in got:
      assert got["contract"] == expect.contract, (
        f"ONNX 契约 {got['contract']} != 期望 {expect.contract}"
      )
      assert got["action_names"].split(",") == list(expect.action_names), "ONNX 动作关节顺序与契约不一致"
      scales = [float(x) for x in got["action_scale"].split(",")]
      assert all(abs(a - b) < 1e-6 for a, b in zip(scales, expect.action_scale)), (
        "ONNX action_scale 与契约不一致"
      )
  info["obs_dim"] = in_dims[1]
  info["action_dim"] = out_dims[1]
  return info


def check_onnx_with_metadata_file(
  onnx_path: str | Path, metadata_path: str | Path
) -> dict:
  """同时给出 onnx 与 json 契约时的完整校验。"""
  meta = load_metadata(metadata_path)
  return check_onnx(onnx_path, expect=meta, require_metadata=False)