"""ONNX 策略推理封装（部署侧与评测共用同一份推理代码）。

导出的模型 batch 固定为 1（`dynamic_axes={}`），所以这里对 N 个环境逐条推理再摞起来。
CPU 就够：一次前向 64→12 的网络在 CPU 上是几十微秒量级。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class OnnxPolicy:
  """把 ONNX 包成一个 ``act(obs) -> actions`` 的对象。"""

  def __init__(self, path: str | Path, device: str = "cpu"):
    try:
      import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - 环境问题
      raise RuntimeError(
        "需要 onnxruntime：在 ~/cquick_mjlab 下执行 `.venv/bin/python -m pip install onnxruntime`"
        "（或跑 scripts/setup.sh，已包含）"
      ) from exc

    self.path = str(path)
    providers = ["CPUExecutionProvider"]
    if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
      providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    self._session = ort.InferenceSession(self.path, providers=providers)
    self.input_name = self._session.get_inputs()[0].name
    self.output_name = self._session.get_outputs()[0].name
    in_shape = self._session.get_inputs()[0].shape
    out_shape = self._session.get_outputs()[0].shape
    self.obs_dim = int(in_shape[-1])
    self.action_dim = int(out_shape[-1])

  def act(self, obs: np.ndarray) -> np.ndarray:
    """``obs``: ``(obs_dim,)`` 或 ``(N, obs_dim)`` → ``(action_dim,)`` / ``(N, action_dim)``。"""
    arr = np.asarray(obs, dtype=np.float32)
    single = arr.ndim == 1
    batch = arr.reshape(1, -1) if single else arr
    if batch.shape[-1] != self.obs_dim:
      raise ValueError(f"观测维数 {batch.shape[-1]} != 模型输入 {self.obs_dim}")
    outs = [
      self._session.run([self.output_name], {self.input_name: row.reshape(1, -1)})[0]
      for row in batch
    ]
    result = np.concatenate(outs, axis=0).astype(np.float32)
    return result[0] if single else result

  def __repr__(self) -> str:
    return f"OnnxPolicy({Path(self.path).name}, {self.obs_dim}->{self.action_dim})"