"""库级 PPO runner：在 booster_mjlab 的基础上加两件事，别的都不动。

1. **训练开始时写参数快照** ``<run>/params/summary.json``（见 :mod:`cquick_mjlab.runinfo`），
   顺带把任务自己的部署契约写成 ``<run>/params/metadata.json``；
2. **每次存 checkpoint 后给导出的 ONNX 打上部署契约**（动作顺序/scale/观测布局），
   这样任何一次导出的模型都自带"怎么用"，不依赖人记。

约定：任务通过子类绑定自己（见 ``tasks/trapping/config/k1/__init__.py``）::

    class TrappingRunner(CQuickOnPolicyRunner):
        task_id = "Mjlab-Trapping-Flat-Booster-K1"
        metadata = METADATA

两件事都是**旁路**：失败只打印警告，绝不让训练挂掉（参数快照挂了不影响出策略）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# 先 import mjlab：它会在 import 时扫描 `mjlab.tasks` entry point 并导入各任务包。
# 如果不先让它扫完，直接 import booster_mjlab.rl.runner 会与 booster_mjlab 自己的
# 半初始化（rl.config）撞车，报 "partially initialized module"。
import mjlab  # noqa: F401

from booster_mjlab.rl.runner import BoosterOnPolicyRunner


class CQuickOnPolicyRunner(BoosterOnPolicyRunner):
  """战队通用 runner。任务子类负责填 ``task_id`` 与 ``metadata``。"""

  task_id: str | None = None
  metadata: Any | None = None

  def __init__(self, env, train_cfg, log_dir: str | None = None, device: str = "cpu") -> None:
    self._cq_log_dir = log_dir
    self._cq_train_cfg = train_cfg
    super().__init__(env, train_cfg, log_dir, device)
    self._cq_annotated = False
    self._write_run_snapshot()

  # ---------------------------------------------------------------- 内部
  def _resolve_log_dir(self) -> Path | None:
    logger = getattr(self, "logger", None)
    log_dir = getattr(logger, "log_dir", None) if logger is not None else None
    if log_dir:
      return Path(str(log_dir))
    return Path(self._cq_log_dir) if self._cq_log_dir else None

  def _write_run_snapshot(self) -> None:
    log_dir = self._resolve_log_dir()
    if log_dir is None:
      return
    try:
      from .runinfo import write_run_params

      path = write_run_params(
        self.env, self._cq_train_cfg, log_dir, task_id=self.task_id,
        code_root=Path(__file__).resolve().parents[1],
      )
      print(f"[cquick] 参数快照 → {path}")
    except Exception as exc:  # 旁路，不许影响训练
      print(f"[cquick][WARN] 参数快照写失败（不影响训练）: {exc}")
    try:
      if self.metadata is not None:
        from .deploy.metadata import write_metadata

        meta_path = write_metadata(self.metadata, log_dir / "params" / "metadata.json")
        print(f"[cquick] 部署契约 → {meta_path}")
    except Exception as exc:
      print(f"[cquick][WARN] 部署契约写失败（不影响训练）: {exc}")

  def _annotate_exported_onnx(self, checkpoint_path: str) -> None:
    if self.metadata is None:
      return
    try:
      from .deploy.onnx_tools import annotate_onnx, check_onnx

      policy_dir = Path(checkpoint_path).parent
      onnx_path = policy_dir / f"{policy_dir.name}.onnx"
      if not onnx_path.exists():
        return
      annotate_onnx(onnx_path, self.metadata)
      check_onnx(onnx_path, expect=self.metadata)
      if not self._cq_annotated:
        print(f"[cquick] ONNX 已带部署契约（{self.metadata.contract}）: {onnx_path.name}")
        self._cq_annotated = True
    except Exception as exc:
      print(f"[cquick][WARN] ONNX 契约标注失败（不影响训练）: {exc}")

  # ---------------------------------------------------------------- 覆写
  def save(self, path: str, infos=None) -> None:
    super().save(path, infos)
    self._annotate_exported_onnx(path)