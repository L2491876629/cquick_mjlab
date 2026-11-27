"""评测侧：在仿真里跑训练产物、算判据指标、出 json/csv。

    python -m cquick_mjlab.eval rollout --task <task_id> --onnx <onnx> --episodes 20
    python -m cquick_mjlab.eval report  --json <results.json>

和 ``deploy`` 的分工：
    ``deploy``  只管"产物能不能被正确使用"（形状、顺序、scale、观测拼装）；
    ``eval``    管"这个产物行为如何"（成功率、残余球速、轨迹误差）。
"""

from .metrics import EpisodeResult, format_report, summarize, write_csv, write_json
from .rollout import rollout, save_outputs

__all__ = [
  "EpisodeResult",
  "format_report",
  "rollout",
  "save_outputs",
  "summarize",
  "write_csv",
  "write_json",
]