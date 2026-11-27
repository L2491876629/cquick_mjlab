"""部署侧工具：导出契约、ONNX 读写、观测拼装、推理。与任务无关。

任务只需要提供一份 :class:`~cquick_mjlab.deploy.metadata.ExportMetadata`
（见 ``tasks/<task>/deployment_contract.py``），其余由这里处理::

    python -m cquick_mjlab.deploy check   --onnx <run>/model.onnx --metadata <run>/metadata.json
    python -m cquick_mjlab.deploy info    --onnx <run>/model.onnx
    python -m cquick_mjlab.deploy annotate --onnx <a.onnx> --metadata <run>/metadata.json
    python -m cquick_mjlab.deploy obs     --metadata <run>/metadata.json
"""

from .metadata import (
  ExportMetadata,
  load_metadata,
  observation_dim_of,
  parse_observation_layout,
  validate_metadata_file,
  write_metadata,
)
from .obs_builder import ObsBuilder
from .policy import OnnxPolicy

__all__ = [
  "ExportMetadata",
  "ObsBuilder",
  "OnnxPolicy",
  "load_metadata",
  "observation_dim_of",
  "parse_observation_layout",
  "validate_metadata_file",
  "write_metadata",
]