"""Pure-Python deploy/export contract shared by training checks and F-layer adapters."""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from .contract import ACTION_DIM, CONTRACT, LEG_JOINTS, HEAD_JOINTS, ARM_JOINTS

@dataclass(frozen=True)
class ExportMetadata:
    contract: str = "k1-trapping-v2"
    action_dim: int = ACTION_DIM
    action_names: tuple[str, ...] = LEG_JOINTS
    excluded_joint_names: tuple[str, ...] = HEAD_JOINTS + ARM_JOINTS
    action_range: tuple[float, float] = (-1.0, 1.0)
    action_scale: tuple[float, ...] = (0.1196875, 0.2375, 0.2125, 0.35, 0.1915, 0.1915, 0.1196875, 0.2375, 0.2125, 0.35, 0.1915, 0.1915)
    default_joint_pos: tuple[float, ...] = (0.0, 0.0, -0.4, 0.8, -0.4, 0.0, 0.0, 0.0, -0.4, 0.8, -0.4, 0.0)
    observation_dim: int = 64
    observation_names: tuple[str, ...] = (
        "base_ang_vel[3]", "projected_gravity[3]", "leg_joint_pos[12]",
        "leg_joint_vel[12]", "last_action[12]", "u_star[5]",
        "ball_pos_b[3]", "ball_vel_b[3]", "upper_joint_pos[10]", "ball_visible[1]",
    )
    def validate(self) -> None:
        assert self.action_dim == len(self.action_names) == ACTION_DIM
        assert len(set(self.action_names)) == ACTION_DIM
        assert len(self.action_scale) == ACTION_DIM
        assert len(self.default_joint_pos) == ACTION_DIM
        assert self.observation_dim == 64
        assert sum(int(x.rsplit("[", 1)[1][:-1]) for x in self.observation_names) == self.observation_dim
        assert set(self.action_names).isdisjoint(self.excluded_joint_names)
        assert self.action_range == (-1.0, 1.0)

METADATA = ExportMetadata()
METADATA.validate()

def metadata_dict() -> dict:
    d = asdict(METADATA)
    d["action_names"] = list(METADATA.action_names)
    d["excluded_joint_names"] = list(METADATA.excluded_joint_names)
    d["observation_names"] = list(METADATA.observation_names)
    d["action_range"] = list(METADATA.action_range)
    d["action_scale"] = list(METADATA.action_scale)
    return d

def write_metadata(path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(metadata_dict(), indent=2) + "\n", encoding="utf-8")
    return path

def annotate_onnx(path: str | Path) -> Path:
    """Rewrite framework-wide 22-joint metadata to the 12-D deploy contract."""
    import onnx
    path = Path(path)
    model = onnx.load(str(path))
    shape = model.graph.output[0].type.tensor_type.shape.dim
    assert (shape[-1].dim_value or 0) == ACTION_DIM
    del model.metadata_props[:]
    for key, value in metadata_dict().items():
        if isinstance(value, (list, tuple)):
            value = ",".join(str(x) for x in value)
        elif isinstance(value, bool):
            value = str(value).lower()
        else:
            value = str(value)
        prop = model.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.save(model, str(path))
    return path


def validate_metadata_file(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"contract", "action_dim", "action_names", "excluded_joint_names", "action_range", "observation_dim", "observation_names"}
    assert required <= data.keys(), sorted(required - data.keys())
    assert data["action_dim"] == ACTION_DIM
    assert data["action_names"] == list(LEG_JOINTS)
    assert set(data["action_names"]).isdisjoint(data["excluded_joint_names"])
    assert data["action_range"] == [-1.0, 1.0]
    assert data["observation_dim"] == 64
    return data
