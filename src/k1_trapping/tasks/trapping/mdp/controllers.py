"""Deterministic head/arm controllers used by the trapping action term.

These are simulation-side equivalents of the B-Human request semantics: head
tracks a ball in robot coordinates and arms select a named keyframe. They are
not RL outputs and do not remove the corresponding joints from the physics.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class HeadControllerConfig:
    yaw_limit: tuple[float, float] = (-1.2, 1.2)
    pitch_limit: tuple[float, float] = (-0.5, 0.5)
    yaw_gain: float = 1.0
    pitch_gain: float = 1.0
    lost_target: str = "hold"

class HeadMotionEquivalent:
    def __init__(self, cfg: HeadControllerConfig = HeadControllerConfig()):
        self.cfg = cfg

    def __call__(self, ball_pos_b: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """Return [yaw,pitch] targets; ball_pos_b is [N,3], current is [N,2]."""
        visible = torch.isfinite(ball_pos_b).all(-1) & (ball_pos_b[:, 0] > 0.0)
        yaw = torch.atan2(ball_pos_b[:, 1], ball_pos_b[:, 0]) * self.cfg.yaw_gain
        pitch = torch.atan2(ball_pos_b[:, 2], torch.linalg.vector_norm(ball_pos_b[:, :2], dim=-1).clamp_min(1e-4)) * self.cfg.pitch_gain
        out = current.clone()
        out[visible, 0] = yaw[visible].clamp(*self.cfg.yaw_limit)
        out[visible, 1] = pitch[visible].clamp(*self.cfg.pitch_limit)
        return out

@dataclass(frozen=True)
class ArmKeyFrame:
    left: tuple[float, ...]
    right: tuple[float, ...]

ARM_KEYFRAMES = {
    "default": ArmKeyFrame((-0.0, -1.4, -0.4, -0.0), (0.0, 1.4, 0.4, 0.0)),
    "protect": ArmKeyFrame((-0.2, -0.8, -1.0, -0.2), (0.2, 0.8, 1.0, 0.2)),
    "exit": ArmKeyFrame((-0.0, -1.4, -0.4, -0.0), (0.0, 1.4, 0.4, 0.0)),
}

class ArmKeyFrameEquivalent:
    def __init__(self, keyframes: dict[str, ArmKeyFrame] | None = None):
        self.keyframes = keyframes or ARM_KEYFRAMES

    def target(self, state: str, batch: int, device: torch.device, dtype=torch.float32) -> torch.Tensor:
        frame = self.keyframes.get(state, self.keyframes["default"])
        values = torch.tensor((*frame.left, *frame.right), device=device, dtype=dtype)
        return values.repeat(batch, 1)

def ball_pos_to_head_targets(ball_pos_b: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    return HeadMotionEquivalent()(ball_pos_b, current)
