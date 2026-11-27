"""One perception stream for actor, u*, and deterministic upper-body control.

The adapter intentionally exposes only a delayed/noisy/held estimate to all
consumers. Simulator truth remains available separately for critic/reward.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class PerceptionConfig:
    delay_steps: int = 2
    noise_std: float = 0.0
    fov_yaw: float = 1.2
    max_range: float = 8.0

class BallPerceptionAdapter:
    def __init__(self, cfg: PerceptionConfig = PerceptionConfig()):
        self.cfg = cfg
        self._last = None
        self._queue = []

    def reset(self, batch: int, device: torch.device, dtype=torch.float32):
        self._last = torch.zeros(batch, 3, device=device, dtype=dtype)
        self._queue.clear()

    def update(self, ball_pos_b: torch.Tensor, ball_vel_b: torch.Tensor | None = None,
               visible: torch.Tensor | None = None, *, noise: torch.Tensor | None = None):
        if self._last is None or self._last.shape[0] != ball_pos_b.shape[0]:
            self.reset(ball_pos_b.shape[0], ball_pos_b.device, ball_pos_b.dtype)
        geometric = torch.isfinite(ball_pos_b).all(-1) & (ball_pos_b[:, 0] > 0)
        geometric &= torch.linalg.vector_norm(ball_pos_b, dim=-1) <= self.cfg.max_range
        geometric &= torch.abs(torch.atan2(ball_pos_b[:, 1], ball_pos_b[:, 0])) <= self.cfg.fov_yaw
        seen = geometric if visible is None else (geometric & visible.bool().reshape(-1))
        sample = ball_pos_b.clone()
        if noise is not None:
            sample = sample + noise
        elif self.cfg.noise_std:
            sample = sample + torch.randn_like(sample) * self.cfg.noise_std
        sample = torch.where(seen[:, None], sample, self._last)
        self._queue.append((sample, seen))
        if len(self._queue) <= self.cfg.delay_steps:
            delayed, delayed_seen = self._last, torch.zeros_like(seen)
        else:
            delayed, delayed_seen = self._queue.pop(0)
        self._last = torch.where(delayed_seen[:, None], delayed, self._last)
        velocity = torch.zeros_like(self._last) if ball_vel_b is None else ball_vel_b.clone()
        velocity = torch.where(delayed_seen[:, None], velocity, torch.zeros_like(velocity))
        return self._last.clone(), velocity, delayed_seen.float().unsqueeze(-1)
