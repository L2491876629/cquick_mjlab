"""Deterministic trapping phase machine used by simulation/deployment adapters."""
from __future__ import annotations
from enum import Enum

class TrappingState(str, Enum):
    PREPARE = "PREPARE"
    MATCH = "MATCH"
    BRAKE = "BRAKE"
    HOLD = "HOLD"
    EXIT = "EXIT"
    ABORT = "ABORT"
    SAFETY = "SAFETY"

class TrappingStateMachine:
    def __init__(self, settle_steps: int = 75):
        self.state = TrappingState.PREPARE
        self.settle_steps = settle_steps
        self._settled = 0

    def reset(self):
        self.state = TrappingState.PREPARE
        self._settled = 0

    def step(self, *, ball_visible: bool, contact: bool, speed: float,
             distance: float, fallen: bool = False, emergency: bool = False,
             exit_requested: bool = False) -> TrappingState:
        if emergency:
            self.state = TrappingState.SAFETY
            return self.state
        if fallen:
            self.state = TrappingState.ABORT
            return self.state
        if exit_requested:
            self.state = TrappingState.EXIT
            return self.state
        if self.state in (TrappingState.ABORT, TrappingState.SAFETY, TrappingState.EXIT):
            return self.state
        if not ball_visible:
            self._settled = 0
            if self.state in (TrappingState.MATCH, TrappingState.BRAKE):
                self.state = TrappingState.PREPARE
            return self.state
        if self.state == TrappingState.PREPARE:
            self.state = TrappingState.MATCH
        elif self.state == TrappingState.MATCH and contact:
            self.state = TrappingState.BRAKE
        elif self.state == TrappingState.BRAKE:
            if speed < 0.15 and distance < 0.6:
                self._settled += 1
                if self._settled >= self.settle_steps:
                    self.state = TrappingState.HOLD
            else:
                self._settled = 0
        return self.state

    @property
    def success(self) -> bool:
        return self.state == TrappingState.HOLD and self._settled >= self.settle_steps
