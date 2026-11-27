import math
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cquick_mjlab.tasks.trapping.mdp.head_controller import HeadMotionEquivalent
from cquick_mjlab.tasks.trapping.mdp.arm_controller import ArmKeyFrameEquivalent
from cquick_mjlab.tasks.trapping.mdp.perception import BallPerceptionAdapter, PerceptionConfig
from cquick_mjlab.tasks.trapping.mdp.state_machine import TrappingState, TrappingStateMachine
from cquick_mjlab.tasks.trapping.deployment_contract import METADATA, metadata_dict
from cquick_mjlab.tasks.trapping.contract import LEG_JOINTS, ARM_JOINTS, HEAD_JOINTS

def test_joint_contract():
    assert len(LEG_JOINTS) == 12
    assert len(ARM_JOINTS) == 8
    assert len(HEAD_JOINTS) == 2

def test_head_tracking_and_hold_are_deterministic():
    c = HeadMotionEquivalent()
    cur = torch.zeros(2, 2)
    p = torch.tensor([[1.0, 1.0, 0.0], [float("nan"), 0.0, 0.0]])
    out = c(p, cur)
    assert torch.isclose(out[0, 0], torch.tensor(math.pi / 4), atol=1e-6)
    assert torch.equal(out[1], cur[1])

def test_arm_keyframes_are_deterministic():
    c = ArmKeyFrameEquivalent()
    a = c.target("protect", 3, torch.device("cpu"))
    b = c.target("protect", 3, torch.device("cpu"))
    assert a.shape == (3, 8)
    assert torch.equal(a, b)

def test_metadata_contract():
    d = metadata_dict()
    METADATA.validate()
    assert d["action_dim"] == 12
    assert d["action_names"] == list(LEG_JOINTS)
    assert d["observation_dim"] == 64
    assert len(d["excluded_joint_names"]) == 10

def test_perception_delay_hold_and_fov():
    p = BallPerceptionAdapter(PerceptionConfig(delay_steps=1, fov_yaw=0.5))
    pos = torch.tensor([[1.0, 0.0, 0.1]])
    vel = torch.tensor([[1.0, 0.0, 0.0]])
    p0, _, v0 = p.update(pos, vel)
    assert torch.equal(v0, torch.zeros_like(v0))
    p1, _, v1 = p.update(pos, vel)
    assert torch.equal(v1, torch.ones_like(v1))
    lost, _, lost_v = p.update(torch.tensor([[1.0, 2.0, 0.1]]), vel)
    assert torch.equal(lost, p1)
    assert torch.equal(lost_v, torch.ones_like(lost_v))
    held, _, held_v = p.update(torch.tensor([[1.0, 2.0, 0.1]]), vel)
    assert torch.equal(held, p1)
    assert torch.equal(held_v, torch.zeros_like(held_v))

def test_state_machine_requires_continuous_settle():
    sm = TrappingStateMachine(settle_steps=3)
    assert sm.step(ball_visible=True, contact=False, speed=1.0, distance=1.0) == TrappingState.MATCH
    assert sm.step(ball_visible=True, contact=True, speed=1.0, distance=0.2) == TrappingState.BRAKE
    assert sm.step(ball_visible=True, contact=True, speed=0.1, distance=0.2) == TrappingState.BRAKE
    assert sm.step(ball_visible=True, contact=True, speed=0.2, distance=0.2) == TrappingState.BRAKE
    assert not sm.success
    sm.step(ball_visible=True, contact=True, speed=0.1, distance=0.2)
    sm.step(ball_visible=True, contact=True, speed=0.1, distance=0.2)
    assert sm.step(ball_visible=True, contact=True, speed=0.1, distance=0.2) == TrappingState.HOLD
    assert sm.success

def test_state_machine_safety_preempts():
    sm = TrappingStateMachine()
    assert sm.step(ball_visible=True, contact=False, speed=0, distance=1, emergency=True) == TrappingState.SAFETY

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")

