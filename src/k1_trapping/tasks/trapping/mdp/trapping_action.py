"""Final 12-D trapping action: twelve leg joint targets only.

The K1 articulation remains the full 22-DoF model. This term writes leg targets
from the policy and writes head/arm targets from deterministic controllers on
every physics substep, so omitted joints are not omitted from the dynamics.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from .controllers import HeadMotionEquivalent, ArmKeyFrameEquivalent

from ..contract import LEG_JOINTS, HEAD_JOINTS, ARM_JOINTS

@dataclass(kw_only=True)
class TrappingActionCfg(ActionTermCfg):
    leg_scale: dict[str, float]
    ball_entity_name: str = "ball"
    head_entity_name: str = "robot"
    def build(self, env):
        return TrappingAction(self, env)

class TrappingAction(JointPositionAction):
    def __init__(self, cfg: TrappingActionCfg, env):
        ActionTerm.__init__(self, cfg, env)
        self._joint_ids, self._joint_names = self._entity.find_joints(LEG_JOINTS, preserve_order=True)
        if tuple(self._joint_names) != LEG_JOINTS:
            raise ValueError(f"K1 leg order mismatch: {self._joint_names}")
        self._all_ids, self._all_names = self._entity.find_joints(".*", preserve_order=True)
        self._head_ids, _ = self._entity.find_joints(HEAD_JOINTS, preserve_order=True)
        self._arm_ids, _ = self._entity.find_joints(ARM_JOINTS, preserve_order=True)
        self._raw_actions = torch.zeros(self.num_envs, 12, device=self.device)
        self._leg_scale = torch.tensor([cfg.leg_scale[n] for n in LEG_JOINTS], device=self.device)
        self._scale = torch.zeros(self.num_envs, len(self._all_ids), device=self.device)
        self._scale[:, torch.tensor(self._joint_ids, device=self.device)] = self._leg_scale
        self._targets = self._entity.data.default_joint_pos[:, self._joint_ids].clone()
        self.head_controller = HeadMotionEquivalent()
        self.arm_controller = ArmKeyFrameEquivalent()

    @property
    def action_dim(self): return 12
    @property
    def raw_action(self): return self._raw_actions
    @property
    def target_names(self): return list(self._joint_names)

    def process_actions(self, actions):
        if actions.shape[-1] != 12: raise ValueError(f"expected 12 actions, got {actions.shape[-1]}")
        # The policy interface is explicitly normalized; never let an exporter or
        # a malformed caller bypass the safety range.
        self._raw_actions[:] = actions.clamp(-1.0, 1.0)
        self._saturation_rate = (actions.abs() > 1.0).float().mean()
        default = self._entity.data.default_joint_pos[:, self._joint_ids]
        self._targets = default + self._raw_actions * self._leg_scale
        self._targets = torch.maximum(torch.minimum(self._targets, self._entity.data.joint_pos_limits[:, self._joint_ids, 1]), self._entity.data.joint_pos_limits[:, self._joint_ids, 0])

    def _deterministic_upper_body(self):
        target = self._entity.data.default_joint_pos.clone()
        ball = self._env.scene[self.cfg.ball_entity_name]
        robot = self._entity
        rel = ball.data.root_link_pos_w - robot.data.root_link_pos_w
        ball_b = quat_apply_inverse(robot.data.root_link_quat_w, rel)
        current_head = target[:, self._head_ids]
        target[:, self._head_ids] = self.head_controller(ball_b, current_head)
        near = torch.linalg.vector_norm(ball_b[:, :2], dim=-1) < 0.75
        arm = self.arm_controller.target("protect", self.num_envs, self.device, target.dtype)
        default_arm = self.arm_controller.target("default", self.num_envs, self.device, target.dtype)
        arm_target = torch.where(near[:, None], arm, default_arm)
        target[:, self._arm_ids] = arm_target
        return target

    def apply_actions(self):
        target = self._deterministic_upper_body()
        target[:, self._joint_ids] = self._targets
        self._entity.set_joint_position_target(target, joint_ids=self._all_ids)

    def reset(self, env_ids=None):
        if env_ids is None: env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
