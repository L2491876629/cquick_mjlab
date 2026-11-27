"""Single source of truth for the deployable K1 trapping contract."""
from __future__ import annotations
from dataclasses import dataclass

LEG_JOINTS = (
    "Left_Hip_Yaw", "Left_Hip_Roll", "Left_Hip_Pitch", "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
    "Right_Hip_Yaw", "Right_Hip_Roll", "Right_Hip_Pitch", "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll",
)
HEAD_JOINTS = ("Head_Yaw", "Head_Pitch")
ARM_JOINTS = (
    "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
    "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
)
ACTION_DIM = len(LEG_JOINTS)
EXCLUDED_JOINTS = HEAD_JOINTS + ARM_JOINTS

@dataclass(frozen=True)
class Contract:
    action_names: tuple[str, ...] = LEG_JOINTS
    excluded_joint_names: tuple[str, ...] = EXCLUDED_JOINTS
    actor_obs_dim: int = 64  # provisional; the plan requires endpoint verification

    def validate(self) -> None:
        assert len(self.action_names) == 12
        assert len(set(self.action_names)) == 12
        assert not set(self.action_names) & set(self.excluded_joint_names)

CONTRACT = Contract()
CONTRACT.validate()
