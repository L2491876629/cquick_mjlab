"""K1 平台事实：关节名、动作比例、默认站姿 —— 部署契约的唯一来源。

## 为什么放在任务目录里

这些确实是**机器人级**事实，不是停球专属。现在只有一个任务，就先放在用它的地方：
一个空的分层比一份重复更贵。**升级触发条件**（满足就整体搬到
`src/cquick_mjlab/robots/k1/`，任务侧只许 `from cquick_mjlab.robots.k1 import ...`）：

1. 第二个任务（dribble 等）需要同一份关节名 / 动作比例；
2. 或者出现第二台机器人，需要按机型分目录。

在此之前不要提前分层。

## 什么东西不属于这里

`mdp/controllers.py` 的头/臂控制器**不是**平台事实，而是 B-Human 语义的仿真等价件
（`HeadMotionModel` / `ArmKeyFrameEngine` 的对齐模块）。一旦改成 22 维动作输出，
那一整块可以直接摘掉，而本文件仍然有效。

## 数值来源（改之前先看上游）

- 关节名与顺序：`booster_mjlab/robots/booster_k1/k1_constants.py` 的 `K1_ARTICULATION`
  与 MJCF joint 顺序一致；K1 共 22 DoF = 12 腿 + 2 头 + 8 臂。
- `LEG_ACTION_SCALE`：上游 `K1_ACTION_SCALE` 的 5 条正则规则按腿关节展开
  （Knee 0.35 / Hip_Yaw 0.1196875 / Ankle 0.1915 / Hip_Pitch 0.2125 / Hip_Roll 0.2375）。
- `DEFAULT_LEG_JOINT_POS`：上游 `HOME_KEYFRAME.joint_pos` 的腿部取值。

**一致性由 `tests/test_registry.py` 强制**：上游改了默认站姿或比例，测试会红，
不需要人肉记。`env_cfgs.py` 与 `deployment_contract.py` 都从这里取，不再各写一份。
"""

from __future__ import annotations

from dataclasses import dataclass

#: 12 个腿关节，顺序 = 策略动作顺序 = ONNX 输出顺序 = 真机写入顺序。不许改序。
LEG_JOINTS: tuple[str, ...] = (
  "Left_Hip_Yaw", "Left_Hip_Roll", "Left_Hip_Pitch", "Left_Knee_Pitch",
  "Left_Ankle_Pitch", "Left_Ankle_Roll",
  "Right_Hip_Yaw", "Right_Hip_Roll", "Right_Hip_Pitch", "Right_Knee_Pitch",
  "Right_Ankle_Pitch", "Right_Ankle_Roll",
)
HEAD_JOINTS: tuple[str, ...] = ("Head_Yaw", "Head_Pitch")
ARM_JOINTS: tuple[str, ...] = (
  "Left_Shoulder_Pitch", "Left_Shoulder_Roll", "Left_Elbow_Pitch", "Left_Elbow_Yaw",
  "Right_Shoulder_Pitch", "Right_Shoulder_Roll", "Right_Elbow_Pitch", "Right_Elbow_Yaw",
)

ACTION_DIM: int = len(LEG_JOINTS)
EXCLUDED_JOINTS: tuple[str, ...] = HEAD_JOINTS + ARM_JOINTS

#: raw action ∈ [-1, 1] 的物理量纲：目标角 = default + raw × scale（单位 rad）。
LEG_ACTION_SCALE: dict[str, float] = {
  "Left_Hip_Yaw": 0.1196875,
  "Left_Hip_Roll": 0.2375,
  "Left_Hip_Pitch": 0.2125,
  "Left_Knee_Pitch": 0.35,
  "Left_Ankle_Pitch": 0.1915,
  "Left_Ankle_Roll": 0.1915,
  "Right_Hip_Yaw": 0.1196875,
  "Right_Hip_Roll": 0.2375,
  "Right_Hip_Pitch": 0.2125,
  "Right_Knee_Pitch": 0.35,
  "Right_Ankle_Pitch": 0.1915,
  "Right_Ankle_Roll": 0.1915,
}

#: 默认站姿（= 上游 HOME_KEYFRAME 的腿部），顺序同 LEG_JOINTS。
DEFAULT_LEG_JOINT_POS: tuple[float, ...] = (
  0.0, 0.0, -0.4, 0.8, -0.4, 0.0,
  0.0, 0.0, -0.4, 0.8, -0.4, 0.0,
)

#: 按 LEG_JOINTS 顺序排好的 scale（导出 metadata 用，避免再手抄一份）。
LEG_ACTION_SCALE_ORDERED: tuple[float, ...] = tuple(LEG_ACTION_SCALE[n] for n in LEG_JOINTS)


@dataclass(frozen=True)
class Contract:
  """部署侧契约的机器可读形式。"""

  action_names: tuple[str, ...] = LEG_JOINTS
  excluded_joint_names: tuple[str, ...] = EXCLUDED_JOINTS
  action_scale: tuple[float, ...] = LEG_ACTION_SCALE_ORDERED
  default_joint_pos: tuple[float, ...] = DEFAULT_LEG_JOINT_POS

  def validate(self) -> None:
    assert len(self.action_names) == ACTION_DIM, f"动作维数必须是 {ACTION_DIM}"
    assert len(set(self.action_names)) == ACTION_DIM, "动作关节有重复"
    assert not set(self.action_names) & set(self.excluded_joint_names), "动作关节与被排除关节重叠"
    assert len(self.action_scale) == ACTION_DIM, "动作 scale 数量与动作维数不一致"
    assert all(abs(s) > 1e-9 for s in self.action_scale), "动作 scale 出现 0（会让该关节完全不可控）"
    assert len(self.default_joint_pos) == ACTION_DIM, "默认站姿数量与动作维数不一致"


CONTRACT = Contract()
CONTRACT.validate()