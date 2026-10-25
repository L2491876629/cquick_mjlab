"""球的物理参数标定结果（P3 阶段填写）。

标定方法见 `01-调研与可行性/01-物理参数标定必要性（回答疑问）.md` §2：
    C_r = 板子高度 h / 球滚停距离 d        （推导：mgh = C_r·m·g·d）

上游默认值（booster_mjlab/environment/ball/ball_constants.py）：
    BALL_SIZE_5_RADIUS = 0.11 m ; BALL_SIZE_5_MASS = 0.430 kg
    BALL_ROLLING_RESISTANCE = 0.060        ← 草皮量级，室内硬地会比它小很多
    BALL_SLIDING_FRICTION = 0.50 ; BALL_TORSIONAL_FRICTION = 0.002
    DR: sliding 0.40-0.60 / torsional 0.001-0.004 / rolling 0.046-0.070 / mass x0.94-1.07

不改上游：这里定义我们自己的值，在任务 cfg 里构造球之后覆盖 geom 属性。
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 待填（P3）
# ---------------------------------------------------------------------------

#: HSL 2026 Middle 组允许 FIFA 3 号或 4 号（规则 Table 4），赛前由 TC/OC 公布。
#: 3 号 r=0.0941 m / m=0.310 kg；4 号 r=0.1032 m / m=0.370 kg。
BALL_SIZE: int = 4  # TODO: 问队里确认；不确定就把 3/4 都做成随机化

#: 实测滚动阻力（无量纲 C_r = |a|/g）。填法：h=0.10 m 的板子，球滚停距离 d(m) → C_r = 0.10/d
BALL_ROLLING_RESISTANCE: float | None = None  # TODO: P3 填，例如 0.10/5.0 = 0.02

#: DR 区间（绝对值，不是倍数）。建议 = 实测值 × (0.8, 1.2)
BALL_ROLLING_DR_RANGE: tuple[float, float] | None = None  # TODO

#: 球-脚滑动摩擦粗测值（斜面法 μ≈tanθ）。上游 0.50
BALL_SLIDING_FRICTION: float | None = None  # TODO: 可选，实测 0.5 附近就不用填

# ---------------------------------------------------------------------------
# 由上面派生（不要手改）
# ---------------------------------------------------------------------------

#: MuJoCo 的第三个 geom 摩擦分量单位是**长度**，上游换算见
#: ball_constants.get_rolling_friction:  (1 + 2/3) * C_r * radius
BALL_INERTIA_RATIO: float = 2.0 / 3.0  # 薄壳球（足球是空的，不是实心 2/5）


def rolling_friction_coef(c_r: float, radius: float) -> float:
    """MuJoCo geom_friction 的滚阻分量（单位 m）。"""
    return (1.0 + BALL_INERTIA_RATIO) * c_r * radius


def is_ready() -> bool:
    """P3 是否已标定完毕（P4 训练前的闸门）。"""
    return BALL_ROLLING_RESISTANCE is not None and BALL_ROLLING_DR_RANGE is not None


if __name__ == "__main__":
    print(f"BALL_SIZE = {BALL_SIZE}  ready = {is_ready()}")
    if BALL_ROLLING_RESISTANCE is not None:
        r = 0.11 * (0.8551 if BALL_SIZE == 3 else 0.9384 if BALL_SIZE == 4 else 1.0)
        print(f"rolling_friction_coef = {rolling_friction_coef(BALL_ROLLING_RESISTANCE, r):.5f} m")