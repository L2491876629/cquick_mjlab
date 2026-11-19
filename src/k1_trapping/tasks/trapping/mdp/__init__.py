"""停球任务的 MDP 项。

分三处放，因为职责不同：
    u_star.py       命令项（有状态：每个 episode 一条速度剖面）
    observations.py 观测函数（无状态，机体系球位姿）
    rewards.py      7 项停球奖励 + 3 个接触窗口门控包装
    events.py       reset_ball（极坐标来球）
"""

from . import events as events
from . import observations as observations
from . import rewards as rewards
from . import u_star as u_star
