"""任务注册：K1 停球（trapping）。

任务 ID 命名沿用上游格式 `Mjlab-<族>-<变体>-Booster-K1`：
    Mjlab-Trapping-Flat-Booster-K1

    train Mjlab-Trapping-Flat-Booster-K1 --env.scene.num-envs 256
    play  Mjlab-Trapping-Flat-Booster-K1 --checkpoint-file logs/.../model_500.pt
"""

from __future__ import annotations

from booster_mjlab.rl.runner import BoosterOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import make_trapping_env_cfg
from .rl_cfg import k1_trapping_ppo_runner_cfg

TASK_ID = "Mjlab-Trapping-Flat-Booster-K1"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=make_trapping_env_cfg(),
  play_env_cfg=make_trapping_env_cfg(play=True),
  rl_cfg=k1_trapping_ppo_runner_cfg(),
  runner_cls=BoosterOnPolicyRunner,
)

__all__ = ["TASK_ID"]
