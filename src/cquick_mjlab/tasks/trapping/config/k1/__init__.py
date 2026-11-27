"""任务注册：K1 停球（trapping）。

任务 ID 命名沿用上游格式 `Mjlab-<族>-<变体>-Booster-K1`：
    Mjlab-Trapping-Flat-Booster-K1

    train Mjlab-Trapping-Flat-Booster-K1 --env.scene.num-envs 256
    play  Mjlab-Trapping-Flat-Booster-K1 --checkpoint-file logs/.../model_500.pt

## 为什么 runner 用「工厂函数」而不是直接给类

mjlab 启动时会遍历 ``mjlab.tasks`` entry point 并**立刻 import** 我们的 ``tasks`` 包。
如果在模块顶部 ``from cquick_mjlab.runner import ...``，就会在 mjlab/booster_mjlab
自己还没 import 完的时候插进去，形成 entry-point 导入环
（``cquick_mjlab.runner → booster_mjlab.rl.runner → booster_mjlab.rl.config`` 半初始化）。

所以这里给 ``register_mjlab_task`` 一个**函数**：mjlab 只把它当可调用对象用
（``runner_cls(env, cfg, log_dir, device)``），真正 import 推迟到调用那一刻，
那时所有包都已就绪。
"""

from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task

from cquick_mjlab.tasks.trapping.deployment_contract import METADATA

from .env_cfgs import make_trapping_env_cfg
from .rl_cfg import trapping_ppo_runner_cfg

TASK_ID = "Mjlab-Trapping-Flat-Booster-K1"


def make_trapping_runner(env, train_cfg, log_dir: str | None = None, device: str = "cpu", **_kw):
  """延迟构造 runner（顺带绑定任务身份：参数快照 + ONNX 契约标注）。"""
  from cquick_mjlab.runner import CQuickOnPolicyRunner

  class TrappingRunner(CQuickOnPolicyRunner):
    task_id = TASK_ID
    metadata = METADATA

  return TrappingRunner(env, train_cfg, log_dir, device, **_kw)


register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=make_trapping_env_cfg(),
  play_env_cfg=make_trapping_env_cfg(play=True),
  rl_cfg=trapping_ppo_runner_cfg(),
  runner_cls=make_trapping_runner,
)

__all__ = ["TASK_ID", "make_trapping_runner"]