"""任务注册：K1 停球（trapping）。

任务 ID 命名沿用上游格式 `Mjlab-<族>-<变体>-Booster-K1`：
    Mjlab-Trapping-Flat-Booster-K1

    train Mjlab-Trapping-Flat-Booster-K1 --agent.run-name s0_static
    play  Mjlab-Trapping-Flat-Booster-K1 --checkpoint-file logs/.../model_500.pt

（`train` 不用再写 `--env.scene.num-envs`：环境数、迭代数、奖励权重都来自训练参数表。）

## 训练参数表（本任务的唯一参数来源）

    <repo>/configs/k1_trapping/train_config.yaml

在**注册时**（本文件末尾）自动叠到下面这三个配置实例上，所以原生 `train` 直接生效：
命令行 > 表 > 代码默认。查看本表相对代码默认改了什么：`python -m cquick_mjlab.config_override`。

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

import sys

from mjlab.tasks.registry import register_mjlab_task

from cquick_mjlab import config_override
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


# ------------------------------------------------------------ 训练参数表叠加
# 训练参数的**唯一来源**：configs/k1_trapping/train_config.yaml（任务级，不是库级）。
# 在这里叠上去 ⇒ 原生 `train Mjlab-Trapping-Flat-Booster-K1 …` 直接生效，不需要别的入口；
# 命令行仍可覆盖，因为 mjlab 把 `TrainConfig.from_task()` 返回的这三个实例当作 tyro 的默认值。
CONFIG_NAME = "k1_trapping"
_ENV_CFG = make_trapping_env_cfg()
_PLAY_CFG = make_trapping_env_cfg(play=True)
_RL_CFG = trapping_ppo_runner_cfg()

_TABLE_CHANGES = config_override.apply_training_table(
  _ENV_CFG, _RL_CFG, _PLAY_CFG, name=CONFIG_NAME
)
if _TABLE_CHANGES:
  _info = config_override.LAST_APPLIED or {}
  _desc = config_override.describe(_ENV_CFG, _RL_CFG)
  _real = sum(1 for c in _TABLE_CHANGES if not c.is_noop)
  print(  # 走 stderr：别污染 `check_task.py` / `deploy` 这类读 stdout 的输出
    f"[cquick] 训练参数表 configs/{CONFIG_NAME}/{config_override.TABLE_NAME}"
    f"（{_info.get('stage') or '未写 _stage'}）→ 覆盖 {_real} 项"
    f" | {_desc['奖励项']} | num_envs={_desc['num_envs']}"
    f" | episode={_desc['episode_length_s']}s | iters={_desc['max_iterations']}",
    file=sys.stderr,
  )

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=_ENV_CFG,
  play_env_cfg=_PLAY_CFG,
  rl_cfg=_RL_CFG,
  runner_cls=make_trapping_runner,
)

__all__ = ["TASK_ID", "make_trapping_runner"]