"""cquick_mjlab: CQuick 战队基于 mjlab 的训练库（K1 平台）。

一个任务 = ``tasks/`` 下的一个子包；新增任务只在这里加目录，不改库本身。

目录约定：
    tasks/<task>/                  任务注册（register_mjlab_task）+ env_cfg + mdp/
      trapping/config/k1/          停球 · K1 变体（第一份实现，大创用）
      trapping/mdp/                u_star | obs | rewards | events | action | 头臂控制器
      dribble/                     带球（占位，未实现）
    config/                        跨任务共享的标定与参数（ball_calib.py）
    deploy/                        部署侧：obs_builder / ONNX+metadata 导出与校验
    eval/                          指标与评测脚本

本包通过 pyproject 的 ``[project.entry-points."mjlab.tasks"]`` 挂到 mjlab 上，
所以 ``list_envs`` 能看见这里注册的每个任务（当前：``Mjlab-Trapping-Flat-Booster-K1``）。
"""

__version__ = "0.3.0"