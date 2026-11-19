"""k1_trapping: Booster K1 停球（trapping）任务包。

目录约定：
    tasks/trapping/     任务注册 + env_cfg + mdp/(u_star|obs|rewards|events|curriculums)
    config/             参数与标定结果（ball_calib.py）
    deploy/             部署侧：obs_builder / PolicyBin（P5 再建）
    eval/               指标与评测脚本（P5 再建）

本包通过 pyproject 的 ``[project.entry-points."mjlab.tasks"]`` 挂到 mjlab 上，
所以 ``list_envs`` 能看见 ``Mjlab-Trapping-Flat-Booster-K1``。
"""

__version__ = "0.2.0"
