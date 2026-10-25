"""k1_dribble: Booster K1 带球任务（mjlab 任务包）。

目录约定：
    tasks/dribble/     任务注册 + env_cfg + mdp/(obs|rewards|commands|events|terminations)
    config/            参数与标定结果（ball_calib.py）
    deploy/            部署侧：PolicyBin / obs_builder / expand_obs（网络手术）
    eval/              指标与评测脚本
"""
