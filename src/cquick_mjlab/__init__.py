"""cquick_mjlab: CQuick 战队基于 mjlab 的训练库（当前平台 K1）。

一个任务 = ``tasks/`` 下的一个子包；新增任务只加目录，不改库本身。

## 目录约定

    tasks/<task>/                 任务本体（注册、env_cfg、观测/奖励/命令项）
      <task>/config/<robot>/      任务 × 机型变体（env_cfgs.py + rl_cfg.py）
      <task>/contract.py          该任务的部署契约数值（关节、动作 scale、默认站姿）
      <task>/deployment_contract.py  把契约填成 ExportMetadata
    deploy/                       部署侧机制（与任务无关）：metadata / onnx / obs 拼装 / 推理
    eval/                         评测（与任务无关）：跑 episode、算指标、出 json/csv
    runinfo.py                    一次训练的参数快照（写进 run 目录 params/summary.json）
    runner.py                     库级 PPO runner（挂参数快照 + ONNX 契约标注）
    config_override.py            训练参数表加载器（命令行 > 表 > 代码默认）
    config/                       跨任务共享**代码**标定（ball_calib.py：球物性）

## 训练参数表（注意别和包内 config/ 混淆）

    <repo>/configs/<任务名>/train_config.yaml     ← **数据**：该任务的训练参数唯一来源
    <repo>/src/cquick_mjlab/config/               ← **代码**：跨任务共享标定

每个任务一张表，在任务注册时自动叠加（`train` 直接读，无需额外入口）。
停球这张是 `configs/k1_trapping/train_config.yaml`；查看改动用
`python -m cquick_mjlab.config_override`。

## 三条命令

    bash scripts/quickstart.sh                     # 环境 + 任务 + 契约，全绿再训练
    train Mjlab-Trapping-Flat-Booster-K1 --env.scene.num-envs 256 --agent.max-iterations 1000
    python -m cquick_mjlab.eval rollout --task Mjlab-Trapping-Flat-Booster-K1 --onnx <run>.onnx

本包通过 ``[project.entry-points."mjlab.tasks"]`` 挂到 mjlab 上，
``list_envs`` 能看到这里注册的每个任务（当前：``Mjlab-Trapping-Flat-Booster-K1``）。
"""

__version__ = "0.3.2"