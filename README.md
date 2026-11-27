# cquick_mjlab：CQuick 战队 mjlab 训练库（K1）

战队自己的训练库。**一个任务 = `tasks/` 下的一个子包**，新增任务只加目录、不动库本身。
当前只有一个任务：`tasks/trapping/`（大创「泊球」停球），注册名 `Mjlab-Trapping-Flat-Booster-K1`。

本目录是**训练/部署代码的唯一真相源**（WSL `~/cquick_mjlab`）。D 盘 `D:\K1机器人项目\机器人大创\` 只放方案、实验记录与上游只读快照；课题规格以 `01-立项\立项技术方案与设计\立项任务书-泊球.md` 与附件为准。

## 库结构约定

```text
cquick_mjlab/
├── src/cquick_mjlab/
│   ├── __init__.py               库身份与目录约定
│   ├── config/                   跨任务共享的标定（ball_calib.py：球物性）
│   ├── deploy/                   部署侧：obs_builder / ONNX+metadata 导出与校验（待建）
│   ├── eval/                     指标与评测脚本（待建）
│   └── tasks/
│       ├── __init__.py           import_packages 递归导入 ⇒ 任务在 import 时自动注册
│       ├── trapping/             ★ 停球（唯一已实现任务）
│       │   ├── contract.py       关节契约（12 腿 / 2 头 / 8 臂）—— 部署侧唯一真相
│       │   ├── deployment_contract.py  22 槽 metadata + ONNX 标注/校验
│       │   ├── config/k1/        任务 × 机型变体：env_cfgs.py（接线总表）+ rl_cfg.py（PPO）
│       │   └── mdp/              u_star | observations | rewards | events
│       │                         trapping_action | controllers | state_machine | perception
│       └── dribble/              带球（占位，未实现）
├── tests/test_contracts.py       无仿真纯 Python 契约自检（7 项）
├── scripts/{env.sh,check_task.py,setup.sh}
├── third_party/{mjlab,booster_mjlab}   只读，`git diff` 必须为空
├── logs/rsl_rl/<experiment_name>/      训练日志与 checkpoint
├── weights/                            选定权重（训练后手动归档）
└── wandb/                              离线 run 目录
```

规则：`tasks/<task>/config/<robot>/` 才是「任务 × 机型」的落点（例：`trapping/config/k1/`），
以后有 T1 或其他机型就加 `trapping/config/t1/`，同一个任务的 `mdp/` 共用。

## 加一个新任务（三步）

1. 建 `src/cquick_mjlab/tasks/<task>/`：`__init__.py` 里调 `register_mjlab_task(task_id=..., env_cfg=..., play_env_cfg=..., rl_cfg=..., runner_cls=...)`（照抄 `tasks/trapping/config/k1/__init__.py`）。
2. `env_cfgs.py` 从 `booster_mjlab.tasks.velocity...` 继承基线，再改动作/观测/奖励/事件（照抄 `tasks/trapping/config/k1/env_cfgs.py`，里面每个改动都标了判据）。
3. 跑 `list_envs | grep <你的任务>`，出现即注册成功；再按下面「三道检查」验一遍。

不需要改 `pyproject.toml`：entry point 只指向 `cquick_mjlab.tasks`，`import_packages` 会把新子包自动导进来。

## 环境

```bash
cd ~/cquick_mjlab
source scripts/env.sh          # 固定 LD_LIBRARY_PATH + PATH 指向 .venv
```

`.venv` 是 uv 建的 Python 3.13 独立环境（**不复用** WSL conda `ml`：py3.10 + torch 版本与 mjlab 栈三处硬冲突）。
重装/迁移见 `scripts/setup.sh`（幂等）；两个上游装成 editable + `--no-deps`，因为它们的 pyproject 把依赖写死到 github.com 与 pypi.nvidia.com。

## trapping 任务：已实现的接口

| 接口 | 当前值 | 判据 |
|---|---:|---|
| 策略动作 | **12 维** | 双腿 12 个关节位置目标；不输出步频 |
| 物理模型 | 22 DoF | 头、臂仍在 MJCF 动力学内 |
| actor 观测 | 当前实现 **64 维** | 运行时自检；最终维度尚未由方案锁定 |
| critic 观测 | 89 维 | 含仿真特权量，不部署 |
| 控制频率 | 50 Hz 策略 / 500 Hz 物理 | 0.005 s × decimation 4 |
| 导出 | ONNX **64→12** | `deploy/` 落地时要再 smoke 一次 |

当前 64 维逐项：`base_ang_vel(3) + projected_gravity(3) + leg_q(12) + leg_dq(12) + last_action(12) + u*(5) + ball_pos_b(3) + ball_vel_b(3) + upper_body_q(10) + ball_visible(1)`。

`rl_cfg.py` 里的 `experiment_name` 保持 `k1_trapping`（= `logs/rsl_rl/k1_trapping/`），改它会断掉已有 checkpoint 的续训路径。

## 一次完整工作流

```bash
cd ~/cquick_mjlab
source scripts/env.sh
list_envs | grep Mjlab-Trapping
python scripts/check_task.py --num-envs 8 --steps 30
WANDB_MODE=offline train Mjlab-Trapping-Flat-Booster-K1 --env.scene.num-envs 256 --agent.max-iterations 1000 --agent.run-name stage0
```

训练成功判据：退出码 0；日志出现 `Learning iteration`；生成 `model_*.pt` 和同目录 `.onnx`。8 GB 显存从 256 或 512 envs 开始，确认显存后再上 1024。

回放：

```bash
play Mjlab-Trapping-Flat-Booster-K1 --agent trained --checkpoint-file logs/rsl_rl/k1_trapping/<run>/model_1000.pt --num-envs 1 --video True --video-length 200
```

`play --video True` 不自动退出，录完后用 `timeout 90 ...` 包住；返回 124 且 mp4 已生成是正常行为。

曲线：`tensorboard --logdir logs/rsl_rl --port 6006`。
看趋势：残余球速、脚速跟踪误差、成功率、摔倒/非法接触率；不能只看 reward 终值。

## 改完必跑的三道检查

```bash
python tests/test_contracts.py
python scripts/check_task.py --num-envs 8 --steps 30
WANDB_MODE=offline train Mjlab-Trapping-Flat-Booster-K1 --env.scene.num-envs 8 --agent.max-iterations 2 --agent.run-name contract_smoke
```

当前环境没有安装 `pytest`，契约测试提供了可直接执行的 runner；不要把「pytest 未安装」误报成代码失败。

## trapping 代码如何对应立项计划

1. **F1 契约**：`trapping_action.py` 用名字锁定 12 个腿关节；`check_task.py` 断言动作 12、当前 actor 64。
2. **F2 头臂控制**：头部按机体系球位算 yaw/pitch，球丢失保持当前目标；手臂按 `default/protect/exit` 选关键帧。它们不占 policy action，但头臂关节仍由同一个 22 维位置目标写入。
3. **F3/F4 停球环境**：球实体、球脚接触、延迟/噪声、u*(t)、reset 来球、球物性随机化；不把步频作为策略输出。
4. **F5 奖励**：7 项停球奖励，踢球/速度指令奖励已清；权重按 mjlab 每秒口径 ×50 换算。
5. **F7 导出**：自定义动作继承 `JointPositionAction` 的类型契约并提供 22 槽 metadata，`deployment_contract.annotate_onnx()` 把框架的 22 关节 metadata 改写成 12 维部署契约。

## 重要边界

- `third_party/mjlab` 与 `third_party/booster_mjlab` 不改；本包通过 editable import 与兼容层接入。
- actor 只放可由本体/视觉估计的量；critic 的特权输入不用于部署。
- 只完成仿真训练链；B-Human `TrappingEngine`/SimRobot/真机尚未改动，必须在仿真契约稳定后单独实施和测试。
- 新策略不上真机裸跑：吊架、软垫、第二人持急停、分级放行仍是硬门槛。