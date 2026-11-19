# k1_trapping —— K1 停球（trapping）策略训练工作空间

**这是唯一真相源。** 代码只在这里改；D 盘 `K1机器人项目\` 只放文档与上游阅读快照，
Windows 侧用 VSCode Remote-WSL 打开本目录。

> 本目录前身是 `~/k1_dribble`（带球任务，未做实质工作），2026-11-19 改名为停球。
> 任务设计依据：`D:\K1机器人项目\机器人大创\01-立项\立项技术方案与设计\立项书-泊球.md`
> 与 `附件3-奖励清单.md`。

## 一分钟状态

| 项 | 状态 |
|---|---|
| 任务注册 | ✅ `Mjlab-Trapping-Flat-Booster-K1`（`list_envs` 可见，总任务数 42） |
| 环境构建 | ✅ 机器人 + FIFA 4 号球 + 球-脚接触传感器 |
| u*(t) 生成器 | ✅ 作为 command term 实现，5 维进 obs，带感知延迟 |
| 训练跑通 | ✅ 256 envs × 20 迭代 ≈ 0.95 s/迭代，无 NaN，checkpoint + ONNX 落盘 |
| 自检脚本 | ✅ `scripts/check_task.py`（奖励表/观测维/机制探针三道断言） |
| 学出停球 | ❌ 未开始（奖励权重需按附件3 §6 的顺序逐项开） |

## 常用命令

```bash
cd ~/k1_trapping && source scripts/env.sh     # LD_LIBRARY_PATH + .venv/bin 进 PATH

list_envs | grep Trap                          # 确认任务在册
python scripts/check_task.py --num-envs 8      # 三道自检（改奖励/观测后必跑）

train Mjlab-Trapping-Flat-Booster-K1 \
  --env.scene.num-envs 256 \
  --agent.max-iterations 1000 \
  --agent.run-name s1_stage0

play Mjlab-Trapping-Flat-Booster-K1 \
  --checkpoint-file logs/rsl_rl/k1_trapping/<时间戳>/model_500.pt

tensorboard --logdir logs/rsl_rl
```

- **`--num-envs` 只在 `play` 有；`train` 写 `--env.scene.num-envs`**（照抄会报 Unrecognized options）。
- 8 GB 显存（RTX 5060 Laptop）：256 envs ≈ 0.95 s/iter；1024 envs 约 8–13 s/iter。
- **不要用 `uv run`**（会触发 `uv sync` 按空依赖修剪环境）；用 `.venv/bin/<cmd>` 或 `source scripts/env.sh`。

## 目录

```
~/k1_trapping/
├── pyproject.toml        工程定义 + mjlab 任务 entry point（`k1_trapping = "k1_trapping.tasks"`）
├── .venv/                Python 3.13（≈6.6 GB，迁移时排除）
├── third_party/
│   ├── mjlab/            框架（pin b517e0c，只读）
│   └── booster_mjlab/    K1 集成（pin d0b9567，只读，git diff 必须为空）
├── src/k1_trapping/
│   ├── tasks/trapping/
│   │   ├── mdp/u_star.py         ★ 核心：u*(t) 速度剖面（command term）
│   │   ├── mdp/rewards.py        7 项停球奖励 + 3 个窗口门控包装
│   │   ├── mdp/observations.py   机体系球位姿
│   │   ├── mdp/events.py         reset_ball（极坐标来球 + 球速课程）
│   │   └── config/k1/            env_cfgs.py（全部接线）/ rl_cfg.py / 注册
│   └── config/ball_calib.py      球参数标定（待 P3 填）
├── scripts/
│   ├── setup.sh          环境重建（幂等）
│   ├── env.sh            source 一次
│   └── check_task.py     ★ 自检：奖励表 / 观测维 / u* 机制探针
├── logs/                 logs/rsl_rl/k1_trapping/<时间戳>/（含 model_*.pt 与 .onnx）
└── weights/              选出来的 ckpt / 部署包
```

## 任务规格（实测，不是设计值）

| 项 | 值 | 说明 |
|---|---|---|
| 控制频率 | 50 Hz | `decimation=4` × 物理 5 ms |
| episode | 4 s | 球 0.9–1.6 m、1.0–1.8 m/s ⇒ 0.5–1.6 s 到位 + settle |
| 动作 | **22 维全关节** | 见下「与方案的偏差 1」 |
| actor obs | **83 维** | ang_vel 3 + grav 3 + q 22 + dq 22 + last_action 22 + u*(5) + 球位 3 + 球速 3 |
| critic obs | 99 维 | 加机体线速度 3 / 足高 2 / 足气时 2 / 足接触 2 / 足力 6 / 球速标量 1（真值，无延迟） |
| 奖励 | 19 项 | 上游 12 项（摘掉 2 项速度跟踪、1 项站立姿态）+ 7 项停球 |
| 球 | FIFA 4 号 | r=0.1032 m、m=0.370 kg；摩擦三轴 ±20% DR、惯量 ±6% |
| 球观测延迟 | 2–6 步（40–120 ms） | `delay_min_lag/max_lag`；u* 规划用固定 2 步（40 ms） |

## ★ 两个必须知道的换算/坑

### 1. 奖励权重是「每秒」口径

`每步贡献 = func() × weight × dt`（dt=0.02）。附件3 的权重是**每步**口径，
所以本仓库的停球权重全部 ×50：附件3 的 `+10`（成功）⇒ `env_cfgs.py` 里 `+500`，
每步仍是 `500×0.02 = 10`。**改权重时先看这条**，否则会以为差 50 倍是笔误。

### 2. 惩罚项：函数返回正数、权重写负

`func` 返回正代价（如 `err²`），权重负（−250）。**函数里再写负号就变成奖励误差**
（第一版踩过：日志里 `Episode_Reward/track_foot_velocity` 是 +3.89）。

## 与立项方案的偏差（都是被框架契约逼出来的，不是偷懒）

| # | 方案 | 实际 | 原因 | 什么时候补 |
|---|---|---|---|---|
| 1 | 动作 12 腿关节 + 1 步频 | **22 关节位置** | booster_mjlab 的 ONNX 导出断言 `action_scale`(每动作维) 与 `joint_names`(每关节) 等长（`exporter_utils._remove_passive_joints_from_metadata`），12≠22 直接 raise ⇒ checkpoint 存不下来 | v2：自己写导出元数据（被动关节 `action_scale=0` + `excluded_joint_names`），再做 12+1 精简动作 |
| 2 | 观测 65 维 | **83 维** | 上游 K1 的 base obs 是 75 维（22 关节），不是 B-Human 的 59 维；`+u*(5) + 球位 3` 后为 83 | 不需要补；部署侧按 `obs_spec` 断言逐段长度即可 |
| 3 | 步频通道进动作 | 未实现 | 需要自定义 ActionTerm（在 12 关节外追加 1 维标量） | 与偏差 1 一起做 |
| 4 | `feet_swing` 门控 | 用上游 `air_time` 的门控版 | 上游没有 `feet_swing`，对应项是 `air_time`（+0.1） | 已完成 |

## 纪律

- ❌ 不改 `third_party/` 下任何文件（上游快照，`git diff` 必须为空）
- ❌ 不把日志/checkpoint 写进 `/tmp`（tmpfs，WSL 重启即失）
- ✅ 改奖励/观测/动作后先跑 `python scripts/check_task.py`，绿了再训练
- ✅ 一次只改一个奖励组（附件3 §6 的 7 步顺序），别一把全开

## 迁移到别的机器

```bash
tar czf k1_trapping.tar.gz -C ~ k1_trapping \
  --exclude='k1_trapping/.venv' --exclude='k1_trapping/logs'
# 落地后：bash scripts/setup.sh（会重建 venv、重装两个上游 + 本包）
```
