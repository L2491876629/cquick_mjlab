# cquick_mjlab：CQuick 战队 mjlab 训练库

战队自己的训练库：**一个任务 = `tasks/` 下的一个子包**，新增任务只加目录、不动库本身。
当前唯一已实现任务是 `tasks/trapping/`（大创「泊球」停球），注册名 `Mjlab-Trapping-Flat-Booster-K1`。

代码/权重/日志的唯一真相 = 本仓库。内部方案与实验记录放 D 盘项目目录，**不在本仓库**——
README 里指向 D 盘的路径对外部读者无效，队内成员按各自的项目目录对照。

---

## 1. 快速开始（拿到仓库后照着敲）

### 1.1 前置条件

| 项 | 要求 | 说明 |
|---|---|---|
| 系统 | **WSL2 + Ubuntu 22.04**（原生 Linux 也可） | Windows 主机需已装 NVIDIA 驱动；`nvidia-smi` 在 WSL 里能看到卡 |
| GPU | ≥ 8 GB 显存（本库实测：RTX 5060 Laptop 8 GB，256 envs 稳跑） | 显存不够先降 `configs/*/train_config.yaml` 的 `scene.num_envs` |
| 磁盘 | ≥ 10 GB 空闲 | 依赖约 7 GB（torch 占大头）+ 上游源码 232 MB |
| Python | 3.13（`setup.sh` 自动装） | 只用本仓库自己的 `.venv`，**不要复用 conda 环境** |
| 工具 | `git`、`uv`（没有会被 `setup.sh` 用 pip 补装） | 国内网络无需手动配镜像，脚本已内置 |

### 1.2 三步装好

```bash
git clone https://github.com/L2491876629/cquick_mjlab.git ~/cquick_mjlab && cd ~/cquick_mjlab

bash scripts/setup.sh          # 拉两个上游（按 SHA 钉住）+ 建 .venv + 装依赖；约 7 GB / 20–40 min，可重复跑
bash scripts/quickstart.sh --gpu   # 自检：环境 / GPU / 3 组测试 / 任务注册 / 参数表 / 8env×4步冒烟
```

看到最后一行 **`ALL GREEN`** 就可以开训。

### 1.3 开训

```bash
cd ~/cquick_mjlab && source scripts/env.sh
WANDB_MODE=offline train Mjlab-Trapping-Flat-Booster-K1 --agent.run-name s0_static
```

**不要**再手写 `--env.scene.num-envs` / `--agent.max-iterations`：这些都在
`configs/k1_trapping/train_config.yaml` 里（任务级唯一参数表），命令行只用来临时覆盖。

> **改训练参数**：改 `configs/k1_trapping/train_config.yaml`（奖励权重、PPO、环境规模、球况）。
> 先看它相对代码默认改了什么：`python -m cquick_mjlab.config_override`；阶段取值见 §11。

> `third_party/`（mjlab、booster_mjlab，约 232 MB）**不在 git 里**，由 `setup.sh` 按固定 SHA 拉取。
> 克隆下来直接 `train` 会 `ImportError`——必须先跑 `setup.sh`。

### 1.4 上游依赖（钉住版本，别乱升）

| 组件 | 来源 | 版本 / 提交 | 为什么是它 |
|---|---|---|---|
| `mjlab` | `github.com/mujocolab/mjlab` | `b517e0c` | 任务注册表、manager-based env、RSL-RL runner 的来源；booster_mjlab 的 `pyproject` 本来就是这么钉的 |
| `booster_mjlab` | `github.com/IntelligentRoboticsLab/booster_mjlab` | `d0b9567` | K1 机器人资产、基础 velocity 任务（我们的 env_cfg 继承它） |
| Python | uv 管理 | 3.13 | mjlab 栈要求 ≥ 3.11，本项目在 3.13 实测通过 |
| torch | pip | ≥ 2.14 | mjlab 的 warp/RSL-RL 与 2.14 对齐 |
| mujoco / mujoco-warp | pip | `~=3.16` | 物理后端 |
| warp-lang | pip | ≥ 1.15 | 必须有：mujoco-warp 的 kernel 编译依赖 |
| rsl-rl-lib | pip | `5.5.1` | PPO 实现（runner 基类） |
| onnx / onnxruntime | pip | 最新 | 导出与校验部署产物 |

版本与 SHA 全部写在 `scripts/setup.sh` 顶部（`MJLAB_SHA` / `BOOSTER_SHA`）；改版本＝改那里 + 重跑 `setup.sh`。
`third_party/` 是**只读**的：任何时候 `git -C third_party/mjlab status` 都应为干净。

---

## 2. 目录结构

```text
cquick_mjlab/
├── configs/                               ★ 训练参数表（数据，按任务分目录；复数，区别于包内 config/）
│   └── k1_trapping/train_config.yaml      该任务的唯一参数来源（奖励权重 + PPO + 环境规模）
├── src/cquick_mjlab/                      库代码
│   ├── config_override.py                 ★ 参数表加载器（命令行 > 表 > 代码默认）
│   ├── runinfo.py                         一次训练的参数快照
│   ├── runner.py                          库级 PPO runner（快照 + ONNX 契约标注）
│   ├── config/ball_calib.py               跨任务共享标定（球物性，P3 待填）
│   ├── deploy/                            部署侧机制
│   │   ├── metadata.py                    ExportMetadata（契约的机器可读形式）
│   │   ├── onnx_tools.py                  标注 / 校验 ONNX
│   │   ├── obs_builder.py                 按契约拼 64 维观测（拼错会报错，不静默）
│   │   ├── policy.py                      ONNX 推理封装
│   │   └── __main__.py                    CLI：info / check / annotate / obs / export-metadata
│   ├── eval/                              评测
│   │   ├── rollout.py                     在仿真里跑 N 个 episode（auto_reset=False）
│   │   ├── metrics.py                     指标与汇总
│   │   └── __main__.py                    CLI：rollout / report
│   └── tasks/
│       ├── __init__.py                    import_packages 递归导入 ⇒ 任务 import 即注册
│       ├── trapping/                      ★ 停球
│       │   ├── contract.py                关节名 / 动作 scale / 默认站姿（唯一来源）
│       │   ├── deployment_contract.py     12 动作 / 64 观测的导出契约
│       │   ├── reward_manifest.py         ★ 20 项奖励的单一视图（谁负责/教什么/怎么判活）
│       │   ├── config/k1/                 env_cfgs.py（接线总表）+ rl_cfg.py（PPO）+ 注册
│       │   └── mdp/                       u_star | observations | rewards | events
│       │                                  trapping_action | controllers | state_machine | perception
├── scripts/{setup.sh, quickstart.sh, env.sh, check_task.py}
├── tests/{test_contracts.py, test_registry.py, test_training_config.py}   纯 CPU，不建仿真
├── third_party/{mjlab, booster_mjlab}            只读，`git diff` 必须为空
├── logs/rsl_rl/<experiment_name>/<run>/          训练产物（不入 git）
└── weights/                                      手选权重留档（*.pt/*.onnx 不入 git；规矩见其 README）
```

规则：**三个 `config*` 各管一摊**——仓库根 `configs/<任务名>/` 放参数表（**数据**）、
`src/cquick_mjlab/config/` 放跨任务标定**代码**、`tasks/<task>/config/<robot>/` 是「任务 × 机型」落点；以后有 T1 等机型就加
`trapping/config/t1/`，同一个任务的 `mdp/` 共用。**机器人的关节名与动作 scale 现在放在
`trapping/contract.py`**（只有一个任务时不做空分层）；出现第二个任务要复用时，整体搬到
`src/cquick_mjlab/robots/k1/`——触发条件写在那个文件的文档字符串里。

---

## 3. 一次训练会产出什么

```text
logs/rsl_rl/k1_trapping/2026-11-28_04-07-08_stage0/
├── model_0.pt ... model_1000.pt      每 save_interval 个迭代一份
├── <run>.onnx                        每次存 checkpoint 同步导出（含部署契约 metadata）
├── params/
│   ├── summary.json                  ★ 本次训练生效的参数快照（见下）
│   ├── metadata.json                 部署契约（12 动作 / 64 观测 / 顺序 / scale）
│   ├── train_config.json             本轮实际生效值（命令行覆盖后；字段同参数表）
│   ├── env.yaml                      框架全量环境配置（几千行，兜底用）
│   └── agent.yaml                    框架全量训练配置
├── git/{cquick_mjlab,mjlab}.diff     当时的代码改动
└── events.out.tfevents.*             TensorBoard 曲线
```

`params/summary.json` 是复盘入口，按层组织：

| 层 | 里面有什么 | 从哪来 |
|---|---|---|
| `env.sim` | 物理步长、decimation、nconmax/njmax、solver、地形 | 上游 K1 平地任务 |
| `robot` | 22 关节名与顺序、默认站姿、限位、执行器 kp/kd/力矩/速度上限、执行器延迟 | `k1_constants.py` |
| `ball` | 半径、质量、三轴摩擦、滚阻 C_r、DR 区间 | `ball_constants.py` + env_cfgs 的 DR 事件 |
| `task` | 动作项、观测项与维数、命令项、终止项、事件、课程 | `tasks/trapping/config/k1/env_cfgs.py` |
| `rewards` | 20 项逐项权重（每秒口径 + 折算成每步）、正负权重和 | 同上 |
| `train` | PPO 超参、网络结构、envs、步数、迭代上限、seed | `rl_cfg.py` |
| `code` | git commit、是否有未提交改动、包版本、任务 ID | git |
| `host` | GPU、torch/CUDA 版本、主机名 | 运行时 |
| `extra.override` | 用了哪份参数表、逐项 `表值 → 生效值`、命令行盖掉的项 | `runinfo` |

另 4 个头部字段：`schema`（格式版本）、`written_at`、`task_id`、`package_version`。
分工一句话：**`train_config.json` = 实际生效值（先看）→ `summary.json` = 分层详解 → `env.yaml`/`agent.yaml` = 框架全量兜底 → `metadata.json` = 部署接口**。
D 盘文档 `训练侧/02-…§19` 有逐文件（含大小/谁写/何时看）的完整表。

---

### 3.1 回放看视频（`play`）

```bash
cd ~/cquick_mjlab && source scripts/env.sh
play Mjlab-Trapping-Flat-Booster-K1 \
  --agent trained \
  --checkpoint-file logs/rsl_rl/k1_trapping/<run目录>/model_200.pt \
  --num-envs 1 --video True --video-length 200
# 产物：logs/rsl_rl/k1_trapping/<run目录>/videos/play/rl-video-step-0.mp4
```

- `play` 的参数是**扁平**的：只有 `--checkpoint-file`，**没有** `--agent.load-run` / `--agent.load-checkpoint`
  （那是 `train --agent.resume True` 的写法）。写成 `--agent.*` 会直接报 `Unrecognized options`。
- **录完视频进程不会自己退出**：`--video True` 只是给环境套一层录像器，录满 `--video-length` 步把 mp4 写盘后，
  程序照旧进 viewer（`play.py` 用 `DISPLAY`/`WAYLAND_DISPLAY` 决定：有图形界面 → `native` 窗口，没有 → `viser` 网页）。
  窗口/网页会一直循环仿真。收场两条：`timeout 60 play …`（推荐），或 Ctrl+C —— **视频已落盘，掐掉不会坏**。
- 只想看、不录像：去掉 `--video True`，`--viewer viser` 用浏览器看（会打印 URL），`--viewer native` 开窗口。
- `--no-terminations True` 关掉终止条件（专门看摔倒/异常过程）；`--num-envs 4` 一次看多个副本。

## 4. 部署侧（`deploy/`）

```bash
# 看模型结构 + 里面写了什么 metadata
python -m cquick_mjlab.deploy info --onnx logs/.../<run>.onnx

# 校验：形状、dtype、动作/观测维数、metadata 与契约是否一致（不一致直接非 0 退出）
python -m cquick_mjlab.deploy check --onnx logs/.../<run>.onnx --metadata logs/.../params/metadata.json

# 打印 64 维观测的拼装顺序 + 12 个动作的映射关系（给 B-Human 侧照着接）
python -m cquick_mjlab.deploy obs --metadata logs/.../params/metadata.json

# 给任意一个旧 ONNX 补上契约 metadata（保留上原有的 joint_names 等）
python -m cquick_mjlab.deploy annotate --onnx x.onnx --metadata logs/.../params/metadata.json
```

契约四件事（写进 `params/metadata.json` 与 ONNX metadata）：

1. 输入 `obs[1,64]`，顺序见 `observation_names`；
2. 输出 `actions[1,12]`，顺序见 `action_names`；
3. 执行 `target = default_joint_pos + clip(a,-1,1) * action_scale`（rad）；
4. 头 2 + 臂 8 个关节由确定性控制器给，不由策略输出。

**obs 归一化已经并进 ONNX**（图里有 `/obs_normalizer/Sub|Div`），部署侧喂原始观测，不要再归一化一次。

---

## 5. 评测（`eval/`）

```bash
python -m cquick_mjlab.eval rollout --task Mjlab-Trapping-Flat-Booster-K1 \
    --onnx logs/rsl_rl/k1_trapping/<run>/<run>.onnx \
    --episodes 40 --num-envs 4 --out eval.json --csv eval.csv

python -m cquick_mjlab.eval report --json eval.json     # 只看结果
```

指标（都在 `eval/metrics.py` 里定义）：成功率、被弹回率、终止原因分布、回合步数、
终止时球速、回合内最低球速、球脚最近距离、接触时间占比、落在 u\* 窗口占比、
窗口内脚速误差、动作饱和比例。

设计要点：**不开 auto-reset**（否则终止瞬间读到的是下一局的球状态）、用 ONNX 推理
（跑的就是要上真机的那份产物）、固定 seed、判据直接读任务里已有的 `success`/`reverse`
（评测不自己造一套判据）。

---

## 6. 加一个新任务（三步）

1. 建 `src/cquick_mjlab/tasks/<task>/`：`config/<robot>/__init__.py` 里调
   `register_mjlab_task(task_id=..., env_cfg=..., play_env_cfg=..., rl_cfg=..., runner_cls=...)`
   （照抄 `tasks/trapping/config/k1/__init__.py`；runner 用**工厂函数**，见那里的说明）。
2. `env_cfgs.py` 从 `booster_mjlab.tasks.velocity...` 继承基线，再改动作/观测/奖励/事件
   （每个改动都标了判据的写法见 trapping 那份）。
3. `list_envs | grep <你的任务>` 出现即注册成功；再跑 `bash scripts/quickstart.sh`。

`pyproject.toml` 不用改：entry point 只指向 `cquick_mjlab.tasks`，`import_packages` 会自动导入新子包。

---

## 7. 检查清单

```bash
bash scripts/quickstart.sh --gpu         # 环境 + 契约 + 注册 + GPU 冒烟，一条搞定
python tests/test_contracts.py           # 7 项：头臂控制、感知延迟、状态机、metadata
python tests/test_registry.py            # 10 项：注册表、动作/观测契约、scale 单一来源、ONNX 工具、奖励清单
python tests/test_training_config.py     # 11 项：表位置/加载/play 同步/写全 20 项/静球机制/命令行覆盖/报错
python -m cquick_mjlab.tasks.trapping.reward_manifest   # 打印 20 项奖励的完整表（权重/归属/判据）
```

必须重跑的时机：改 action 顺序/scale、改 obs 项、**改奖励（增删项或改 func）**、升级上游、改默认站姿。
`test_registry.py` 里的 `test_default_pose_matches_upstream` 会在上游改默认站姿时变红——
这是故意的，比人肉记可靠。奖励清单同理：谁加了项没更新 `reward_manifest.py`，测试直接红。

---

## 8. 不要随便改的三个名字

| 名字 | 现在 | 改了会怎样 |
|---|---|---|
| 任务 ID | `Mjlab-Trapping-Flat-Booster-K1` | 已训练 checkpoint 的 experiment/日志路径、文档、B-Human 侧全部要对齐 |
| `experiment_name` | `k1_trapping`（= `logs/rsl_rl/k1_trapping/`） | 断掉已有 checkpoint 的续训路径 |
| 契约名 | `k1-trapping-v2` | 部署侧按版本号对齐；动作顺序/scale/观测布局一变就必须升版本 |

---

## 9. 大文件与 git

- **不进 git**：`.venv/`、`third_party/`、`logs/`、`wandb/`、`*.egg-info/`（见 `.gitignore`）。
- `src/cquick_mjlab.egg-info/` 是 `pip install -e .` 自动生成的**安装元数据**（包名/版本/entry point/top_level），
  不是源码、不需要手改、删了下次安装会重建；已经 `.gitignore` 掉。
- 权重与视频留在 `logs/`；要留档就手动拷到 `weights/`（`.pt`/`.onnx` 已被 git 忽略），
  部署契约**现生成**：`python -m cquick_mjlab.deploy export-metadata --module cquick_mjlab.tasks.trapping.deployment_contract --out weights/trapping_metadata.json`，别拷旧 run 里那份（`action_scale` 曾经是 0）。
- `.gitattributes` 把 `.pt/.onnx/.mp4` 标成 binary，避免 diff/合并把它们当文本处理。

---

## 10. 当前边界

- 只完成仿真训练链；B-Human `TrappingEngine`/SimRobot/真机尚未改动。
- `mdp/state_machine.py`、`mdp/perception.py` 仍是**未接入**的设计件（写进运行时之前不算实现）。
- 头/臂控制器是 B-Human 语义的仿真等价件，不是平台事实；改成 22 维动作输出时可整块摘掉。
- 球物性标定 `config/ball_calib.py` 仍是 TODO（`is_ready() == False`）。
- 新策略不上真机裸跑：吊架、软垫、第二人持急停、分级放行仍是硬门槛。

---

## 11. 改训练参数：任务级 `train_config.yaml`

最常动的两类参数——**20 项奖励权重** 与 **PPO / 迭代 / 环境规模**——全在
`configs/k1_trapping/train_config.yaml` 里，**不用改代码**。
参数按**任务**分目录（库里以后有别的任务就再加 `configs/<任务名>/`），不是库级参数：

```yaml
_stage: S0 静球站定          # 只作备注
env:
  episode_length_s: 3.0
  scene: {num_envs: 256}
  events:
    reset_ball:
      params:
        speed_stages: null        # 关掉自动速度课程
        speed_range: [0.0, 0.0]   # 球不动（静球机制）
  rewards:
    r_success: 0.0                # 20 项逐项写；0.0 = 关掉该项
    r_terminal: -500.0
agent:
  max_iterations: 400
  algorithm: {learning_rate: 1.0e-3}
```

- **优先级**：命令行 > 表 > 代码默认（`env_cfgs.py` / `rl_cfg.py`）。
  表在**任务注册时**自动加载（`tasks/trapping/config/k1/__init__.py`），所以原生
  `train Mjlab-Trapping-Flat-Booster-K1 …` 直接生效，**没有额外入口、没有多份阶段文件**。
- **换课程**：把内部文档 `K1停球策略训练/训练侧/07-训练参数表-五阶段.md`（D 盘，不在本仓库）里对应阶段的值抄进这张表。
- **自查**：`python -m cquick_mjlab.config_override` 打印本表相对代码默认改了哪些项 + 非零奖励项数。
  加 `--name <任务名>` / `--table <文件>` 可看别的表。
- **报错不静默**：未知键 / 试图设 `func` / 顶层多出别的段 → 直接报错，报错里带表的完整路径。
- **写全才算数**：`env.rewards` 必须列全 20 项（少了哪项就静默用代码默认值，等于出现"第二份真相"）。
  `tests/test_training_config.py::test_table_lists_every_reward` 是硬闸——代码加奖励没同步表就红。
- **可追溯**：每轮 run 目录自带 `params/train_config.json`（**当时实际生效值**，命令行覆盖后；字段与表一一对应）与
  `params/summary.json → extra.override`（逐项 `旧值 → 新值`、`same_as_default`）。
  run 的 `params/` 一共 5 个文件：`train_config.json`（生效值+命令行轨迹，先看这个）、`summary.json`（13 层快照）、
  `metadata.json`（部署契约，我们写）、`env.yaml`(67 KB)/`agent.yaml`(1.3 KB)（框架全量 dump，兜底用）。
- **新增任务**：加 `configs/<任务名>/train_config.yaml`，在该任务的 `config/<robot>/__init__.py` 里
  `apply_training_table(..., name="<任务名>")`，一行接通。
- **前提**：表按仓库相对路径找（`Path(__file__).parents[2]`），所以用仓库里的
  `pip install -e .`；装成 wheel 进 site-packages 时会**静默退回代码默认**（训练照跑，参数不是表里的）。

---

## 12. 常见问题（都是踩过的）

| 症状 | 原因 / 修法 |
|---|---|
| `train: command not found` | 没进环境：`source scripts/env.sh`（每个新终端都要） |
| `ModuleNotFoundError: mjlab` | 没跑 `bash scripts/setup.sh`，或 `third_party/` 没拉下来 |
| `nvidia-smi` 正常但报 `Invalid device identifier: cuda:0` | WSL 的 CUDA 库不在 loader 路径：`export LD_LIBRARY_PATH=/usr/lib/wsl/lib`（`env.sh` 已含） |
| 克隆上游卡住 / 0 字节 | `setup.sh` 直连不通会自动走 `ghfast.top` 镜像；也可自己设 `HTTPS_PROXY` 再跑 |
| 训练显存不足 | 降 `configs/k1_trapping/train_config.yaml` 的 `scene.num_envs`（8 GB 卡用 256） |
| `--agent.resume true` 报 `invalid choice 'true'` | tyro 的布尔值要写 `True`（大写） |
| 改了参数表但训练没变 | 看启动时那行 `[cquick] 训练参数表 … → 覆盖 N 项`；再看 `<run>/params/summary.json → extra.override` 的逐项 `旧值 → 新值` |
| 续训后成绩突然变差 | **`--agent.resume` 会重读参数表**：表在这期间改过就不是同一组参数。续训前比对 `<旧run>/params/train_config.json`（当时生效值）与本轮将生效的值，不同就不是同一组参数 |
| 想看某次训练到底用了什么 | `<run>/params/summary.json`（分层快照）+ `<run>/params/train_config.json`（当时生效值）+ `env.yaml` / `agent.yaml`（框架全量） |
| 回放/评测和训练不一致 | `play` 与 `eval` 都读同一张参数表；`eval` 用 ONNX（真产物）+ `auto_reset=False` |

---

## 13. 许可证

**MIT**，见 [`LICENSE`](LICENSE)。Copyright (c) 2026 李日睿（CQuick RoboCup Team）。

引用本项目时请注明仓库地址与任务 ID（`Mjlab-Trapping-Flat-Booster-K1`）。
上游 `mjlab` / `booster_mjlab` 各自遵循其原始许可，本项目只做组合与任务实现，不重分发它们的源码。
