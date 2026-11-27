# k1_trapping：K1 泊球训练工作空间

代码、仿真、日志和权重的唯一真相源是 WSL `~/k1_trapping`；D 盘只放说明、实验记录和上游只读快照。课题规格以 `D:\K1机器人项目\机器人大创\01-立项\立项技术方案与设计\立项任务书-泊球.md` 与附件为准。

## 已实现的最终接口

| 接口 | 当前值 | 判据 |
|---|---:|---|
| 策略动作 | **12 维** | 双腿 12 个关节位置目标；不输出步频 |
| 物理模型 | 22 DoF | 头、臂仍在 MJCF 动力学内 |
| actor 观测 | 当前实现 **64 维** | 运行时自检；最终维度尚未由方案锁定 |
| critic 观测 | 89 维 | 含仿真特权量，不部署 |
| 控制频率 | 50 Hz 策略 / 500 Hz 物理 | 0.005 s × decimation 4 |
| 导出 | ONNX **64→12** | 纠正旧版错误口径后需重新 smoke |

当前 64 维逐项：`base_ang_vel(3) + projected_gravity(3) + leg_q(12) + leg_dq(12) + last_action(12) + u*(5) + ball_pos_b(3) + ball_vel_b(3) + upper_body_q(10) + ball_visible(1)`。方案明确的是 12 维动作；观测最终维度仍以训练环境和 B-Human 两端运行时核对为准。

## 一次完整工作流

```bash
cd ~/k1_trapping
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

曲线：

```bash
tensorboard --logdir logs/rsl_rl --port 6006
```

看趋势：残余球速、脚速跟踪误差、成功率、摔倒/非法接触率；不能只看 reward 终值。

## 目录树

```text
k1_trapping/
├── src/k1_trapping/
│   ├── tasks/trapping/config/k1/
│   │   ├── env_cfgs.py       场景、64/90 维观测、12 维动作、奖励、事件接线
│   │   └── rl_cfg.py         PPO 网络与训练参数
│   └── tasks/trapping/mdp/
│       ├── trapping_action.py 12 维腿动作；每个物理子步写全 22 关节
│       ├── head_controller.py 头部跟球/丢失保持
│       ├── arm_controller.py  手臂 default/protect/exit 关键帧
│       ├── controllers.py     确定性控制器实现
│       ├── u_star.py           接触期速度剖面
│       ├── observations.py     部署观测函数
│       ├── rewards.py/events.py
│       └── ...
├── tests/test_contracts.py    无仿真纯 Python 契约自检
├── scripts/check_task.py      GPU 任务自检
├── scripts/env.sh             环境入口
├── third_party/               只读、禁止改
├── logs/                      训练日志与 checkpoint
└── weights/                   选定权重（训练后手动归档）
```

## 代码如何对应立项计划

1. **F1 契约**：`trapping_action.py` 用名字锁定 12 个腿关节；`check_task.py` 断言动作 12、当前 actor 64；ONNX 需重新 smoke。
2. **F2 头臂控制**：头部按机体系球位计算 yaw/pitch，球丢失保持当前目标；手臂按 `default/protect/exit` 选择关键帧。它们不占 policy action，但头臂关节仍由同一个全 22 维位置目标写入仿真。
3. **F3/F4 停球环境**：保留球实体、球脚接触、延迟/噪声、u*(t)、reset 来球和球物性随机化；不再把步频作为策略输出。
4. **F5 奖励**：7 项停球奖励保留，踢球/速度指令奖励清除；奖励权重仍按 mjlab 的每秒口径换算。
5. **F7 导出**：保留上游 runner，但自定义动作继承 `JointPositionAction` 的类型契约并提供 22 槽 metadata，绕过原先 `joint_pos` 缺失导致的导出崩溃；实际导出文件已通过形状检查。

## 改完必跑的三道检查

```bash
python tests/test_contracts.py
python scripts/check_task.py --num-envs 8 --steps 30
WANDB_MODE=offline train Mjlab-Trapping-Flat-Booster-K1 --env.scene.num-envs 8 --agent.max-iterations 2 --agent.run-name contract_smoke
```

当前环境没有安装 `pytest`，所以契约测试提供了可直接执行的 runner；不要把“pytest 未安装”误报成代码失败。

## 重要边界

- `third_party/mjlab` 与 `third_party/booster_mjlab` 不改；本包通过 editable import 和兼容层接入。
- actor 只放可由本体/视觉估计得到的量；critic 的 90 维特权输入不用于部署。
- 当前只完成仿真训练链；B-Human `TrappingEngine`/SimRobot/真机尚未改动，必须在仿真契约稳定后单独实施和测试。
- 新策略不上真机裸跑：吊架、软垫、第二人持急停和分级放行仍是硬门槛。
