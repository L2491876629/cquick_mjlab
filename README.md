# k1_dribble —— K1 带球策略训练工作空间

**这是唯一真相源。**

📖 完整命令与结构说明见 D 盘：`D:\K1机器人项目\K1带球策略训练\工作空间使用手册.md`（训练/回放/曲线/恢复/评估 + 目录树 + 故障表）。 D 盘 `K1机器人项目\K1带球策略训练\` 只放文档与上游阅读快照，
**代码只在这里改**；Windows 侧用 VSCode Remote-WSL 打开本目录。

## 目录

```
~/k1_dribble/
├── pyproject.toml      工程定义（两个上游用 path source 引用）
├── uv.lock             版本锁（uv sync 生成）
├── .venv/              虚拟环境（≈4 GB，迁移时排除）
├── third_party/
│   ├── mjlab/          框架（pin b517e0c，只读，不要改）
│   └── booster_mjlab/  K1 集成（pin d0b9567，只读，git diff 必须为空）
├── src/k1_dribble/     我们唯一的包
│   ├── config/         参数与标定（ball_calib.py）
│   ├── tasks/dribble/  任务注册 + env_cfg + mdp/
│   ├── deploy/         PolicyBin / obs_builder / expand_obs
│   └── eval/           指标
├── tutorials/          PyTorch 速通验证脚本
├── scripts/            setup.sh / smoke / train / pack
├── assets/             我们自己的资产（标定数据等）
├── configs/            参数覆盖
├── logs/               训练日志与 checkpoint（迁移时排除）
└── weights/            选出来的 ckpt / ONNX / 部署包
```

## 常用命令（环境装好后）

```bash
cd ~/k1_dribble
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
~/.local/bin/uv run list_envs                    # 看 29 个任务
~/.local/bin/uv run train <TASK> --num-envs 1024
~/.local/bin/uv run play  <TASK> --checkpoint-file logs/.../model_1000.pt --num-envs 1
```

## 迁移到别的机器

```bash
tar czf k1_dribble.tar.gz -C ~ k1_dribble --exclude='k1_dribble/.venv' --exclude='k1_dribble/logs'
# 落地后：bash scripts/setup.sh
```

## 纪律

- ❌ 不改 `third_party/` 下任何文件（上游快照，`git diff` 必须为空）
- ❌ 不把日志/checkpoint 写进 `/tmp`（那是 tmpfs，WSL 重启就没了）
- ✅ 只在 WSL 里改代码；D 盘不存任何运行代码
