#!/usr/bin/env bash
# 拿到仓库后的第一条命令：不训练，只确认「环境通、任务在、契约自洽」。
#
#   bash scripts/quickstart.sh            # 默认：CPU 契约检查 + 任务列表
#   bash scripts/quickstart.sh --gpu      # 再加一步：建 8 个环境跑 4 步（要 GPU）
#
# 判据：最后打印 ALL GREEN。任意一步失败都会明确说是哪一层坏了。
set -uo pipefail

W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$W"
PY="$W/.venv/bin/python"
FAILED=0

say() { printf '\n=== %s ===\n' "$1"; }
fail() { printf '[X] %s\n' "$1"; FAILED=1; }
ok()   { printf '[OK] %s\n' "$1"; }

say "1/7 虚拟环境"
if [ ! -x "$PY" ]; then
  fail "没有 .venv。先跑： bash scripts/setup.sh"
  exit 1
fi
ok "$("$PY" -V 2>&1) @ .venv"

say "2/7 GPU 可见性（warp 需要 /usr/lib/wsl/lib）"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PY" - <<'PY' || FAILED=1
import torch
print(f"torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("[X] torch 看不到 GPU（检查 NVIDIA 驱动 / WSL 直通）")
print(f"gpu: {torch.cuda.get_device_name(0)}")
PY
[ $FAILED -eq 0 ] && ok "GPU 可用"

say "3/7 上游两个包（editable，不许改）"
for pkg in mjlab booster_mjlab; do
  "$PY" -c "import $pkg, sys; print('  $pkg', getattr($pkg,'__version__','?'))" || fail "$pkg 导入失败"
done
if [ -d "$W/third_party/mjlab/.git" ]; then
  if [ -n "$(git -C "$W/third_party/mjlab" status --porcelain 2>/dev/null)" ]; then
    fail "third_party/mjlab 有本地改动（铁律：上游只读）"
  else
    ok "third_party 干净"
  fi
fi

say "4/7 契约测试（纯 CPU）"
"$PY" tests/test_contracts.py > /tmp/cq_contracts.log 2>&1 && ok "$(grep -c '^PASS' /tmp/cq_contracts.log) 项通过" || { fail "契约测试失败"; tail -20 /tmp/cq_contracts.log; }
"$PY" tests/test_registry.py > /tmp/cq_registry.log 2>&1 && ok "$(grep -c '^PASS' /tmp/cq_registry.log) 项通过" || { fail "注册表测试失败"; tail -20 /tmp/cq_registry.log; }
"$PY" tests/test_training_config.py > /tmp/cq_traincfg.log 2>&1 && ok "$(grep -c '^PASS' /tmp/cq_traincfg.log) 项通过（训练参数表）" || { fail "训练参数表测试失败"; tail -20 /tmp/cq_traincfg.log; }

say "5/7 任务注册"
"$PY" - <<'PY' || FAILED=1
import mjlab.tasks
from mjlab.tasks.registry import list_tasks
tasks = [t for t in list_tasks() if "Trapping" in t]
print(f"  本库任务: {tasks}")
assert tasks, "[X] 本库任务没注册（跑 pip install -e . 了吗？）"
PY

say "6/7 训练参数表（train_config.yaml）"
"$PY" - <<'PY' || FAILED=1
import sys
sys.path.insert(0, "src")

import mjlab.tasks  # noqa: F401  注册任务时会自动加载参数表

from cquick_mjlab import config_override

info = config_override.LAST_APPLIED
assert info, "[X] train_config.yaml 没被加载（文件缺失或解析失败）"
print(f"   阶段：{info.get('stage')}｜实际覆盖 {len(info['changes'])} 项"
      f"｜与代码默认相同 {info['same_as_default']} 项")
PY

if [ "${1:-}" != "--gpu" ]; then
  say "7/7 跳过 GPU 冒烟（加 --gpu 打开）"
else
  say "7/7 GPU 冒烟：8 envs × 4 步"
  "$PY" scripts/check_task.py --num-envs 8 --steps 4 > /tmp/cq_task.log 2>&1 \
    && ok "$(grep -E 'actor ' /tmp/cq_task.log | tail -1)" \
    || { fail "任务冒烟失败"; tail -30 /tmp/cq_task.log; }
fi

printf '\n'
if [ $FAILED -eq 0 ]; then
  echo "ALL GREEN — 可以开训："
  echo "  WANDB_MODE=offline train Mjlab-Trapping-Flat-Booster-K1 --agent.run-name stage0"
  echo "  （参数全部来自 train_config.yaml；先 python -m cquick_mjlab.config_override 看效果）"
else
  echo "有检查没通过，先修上面的 [X]，别急着训练。"
  exit 1
fi