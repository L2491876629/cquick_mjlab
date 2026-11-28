#!/usr/bin/env bash
# P0：uv + Python 3.13 + 两个上游 + 依赖（幂等，可重复跑）
#
# 关键决定：两个上游都用 `uv pip install --no-deps -e` 装，依赖单独显式列。
#   原因 1：booster_mjlab 的 pyproject 把 mjlab 写死成 git 源，而 WSL 里 github.com 被
#           宿主 hosts 劫持到 127.0.0.1 ⇒ 任何"走项目依赖解析"的路径都会去连 GitHub。
#   原因 2：mjlab 的 pyproject 把 warp-lang 强制指向 https://pypi.nvidia.com（国内不可达），
#           并把 torch 挂在 cu128/cpu 两个 extra 后面。
#   ⇒ --no-deps 跳过这两处，再用阿里云镜像显式装依赖。
set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
W="$(pwd)"
# uv 位置：优先 PATH，其次 ~/.local/bin（uv 官方安装器的落点）——不写死用户名
UV="$(command -v uv || true)"
[ -n "$UV" ] || UV="$HOME/.local/bin/uv"
VENV="$W/.venv"

# WSL 的 CUDA 驱动库在 /usr/lib/wsl/lib，默认不在 loader 路径里；warp 找不到就会报
# "Invalid device identifier: cuda:0"（而 nvidia-smi / torch 都正常）
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export UV_PYTHON_INSTALL_MIRROR=https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
export UV_HTTP_TIMEOUT=300
export GIT_SSL_NO_VERIFY=1
GH_MIRROR="https://ghfast.top/"
MJLAB_SHA=b517e0c489139e7fcee95702cfb2b01931264985
BOOSTER_SHA=d0b9567

echo "== 1/6 uv =="
if [ ! -x "$UV" ]; then
  echo "   没找到 uv，尝试用 pip 装到用户目录"
  if command -v pip3 >/dev/null 2>&1; then pip3 install --user uv
  elif command -v python3 >/dev/null 2>&1; then python3 -m pip install --user uv
  else echo "!! 既没有 uv 也没有 pip3，先手动装 uv（https://docs.astral.sh/uv/）"; exit 1; fi
  UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
fi
"$UV" --version

echo "== 2/6 Python 3.13 =="
"$UV" python find 3.13 >/dev/null 2>&1 || "$UV" python install 3.13
"$UV" python find 3.13

echo "== 3/6 上游源码（pin 已校验）=="
mkdir -p third_party && cd third_party
clone_repo() {
  local repo="$1" dest="$2"
  if timeout 10 git ls-remote --heads "https://github.com/$repo.git" >/dev/null 2>&1; then
    echo "   直连 clone $repo"; git clone "https://github.com/$repo.git" "$dest"
  else
    echo "   直连不通 ⇒ 镜像 clone $repo"; git clone "${GH_MIRROR}https://github.com/$repo.git" "$dest"
  fi
}
[ -d mjlab/.git ]         || clone_repo mujocolab/mjlab mjlab
[ -d booster_mjlab/.git ] || clone_repo IntelligentRoboticsLab/booster_mjlab booster_mjlab
git -C mjlab checkout -q "$MJLAB_SHA"
git -C booster_mjlab checkout -q "$BOOSTER_SHA"
echo "   mjlab @ $(git -C mjlab rev-parse --short HEAD)   booster_mjlab @ $(git -C booster_mjlab rev-parse --short HEAD)"
cd "$W"

echo "== 4/6 venv =="
[ -d "$VENV" ] || "$UV" venv --python 3.13 "$VENV"
"$VENV/bin/python" -V

PY="$VENV/bin/python"

echo "== 5/6 装依赖（torch ≈2.5~3 GB，20~60 min）=="
echo "--- 5a 两个上游（--no-deps，本地可编辑）---"
# 注意：mjlab 与 booster_mjlab 都声明了 `train` / `play` 两个同名入口，.venv/bin 下的
# shim 是"后写覆盖先写"，写入顺序不受命令行参数顺序控制 ⇒ 必须显式再装一次 booster，
# 保证 train/play 指向 booster 的包装器（多了 FastSAC runner 支持、YAML 清洗、--record-dir）。
"$UV" pip install --python "$PY" --no-deps --no-build-isolation -e third_party/mjlab
"$UV" pip install --python "$PY" --no-deps --no-build-isolation -e third_party/booster_mjlab
"$UV" pip install --python "$PY" --no-deps --no-build-isolation --reinstall -e third_party/booster_mjlab
grep -m1 "^from " "$VENV/bin/train" | grep -q booster_mjlab \
  || { echo "!! train 入口指到了 mjlab 裸版，重跑 5a"; exit 1; }
echo "   入口校验 OK: $(grep -m1 '^from ' "$VENV/bin/train" | tr -d '\n')"

echo "--- 5b 运行依赖（mjlab 的 + booster 的额外项）---"
"$UV" pip install --python "$PY" \
  "prettytable" "tqdm" "tyro>=1.0.1" "torchrunx>=0.3.4" \
  "warp-lang>=1.15.0" "mujoco-warp~=3.16.0" "mujoco~=3.16.0" \
  "trimesh>=4.8.3" "scipy>=1.15" "viser>=1.0.27" "mjviser>=0.0.14" \
  "mediapy>=1.2.7" "numpy" "imageio-ffmpeg" "tensordict" \
  "rsl-rl-lib==5.5.1" "tensorboard>=2.20.0" "onnxscript>=0.5.4" "wandb>=0.22.3" \
  "GitPython>=3.1.57" "lxml" \
  "huggingface-hub" "pandas" "pyarrow" \
  "onnx" "onnxruntime"

echo "--- 5c torch（单独一步，方便失败时只重跑它）---"
"$UV" pip install --python "$PY" "torch>=2.14.0"

echo "--- 5d 本包（可编辑安装，mjlab 靠 entry point 发现任务）---"
"$UV" pip install --python "$PY" --no-deps --no-build-isolation -e .
"$PY" -c "import cquick_mjlab; print('   cquick_mjlab', cquick_mjlab.__version__)"

echo "== 6/6 依赖快照 =="
# freeze 会把可编辑安装写成绝对路径 file:///home/<user>/...，换个用户名就装不上 ⇒ 归一成相对路径
"$UV" pip freeze --python "$PY" \
  | sed -E 's#^-e file://.*/third_party/([a-zA-Z_]+)$#-e ./third_party/\1#; s#^-e file://.*#-e .#' \
  > requirements.lock
grep -n "file:///" requirements.lock && { echo "!! requirements.lock 里还有绝对路径"; exit 1; } || true
wc -l requirements.lock

echo
echo "== 冒烟 1/2：任务清单 =="
"$VENV/bin/list_envs" 2>&1 | tee /tmp/list_envs.txt | head -6
echo "   任务总数：$(grep -c 'Mjlab-' /tmp/list_envs.txt || true)"

echo
echo "== 冒烟 2/2：32 envs × 3 迭代（停球任务）=="
WANDB_MODE=offline "$VENV/bin/train" Mjlab-Trapping-Flat-Booster-K1 --env.scene.num-envs 32 --agent.max-iterations 3
echo "== 冒烟 3/3：任务自检（奖励表 / 观测维 / u* 机制）=="
"$VENV/bin/python" scripts/check_task.py --num-envs 8 --steps 40
echo
echo "P0 完成"
