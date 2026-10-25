#!/usr/bin/env bash
# P0：装 uv + Python 3.13 + 两个上游 + 依赖（幂等，可重复跑）
set -eu
cd "$(dirname "$0")/.."
W="$PWD"
UV="$HOME/.local/bin/uv"

export UV_PYTHON_INSTALL_MIRROR=https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
export UV_HTTP_TIMEOUT=180

echo "== 1/4 uv =="
if ! command -v "$UV" >/dev/null 2>&1; then
  pip3 install --user uv
fi
"$UV" --version

echo "== 2/4 Python 3.13 =="
"$UV" python install 3.13 || { echo "!! 3.13 下载失败：换 UV_PYTHON_INSTALL_MIRROR 重试"; exit 1; }

echo "== 3/4 上游源码（third_party/，已被 .gitignore 忽略）=="
mkdir -p third_party && cd third_party
if [ ! -d mjlab/.git ]; then
  GIT_SSL_NO_VERIFY=1 git clone --depth 50 https://github.com/mujocolab/mjlab.git
fi
if ! git -C mjlab rev-parse --verify -q b517e0c489139e7fcee95702cfb2b01931264985 >/dev/null; then
  GIT_SSL_NO_VERIFY=1 git -C mjlab fetch --depth 50 origin
fi
GIT_SSL_NO_VERIFY=1 git -C mjlab checkout -q b517e0c489139e7fcee95702cfb2b01931264985
echo "mjlab @ $(git -C mjlab rev-parse --short HEAD)"

if [ ! -d booster_mjlab/.git ]; then
  GIT_SSL_NO_VERIFY=1 git clone --depth 50 https://github.com/IntelligentRoboticsLab/booster_mjlab.git
fi
GIT_SSL_NO_VERIFY=1 git -C booster_mjlab checkout -q d0b9567
echo "booster_mjlab @ $(git -C booster_mjlab rev-parse --short HEAD)"
cd "$W"

echo "== 4/4 uv sync（torch ≈2.5~3 GB，20~60 分钟）=="
"$UV" sync
echo
echo "== 冒烟 =="
"$UV" run list_envs | head -5
echo "OK"
