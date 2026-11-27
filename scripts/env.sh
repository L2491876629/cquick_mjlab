#!/usr/bin/env bash
# 用之前 source 一次：source ~/cquick_mjlab/scripts/env.sh
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
export UV_HTTP_TIMEOUT=300
export GIT_SSL_NO_VERIFY=1
export WANDB_MODE=${WANDB_MODE:-offline}
CQM=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PATH="$CQM/.venv/bin:$PATH"
