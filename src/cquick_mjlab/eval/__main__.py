"""评测命令行。

    # 用 ONNX 跑 40 个 episode，落 json + csv
    python -m cquick_mjlab.eval rollout --task Mjlab-Trapping-Flat-Booster-K1 \\
        --onnx logs/rsl_rl/k1_trapping/<run>/<run>.onnx --episodes 40 --num-envs 4 \\
        --out /tmp/eval.json --csv /tmp/eval.csv

    # 只看一份已有结果
    python -m cquick_mjlab.eval report --json /tmp/eval.json
"""

from __future__ import annotations

import argparse
import json
import sys

from .metrics import format_report
from .rollout import rollout, save_outputs


def _cmd_rollout(args: argparse.Namespace) -> int:
  from cquick_mjlab.deploy.policy import OnnxPolicy

  policy = OnnxPolicy(args.onnx, device=args.device)
  print(f"策略: {policy}   任务: {args.task}   episodes: {args.episodes}   envs: {args.num_envs}")
  payload = rollout(
    policy, args.task,
    episodes=args.episodes, num_envs=args.num_envs, seed=args.seed,
    device=args.device, verbose=not args.quiet,
  )
  paths = save_outputs(payload, args.out, args.csv)
  print()
  print(format_report(payload))
  print()
  for kind, path in paths.items():
    print(f"[OK] {kind}: {path}")
  return 0


def _cmd_report(args: argparse.Namespace) -> int:
  payload = json.loads(open(args.json, encoding="utf-8").read())
  print(format_report(payload))
  return 0


def build_parser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser(prog="python -m cquick_mjlab.eval", description=__doc__)
  sub = ap.add_subparsers(dest="cmd", required=True)

  p = sub.add_parser("rollout", help="在仿真里跑策略并统计")
  p.add_argument("--task", required=True, help="已注册的任务 ID")
  p.add_argument("--onnx", required=True, help="策略 ONNX")
  p.add_argument("--episodes", type=int, default=20)
  p.add_argument("--num-envs", type=int, default=1)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--out", default="logs/eval/eval_result.json", help="默认落在 logs/eval/（不入 git）")
  p.add_argument("--csv", default=None)
  p.add_argument("--quiet", action="store_true")
  p.set_defaults(func=_cmd_rollout)

  p = sub.add_parser("report", help="打印已有结果")
  p.add_argument("--json", required=True)
  p.set_defaults(func=_cmd_report)
  return ap


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  try:
    return args.func(args)
  except AssertionError as exc:
    print(f"[X] {exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
  raise SystemExit(main())