"""部署侧命令行：检查/标注/信息/拼观测。

    python -m cquick_mjlab.deploy info   --onnx logs/.../run.onnx
    python -m cquick_mjlab.deploy check  --onnx logs/.../run.onnx --metadata weights/meta.json
    python -m cquick_mjlab.deploy annotate --onnx x.onnx --metadata weights/meta.json
    python -m cquick_mjlab.deploy obs    --metadata weights/meta.json
    python -m cquick_mjlab.deploy export-metadata --module cquick_mjlab.tasks.trapping.deployment_contract --out meta.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys

from .metadata import load_metadata, write_metadata
from .obs_builder import ObsBuilder
from .onnx_tools import annotate_onnx, check_onnx, summarize_onnx


def _cmd_info(args: argparse.Namespace) -> int:
  info = summarize_onnx(args.onnx)
  print(json.dumps(
    {k: v for k, v in info.items() if k != "metadata"}, indent=2, ensure_ascii=False
  ))
  meta = info["metadata"]
  if meta:
    print("\nONNX 内 metadata:")
    for key in sorted(meta):
      print(f"  {key}: {meta[key][:120]}")
  return 0


def _cmd_check(args: argparse.Namespace) -> int:
  expect = load_metadata(args.metadata) if args.metadata else None
  info = check_onnx(args.onnx, expect=expect, require_metadata=args.require_metadata)
  print(f"[OK] {args.onnx}")
  print(f"     obs {info['obs_dim']} -> action {info['action_dim']}，{info['nodes']} 个节点")
  if expect is not None:
    print(f"     与契约 {expect.contract} 一致（{expect.action_dim} 动作 / {expect.observation_dim} 观测）")
  return 0


def _cmd_annotate(args: argparse.Namespace) -> int:
  meta = load_metadata(args.metadata)
  annotate_onnx(args.onnx, meta, keep_existing=not args.drop_existing)
  print(f"[OK] 已写入契约 {meta.contract} → {args.onnx}")
  return 0


def _cmd_obs(args: argparse.Namespace) -> int:
  meta = load_metadata(args.metadata)
  builder = ObsBuilder(meta.observation_names)
  print(f"契约: {meta.contract}")
  print(f"观测: {builder.total_dim} 维，{len(builder)} 项（按此顺序拼）")
  start = 0
  for name, dim in zip(builder.names, builder.dims):
    print(f"  [{start:>2}:{start + dim:<2}] {name:<20} {dim} 维")
    start += dim
  print("\n动作（输出）:")
  for i, (name, scale) in enumerate(zip(meta.action_names, meta.action_scale)):
    print(f"  [{i:>2}] {name:<20} target = default({meta.default_joint_pos[i]:+.4f}) + a*{scale:.7g}")
  if meta.excluded_joint_names:
    print(f"\n非策略控制（确定性控制器补齐）: {', '.join(meta.excluded_joint_names)}")
  return 0


def _cmd_export_metadata(args: argparse.Namespace) -> int:
  module = importlib.import_module(args.module)
  meta = getattr(module, "METADATA", None)
  if meta is None:
    print(f"[X] {args.module} 里没有 METADATA", file=sys.stderr)
    return 2
  path = write_metadata(meta, args.out)
  print(f"[OK] {path}")
  return 0


def build_parser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser(prog="python -m cquick_mjlab.deploy", description=__doc__)
  sub = ap.add_subparsers(dest="cmd", required=True)

  p = sub.add_parser("info", help="打印 ONNX 结构（不改文件）")
  p.add_argument("--onnx", required=True)
  p.set_defaults(func=_cmd_info)

  p = sub.add_parser("check", help="校验 ONNX 与契约自洽")
  p.add_argument("--onnx", required=True)
  p.add_argument("--metadata", help="契约 json；给了就逐项比对")
  p.add_argument("--require-metadata", action="store_true", help="要求 ONNX 内已写入契约 metadata")
  p.set_defaults(func=_cmd_check)

  p = sub.add_parser("annotate", help="把契约写进 ONNX metadata")
  p.add_argument("--onnx", required=True)
  p.add_argument("--metadata", required=True)
  p.add_argument("--drop-existing", action="store_true", help="丢掉上游原有 metadata（默认保留）")
  p.set_defaults(func=_cmd_annotate)

  p = sub.add_parser("obs", help="打印观测拼装顺序与动作映射")
  p.add_argument("--metadata", required=True)
  p.set_defaults(func=_cmd_obs)

  p = sub.add_parser("export-metadata", help="从任务的 deployment_contract 模块导出 json")
  p.add_argument("--module", required=True)
  p.add_argument("--out", required=True)
  p.set_defaults(func=_cmd_export_metadata)
  return ap


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  return args.func(args)


if __name__ == "__main__":
  raise SystemExit(main())