"""注册表 / 契约 / 部署工具的一致性检查 —— **纯 CPU，不需要 GPU，也不建仿真**。

这是队友和新会话的第一道闸：不跑训练也能发现"接口被人改坏了"。

检查面：
1. 任务确实注册上了，且带了我们自己的 runner 工厂；
2. env_cfg 的动作/观测/奖励/命令/终止项与文档口径一致（12 / 64 / 19 / u_star）；
3. **action_scale 只有一份**：env_cfg 用的、导出 metadata 用的、contract 里的三者相等；
4. metadata 的默认站姿与上游 `HOME_KEYFRAME` 一致（上游改了会红，不靠人肉记）；
5. deploy 的 metadata 往返、观测拼装与拆分、ONNX 标注与校验（用一个 1×64→1×12 的假模型）。

跑法（无 pytest 环境也行）：

    python tests/test_registry.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

TASK_ID = "Mjlab-Trapping-Flat-Booster-K1"


def test_task_is_registered_with_our_runner() -> None:
  import mjlab.tasks  # noqa: F401  触发 entry point 注册
  from mjlab.tasks.registry import list_tasks, load_runner_cls

  assert TASK_ID in list_tasks(), f"{TASK_ID} 没注册；现有 trapping 任务: " + str(
    [t for t in list_tasks() if "Trapping" in t]
  )
  runner = load_runner_cls(TASK_ID)
  assert runner is not None, "任务没有绑定 runner（参数快照/ONNX 契约都会丢）"
  assert callable(runner)


def test_env_cfg_interface_matches_contract() -> None:
  from mjlab.tasks.registry import load_env_cfg

  from cquick_mjlab.tasks.trapping.contract import LEG_JOINTS
  from cquick_mjlab.tasks.trapping.deployment_contract import OBSERVATION_NAMES

  cfg = load_env_cfg(TASK_ID)

  # 动作：只有一项，且 scale 覆盖 12 个腿关节（顺序 = LEG_JOINTS）
  assert list(cfg.actions) == ["joint_pos"], f"动作项应为单一 joint_pos，实际 {list(cfg.actions)}"
  leg_scale = cfg.actions["joint_pos"].leg_scale
  assert tuple(leg_scale) == LEG_JOINTS, "动作关节顺序与契约不一致"
  assert all(v > 0 for v in leg_scale.values()), "动作 scale 出现 0（历史事故）"

  # 观测：actor 项名与契约顺序一致，总数 64
  actor_terms = tuple(cfg.observations["actor"].terms)
  expected = tuple(name.split("[")[0] for name in OBSERVATION_NAMES)
  assert actor_terms == expected, f"actor 观测顺序变了:\n  实际 {actor_terms}\n  契约 {expected}"

  # 命令 / 终止 / 奖励
  assert "u_star" in cfg.commands, "命令项丢了 u_star"
  assert "illegal_contact" in cfg.terminations, "终止项丢了 illegal_contact（摔倒就没人管了）"
  for name in ("r_track", "r_decel", "r_align", "r_contact", "r_settle", "r_rebound", "r_success"):
    assert name in cfg.rewards, f"缺停球奖励 {name}"


def test_action_scale_has_single_source() -> None:
  """env_cfg / metadata / contract 三处必须完全相同（以前是两份手抄，最危险）。"""
  from mjlab.tasks.registry import load_env_cfg

  from cquick_mjlab.tasks.trapping.contract import LEG_ACTION_SCALE, LEG_JOINTS
  from cquick_mjlab.tasks.trapping.deployment_contract import METADATA

  cfg = load_env_cfg(TASK_ID)
  from_cfg = tuple(cfg.actions["joint_pos"].leg_scale[n] for n in LEG_JOINTS)
  from_contract = tuple(LEG_ACTION_SCALE[n] for n in LEG_JOINTS)

  assert from_cfg == from_contract, "env_cfg 的 leg_scale 与 contract 不一致"
  assert from_cfg == METADATA.action_scale, "导出 metadata 的 action_scale 与 env_cfg 不一致"


def test_default_pose_matches_upstream() -> None:
  """默认站姿必须等于上游 HOME_KEYFRAME；上游改了这里会红。"""
  from booster_mjlab.robots.booster_k1.k1_constants import HOME_KEYFRAME

  from cquick_mjlab.tasks.trapping.contract import DEFAULT_LEG_JOINT_POS, LEG_JOINTS

  upstream = tuple(float(HOME_KEYFRAME.joint_pos.get(n, 0.0)) for n in LEG_JOINTS)
  assert upstream == DEFAULT_LEG_JOINT_POS, (
    f"默认站姿与上游不一致:\n  上游 {upstream}\n  我们 {DEFAULT_LEG_JOINT_POS}"
  )


def test_metadata_roundtrip_and_layout() -> None:
  from cquick_mjlab.deploy.metadata import (
    load_metadata,
    observation_dim_of,
    parse_observation_layout,
    validate_metadata_file,
    write_metadata,
  )
  from cquick_mjlab.tasks.trapping.deployment_contract import METADATA, OBSERVATION_NAMES

  assert METADATA.observation_dim == 64
  assert observation_dim_of(OBSERVATION_NAMES) == 64
  assert len(parse_observation_layout(OBSERVATION_NAMES)) == 10
  assert METADATA.action_dim == 12
  assert len(METADATA.excluded_joint_names) == 10  # 2 头 + 8 臂
  assert not set(METADATA.action_names) & set(METADATA.excluded_joint_names)

  with tempfile.TemporaryDirectory() as tmp:
    path = write_metadata(METADATA, Path(tmp) / "metadata.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["contract"] == METADATA.contract
    assert data["action_dim"] == 12 and data["observation_dim"] == 64
    again = load_metadata(path)
    assert again.action_scale == METADATA.action_scale
    validate_metadata_file(path, expect=METADATA)


def test_env_cfg_observation_names_match_declaration() -> None:
  """env_cfgs 里 actor 的 term 顺序 = deployment_contract 里的 64 维声明顺序。"""
  from mjlab.tasks.registry import load_env_cfg

  from cquick_mjlab.tasks.trapping.deployment_contract import OBSERVATION_NAMES

  cfg = load_env_cfg(TASK_ID)
  terms = cfg.observations["actor"].terms
  declared = [name.split("[")[0] for name in OBSERVATION_NAMES]
  assert list(terms) == declared, "观测项顺序与 64 维契约声明不一致"


def test_obs_builder_roundtrip() -> None:
  import numpy as np

  from cquick_mjlab.deploy.obs_builder import ObsBuilder, split_observation
  from cquick_mjlab.tasks.trapping.deployment_contract import METADATA

  builder = ObsBuilder(METADATA.observation_names)
  assert builder.total_dim == 64

  values = {}
  rng = np.random.default_rng(0)
  for name, dim in zip(builder.names, builder.dims):
    values[name] = rng.standard_normal(dim).astype(np.float32)

  obs = builder.build(values)
  assert obs.shape == (64,) and obs.dtype == np.float32

  back = split_observation(obs, METADATA.observation_names)
  for name in builder.names:
    assert np.allclose(back[name], values[name]), f"{name} 拆分后对不上"

  # 少给一项 / 给错维数都必须报错，不能静默拼出错的向量
  broken = dict(values)
  broken.pop("u_star")
  try:
    builder.build(broken)
  except ValueError as exc:
    assert "u_star" in str(exc)
  else:
    raise AssertionError("少给观测项居然没报错")
  bad = dict(values)
  bad["ball_visible"] = np.zeros(3, dtype=np.float32)
  try:
    builder.build(bad)
  except ValueError:
    pass
  else:
    raise AssertionError("维数不对居然没报错")


def test_onnx_annotate_and_check() -> None:
  """用一个 1×64 → 1×12 的假模型走通"标注 + 校验"。"""
  import numpy as np
  import onnx
  from onnx import TensorProto, helper, numpy_helper

  from cquick_mjlab.deploy.onnx_tools import annotate_onnx, check_onnx, summarize_onnx
  from cquick_mjlab.tasks.trapping.deployment_contract import METADATA

  w = np.zeros((64, 12), dtype=np.float32)
  graph = helper.make_graph(
    [
      helper.make_node("MatMul", ["obs", "W"], ["actions"]),
    ],
    "tiny",
    [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 64])],
    [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 12])],
    [numpy_helper.from_array(w, name="W")],
  )
  model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
  model.ir_version = min(model.ir_version, 10)

  with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "tiny.onnx"
    onnx.save(model, str(path))

    info = check_onnx(path, expect=METADATA)
    assert info["obs_dim"] == 64 and info["action_dim"] == 12

    annotate_onnx(path, METADATA)
    info = summarize_onnx(path)
    assert info["metadata"]["contract"] == METADATA.contract
    assert info["metadata"]["action_dim"] == "12"
    check_onnx(path, expect=METADATA)  # 标注后再校验一遍（含 metadata 比对）

    # 形状不对必须报错：观测 32 维的模型不能冒充 64 维契约
    bad_graph = helper.make_graph(
      [helper.make_node("MatMul", ["obs", "W2"], ["actions"])],
      "tiny_bad",
      [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 32])],
      [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 12])],
      [numpy_helper.from_array(np.zeros((32, 12), dtype=np.float32), name="W2")],
    )
    bad_model = helper.make_model(bad_graph, opset_imports=[helper.make_opsetid("", 18)])
    bad_model.ir_version = min(bad_model.ir_version, 10)
    bad_path = Path(tmp) / "bad.onnx"
    onnx.save(bad_model, str(bad_path))
    try:
      check_onnx(bad_path, expect=METADATA)
    except AssertionError as exc:
      assert "观测" in str(exc) or "64" in str(exc)
    else:
      raise AssertionError("观测维数不符居然通过了")


def test_eval_metrics_summary() -> None:
  import math

  from cquick_mjlab.eval.metrics import EpisodeResult, summarize

  eps = [
    EpisodeResult(index=0, steps=100, duration_s=2.0, total_reward=1.0, termination="time_out",
                  success=True, rebound=False, ball_speed_final=0.1, ball_speed_min=0.05,
                  ball_foot_dist_min=0.15, contact_steps=20, window_steps=15,
                  track_error_mean=0.2, action_saturation=0.1),
    EpisodeResult(index=1, steps=20, duration_s=0.4, total_reward=-3.0, termination="illegal_contact",
                  success=False, rebound=True, ball_speed_final=math.nan, ball_speed_min=0.9,
                  ball_foot_dist_min=0.6, contact_steps=0, window_steps=2,
                  track_error_mean=math.nan, action_saturation=0.3),
  ]
  s = summarize(eps)
  assert s["n_episodes"] == 2
  assert s["success_rate"] == 0.5
  assert s["rebound_rate"] == 0.5
  assert s["termination_rate"]["illegal_contact"] == 0.5
  assert s["ball_speed_final"]["n"] == 1, "NaN 不该被当成 0 参与统计"
  assert s["track_error_mean"]["n"] == 1


def test_reward_manifest_matches_cfg() -> None:
  """奖励清单（定性）与实际 cfg（定量）必须一一对应，且归属分类与真实来源一致。"""
  from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg
  from mjlab.tasks.registry import load_env_cfg

  from cquick_mjlab.tasks.trapping.reward_manifest import BY_NAME, MANIFEST, check, ownership_of

  ours = load_env_cfg(TASK_ID)
  base = booster_k1_flat_env_cfg()

  problems = check(ours.rewards)
  assert not problems, "\n".join(problems)
  assert len(ours.rewards) == 20, f"奖励项数变成 {len(ours.rewards)}，清单要同步更新"

  detected = ownership_of(ours.rewards, base.rewards)
  for name, owner in detected.items():
    assert BY_NAME[name].owner == owner, (
      f"{name}: 清单写 {BY_NAME[name].owner}，按代码实际是 {owner}"
    )

  # 每项都要写清"教什么/预算/怎么判断还活着"，防止清单退化成名字列表
  for spec in MANIFEST:
    assert len(spec.purpose) >= 8, f"{spec.name} 的 purpose 太短"
    assert len(spec.budget) >= 4, f"{spec.name} 的 budget 太短"
    assert len(spec.live_check) >= 8, f"{spec.name} 的 live_check 太短"


if __name__ == "__main__":
  for name, fn in sorted(globals().items()):
    if name.startswith("test_"):
      fn()
      print(f"PASS {name}")