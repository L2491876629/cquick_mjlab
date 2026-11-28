"""训练参数表（`train_config.yaml`）的纯 CPU 测试。

覆盖：
1. 表存在且位置正确（`configs/k1_trapping/train_config.yaml`，任务级）；
2. 表能被任务注册加载（`train` 直接生效，无需额外入口）；
3. 值真的落进配置（episode / num_envs / 奖励权重）；
4. 表**列全 20 项奖励**——代码加了新奖励而表里没写，这里会红；
5. 静球机制（`speed_stages: null` + `speed_range: [0,0]`）没被破坏；
6. 优先级仍是 命令行 > 表 > 代码默认；
7. 写错键 / 设 func / 乱加顶层段会**报错**，不静默忽略。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TASK = "Mjlab-Trapping-Flat-Booster-K1"


def _fresh():
  """不经过任务注册，直接造三份干净配置（= 代码默认值）。"""
  import mjlab.tasks  # noqa: F401
  from cquick_mjlab.tasks.trapping.config.k1.env_cfgs import make_trapping_env_cfg
  from cquick_mjlab.tasks.trapping.config.k1.rl_cfg import trapping_ppo_runner_cfg

  return make_trapping_env_cfg(), make_trapping_env_cfg(play=True), trapping_ppo_runner_cfg()


def _apply(path: str | Path | None = None):
  from cquick_mjlab import config_override

  env, play, rl = _fresh()
  changes = config_override.apply_training_table(
    env, rl, play, name=config_override.DEFAULT_TASK_CONFIG, path=path
  )
  return env, rl, changes


def test_table_lives_under_task_dir() -> None:
  """参数表是**任务级**的：configs/<任务名>/train_config.yaml，不在仓库根。"""
  from cquick_mjlab import config_override

  path = config_override.table_path()
  assert path == ROOT / "configs" / "k1_trapping" / "train_config.yaml", path
  assert path.exists(), "训练参数表不存在"


def test_table_is_loaded_at_registration() -> None:
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(TASK)  # 注册时已叠过参数表
  assert cfg.episode_length_s == 3.0, "参数表的 episode_length_s 没生效"
  assert cfg.scene.num_envs == 256, "参数表的 num_envs 没生效"


def test_play_cfg_gets_the_table_too() -> None:
  """回放用的 `play_env_cfg` 也必须吃到同一张表，否则看到的仿真和训练的不是一套规则。"""
  from mjlab.tasks.registry import load_env_cfg

  play = load_env_cfg(TASK, play=True)
  assert play.episode_length_s == 3.0
  assert play.scene.num_envs == 256
  active = {k for k, t in play.rewards.items() if abs(t.weight) > 1e-12}
  assert len(active) == 5, f"play 配置应同样是 S0 的 5 项，实际 {sorted(active)}"


def test_values_reach_the_cfg() -> None:
  env, rl, changes = _apply()
  assert changes, "参数表没有产生任何改动"
  active = {k for k, t in env.rewards.items() if abs(t.weight) > 1e-12}
  assert active == {
    "r_terminal",
    "r_align",
    "upright",
    "dof_pos_limits",
    "self_collisions",
  }, f"S0 应该只开 5 项，实际 {sorted(active)}"
  assert rl.max_iterations == 400
  assert rl.seed == 42


def test_static_ball_mechanism_survives() -> None:
  env, _, _ = _apply()
  params = env.events["reset_ball"].params
  assert params["speed_stages"] is None, "S0 必须关掉自动速度课程"
  assert tuple(params["speed_range"]) == (0.0, 0.0), "S0 的球必须静止"
  assert tuple(params["distance_range"]) == (0.6, 1.2)


def test_cli_overrides_table() -> None:
  """命令行 > 表：同一次解析里，命令行给的赢，没给的沿用表。"""
  import mjlab
  import tyro
  from mjlab.scripts.train import TrainConfig

  base = TrainConfig.from_task(TASK)  # 已叠过参数表（num_envs=256, max_iterations=400）
  assert base.env.scene.num_envs == 256

  parsed = tyro.cli(
    TrainConfig,
    args=["--agent.max-iterations", "2", "--env.scene.num-envs", "4"],
    default=base,
    config=mjlab.TYRO_FLAGS,
  )
  assert parsed.agent.max_iterations == 2, "命令行没覆盖掉参数表"
  assert parsed.env.scene.num_envs == 4, "命令行没覆盖掉参数表"
  assert parsed.env.episode_length_s == 3.0, "参数表的值被丢了"


def test_no_table_is_skipped() -> None:
  """表不存在时不许崩（新 clone、或临时改名时还能跑 list-envs）。"""
  missing = ROOT / "train_config.DOES_NOT_EXIST.yaml"
  env, _, changes = _apply(missing)
  assert changes == []
  assert env.episode_length_s != 3.0  # 回到代码默认 4.0


def test_table_lists_every_reward() -> None:
  """唯一参数表必须**写全**：代码里的 20 项奖励一项都不能漏。

  表里少写一项时引擎只会静默用代码默认值（那是"第二份真相"），所以这条测试是硬闸：
  以后在 `env_cfgs.py` 加/删奖励，必须同步 `train_config.yaml`，否则这里报出差集。
  """
  from cquick_mjlab import config_override

  table = config_override.load_yaml(config_override.table_path())
  listed = set(table["env"]["rewards"])
  env, _, _ = _apply()
  expected = set(env.rewards)
  assert listed == expected, (
    f"表里缺 {sorted(expected - listed)}；表里多 {sorted(listed - expected)}"
  )
  assert len(expected) == 20, f"奖励项数应为 20，实际 {len(expected)}"
  # agent 段同理：不许出现表里有、配置里没有的键
  import dataclasses

  rl_fields = {f.name for f in dataclasses.fields(type(_fresh()[2]))}
  extra = set(table["agent"]) - rl_fields
  assert not extra, f"表里有 agent 不认识的键：{sorted(extra)}"


def test_unknown_key_is_rejected() -> None:
  from cquick_mjlab import config_override

  env, _, _ = _fresh()
  try:
    config_override.apply_overrides(env, {"rewards": {"r_not_exist": 1.0}})
  except KeyError as exc:
    assert "r_not_exist" in str(exc)
  else:
    raise AssertionError("未知奖励项必须报错")


def test_func_cannot_be_set() -> None:
  from cquick_mjlab import config_override

  env, _, _ = _fresh()
  try:
    config_override.apply_overrides(env, {"rewards": {"r_track": {"func": "x"}}})
  except ValueError as exc:
    assert "func" in str(exc)
  else:
    raise AssertionError("表里设 func 必须报错")


def test_unknown_top_level_section_is_rejected() -> None:
  from cquick_mjlab import config_override

  # 临时造一份只有坏顶层段的表
  bad = ROOT / "train_config.BAD_TOPLEVEL.yaml"
  bad.write_text("video: true\n", encoding="utf-8")
  try:
    _apply(bad)
  except KeyError as exc:
    assert "env" in str(exc) and "agent" in str(exc)
  else:
    raise AssertionError("顶层只认 env / agent，别的不许静默忽略")
  finally:
    bad.unlink(missing_ok=True)


def test_effective_table_reports_real_values() -> None:
  """回读（写 run 目录 `params/train_config.json` 用）必须给**生效值**，不是表里抄的值。

  命令行能盖掉表，所以"这轮用了什么"只能从活配置读。这里模拟一次命令行覆盖：
  改活配置后，`effective_table` 应给出新值，并把它记进 `cli_overrides`。
  """
  from cquick_mjlab import config_override

  env, play, rl = _fresh()
  config_override.apply_training_table(env, rl, play)
  data = config_override.load_yaml(config_override.table_path())

  eff, cli, missing = config_override.effective_table(env, rl, data)
  assert missing == [], f"表里有活配置找不到的路径：{missing}"
  assert cli == [], f"还没命令行覆盖，不该有差异：{cli}"
  assert eff["env"]["episode_length_s"] == 3.0
  assert eff["env"]["scene"]["num_envs"] == 256
  assert eff["env"]["rewards"]["r_terminal"] == -500.0, "标量简写 = 只改 weight，回读也给标量"
  assert eff["env"]["rewards"]["r_track"] == 0.0, "S0 关着的奖励回读应为 0"
  assert eff["env"]["events"]["reset_ball"]["params"]["speed_stages"] is None
  assert eff["agent"]["max_iterations"] == 400
  assert set(eff["env"]["rewards"]) == set(env.rewards), "字段必须和表一一对应"

  # 模拟命令行：覆盖两项
  env.scene.num_envs = 4
  rl.max_iterations = 2
  eff2, cli2, _ = config_override.effective_table(env, rl, data)
  assert eff2["env"]["scene"]["num_envs"] == 4, "生效值应是命令行给的值"
  assert eff2["agent"]["max_iterations"] == 2
  paths = {c["path"] for c in cli2}
  assert paths == {"env.scene.num_envs", "agent.max_iterations"}, paths
  by_path = {c["path"]: c for c in cli2}
  assert by_path["env.scene.num_envs"]["table"] == 256
  assert by_path["env.scene.num_envs"]["effective"] == 4
  # 没被覆盖的项仍然是表里的值
  assert eff2["env"]["episode_length_s"] == 3.0


if __name__ == "__main__":
  for name, fn in sorted(globals().items()):
    if name.startswith("test_"):
      fn()
      print(f"PASS {name}")