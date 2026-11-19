"""停球任务的 PPO 配置（照抄上游 K1 行走那套，只改实验名与迭代预算）。

为什么照抄而不是自己调：网络/优化器超参与"能不能学会走路"强耦合，上游那套是
在 K1 上验证过的。停球是**新奖励 + 新观测**，但被控对象（12 个腿关节、同一套 PD）
没变 ⇒ 先沿用，等 M2 诊断出训练不稳再动（一次只动一个，见附件3 §6）。
"""

from __future__ import annotations

from booster_mjlab.rl.config import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.rl import RslRlModelCfg


def k1_trapping_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
        "init_std": 1.0,
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="k1_trapping",
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=20_000,
  )
