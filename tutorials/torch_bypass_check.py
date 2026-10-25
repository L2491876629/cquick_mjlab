"""PyTorch 速通补课的可执行验证脚本（配 01-调研与可行性/07-PyTorch速通*.md）

目的：把文档里每一个代码片段都真跑一遍，确保你照着抄不会踩空。
运行（WSL，ml 环境，torch 2.11 实测通过）：

    source ~/miniconda3/etc/profile.d/conda.sh && conda activate ml
    python "/mnt/d/K1机器人项目/K1带球策略训练/05-我们自己的任务代码/tutorials/torch_bypass_check.py"

它会在最后打印 8 条 PASS —— 少一条就说明环境/版本不对。
"""

from __future__ import annotations

import torch
import torch.nn as nn


def demo_1_shape_and_broadcast() -> None:
    """① shape 与广播：理解 (N, ...) 里的 N 是"并行环境的个数"。"""
    N = 4096  # 并行环境数
    obs = torch.randn(N, 75)  # 75 维观测
    cmd = torch.tensor([0.3, 0.0, 0.0])  # (3,)
    # obs[:, 72:75] 形状 (N,3)，cmd 形状 (3,) ⇒ 广播成 (N,3)
    obs[:, 72:75] = cmd
    assert obs[:, 72:75].shape == (N, 3)
    assert torch.allclose(obs[:, 72], torch.full((N,), 0.3))
    print(f"① shape/广播 OK   obs={tuple(obs.shape)}  obs[:,72:75]={tuple(obs[:,72:75].shape)}")


def demo_2_linear_weight_shape() -> None:
    """② nn.Linear 的 weight 形状是 (out_features, in_features) —— 扩输入就是加列。"""
    lin = nn.Linear(75, 512)
    w, b = lin.weight, lin.bias
    assert tuple(w.shape) == (512, 75), w.shape  # (out, in)
    assert tuple(b.shape) == (512,)
    # 手算一遍前向，验证与 nn.Linear 一致：y = x @ W.T + b
    x = torch.randn(4, 75)
    y_manual = x @ w.T + b
    assert torch.allclose(lin(x), y_manual, atol=1e-6)
    print(f"② nn.Linear OK    weight={tuple(w.shape)} = (out, in)  y=x@W.T+b 手算一致")


def make_policy(obs_dim: int) -> nn.Module:
    """一个和上游同形状的 actor：obs → 512 → 256 → 128 → 22（ELU 激活）。"""
    return nn.Sequential(
        nn.Linear(obs_dim, 512), nn.ELU(),
        nn.Linear(512, 256), nn.ELU(),
        nn.Linear(256, 128), nn.ELU(),
        nn.Linear(128, 22),
    )


def demo_3_state_dict_and_surgery() -> None:
    """③ state_dict + 网络手术（75→78）+ 等价性断言。这是 §2.4/4.0b 的核心。"""
    torch.manual_seed(0)
    net75 = make_policy(75).eval()

    # --- 模拟 P1 训完的 checkpoint ---
    ckpt = {
        "actor_state_dict": {k: v.clone() for k, v in net75.state_dict().items()},
        "obs_normalizer.mean": torch.zeros(75),
        "obs_normalizer.std": torch.ones(75),
        "iter": 1000,
    }
    assert tuple(ckpt["actor_state_dict"]["0.weight"].shape) == (512, 75)

    # --- 手术：第一层 75 → 78，新增 3 列置 0 ---
    sd = ckpt["actor_state_dict"]
    W1 = sd["0.weight"]                       # (512, 75)
    new_W1 = torch.zeros(512, 78)
    new_W1[:, :75] = W1                       # 原样搬过去
    # 新增 3 列保持 0（torch.zeros 已保证）
    sd78 = dict(sd)
    sd78["0.weight"] = new_W1
    ckpt78 = dict(ckpt)
    ckpt78["actor_state_dict"] = sd78
    ckpt78["obs_normalizer.mean"] = torch.cat([ckpt["obs_normalizer.mean"], torch.zeros(3)])
    ckpt78["obs_normalizer.std"] = torch.cat([ckpt["obs_normalizer.std"], torch.ones(3)])

    # --- 加载进 78 维网络 ---
    net78 = make_policy(78)
    missing, unexpected = net78.load_state_dict(ckpt78["actor_state_dict"], strict=True)
    assert not missing and not unexpected

    # --- 等价性断言：前 75 维相同 ⇒ 输出逐位相同 ---
    obs78 = torch.randn(8, 78)
    with torch.no_grad():
        a_old = net75(obs78[:, :75])
        a_new = net78(obs78)
    max_diff = (a_old - a_new).abs().max().item()
    assert torch.allclose(a_old, a_new, atol=1e-6), max_diff
    print(f"③ 网络手术 OK     75→78 后输出最大差 {max_diff:.2e}（<1e-6）")


def demo_4_load_mismatch_raises() -> None:
    """④ 直接加载会硬报错，且 strict=False 也救不了 —— 这是"不能直接加载"的证据。"""
    net78 = make_policy(78)
    bad = {k: v for k, v in make_policy(75).state_dict().items()}
    raised_strict = False
    try:
        net78.load_state_dict(bad, strict=True)
    except RuntimeError as e:
        raised_strict = "size mismatch" in str(e)
    raised_loose = False
    try:
        net78.load_state_dict(bad, strict=False)   # 关键：不够宽容
    except RuntimeError as e:
        raised_loose = "size mismatch" in str(e)
    assert raised_strict and raised_loose
    print("④ 形状不匹配 OK   strict=True 报错 / strict=False 也报错（size mismatch 无条件抛）")


def demo_5_gradual_learning() -> None:
    """⑤ 一个 20 行训练循环：loss 真的会降（理解 backward/step 的最小闭环）。"""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 32), nn.ELU(), nn.Linear(32, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    x = torch.randn(4096, 4)
    y = (x[:, :2] * 2.0 + x[:, 2:] * -1.0)   # 目标函数（线性可学）
    losses = []
    for _ in range(300):
        pred = net(x)
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.05, (losses[0], losses[-1])
    print(f"⑤ 训练闭环 OK     loss {losses[0]:.4f} → {losses[-1]:.6f}（300 步）")


def demo_6_gradient_only_new_columns() -> None:
    """⑥ 手术之后：新列权重为 0 ⇒ 前向不影响输出；但它的梯度 ≠ 0 ⇒ 会被训起来。

    这是"零初始化扩张为什么能学会用球"的机制证据。
    """
    torch.manual_seed(0)
    net = make_policy(78)
    sd = net.state_dict()
    W1 = sd["0.weight"].clone()
    W1[:, 75:] = 0.0                     # 模拟手术后的状态：新增 3 列权重为 0
    net.load_state_dict({**sd, "0.weight": W1})

    obs = torch.randn(64, 78)
    target = torch.randn(64, 22)
    loss = ((net(obs) - target) ** 2).sum()   # 用 sum 而不是 mean，梯度量级更清楚
    loss.backward()
    g = net[0].weight.grad                    # (512, 78)
    assert g is not None
    grad_old = g[:, :75].abs().max().item()
    grad_new = g[:, 75:].abs().max().item()
    assert grad_new > 0.0, "新增列梯度为 0 —— 它们永远学不起来，说明手术/数据流有问题"
    print(
        f"⑥ 梯度落点 OK    前75列 max|g|={grad_old:.3e}  新3列 max|g|={grad_new:.3e}"
        f"（新列权重=0 ⇒ 前向无影响；但梯度≠0 ⇒ 会被训起来）"
    )


def demo_7_normalizer() -> None:
    """⑦ 归一化的形状与方向：x_norm = (x - mean) / std（上游 policy.bin 就是 sub 再 div）。"""
    mean = torch.tensor([0.5, -0.2, 1.0])
    std = torch.tensor([0.5, 0.5, 2.0])
    x = torch.tensor([1.0, 0.3, 3.0])
    x_norm = (x - mean) / std
    assert torch.allclose(x_norm, torch.tensor([1.0, 1.0, 1.0]))
    print(f"⑦ 归一化 OK       x_norm={x_norm.tolist()}")


def demo_8_checkpoint_structure() -> None:
    """⑧ checkpoint 就是一个 dict —— 先 print(keys()) 再动手，别猜键名。"""
    torch.manual_seed(0)
    net = make_policy(75)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ckpt = {
        "actor_state_dict": net.state_dict(),
        "critic_state_dict": make_policy(90).state_dict(),
        "optimizer_state": opt.state_dict(),
        "iter": 1000,
        "infos": {"env_state": {"common_step_counter": 24000}},
    }
    torch.save(ckpt, "/tmp/_demo_ckpt.pt")
    back = torch.load("/tmp/_demo_ckpt.pt", weights_only=False)
    assert set(back.keys()) == {
        "actor_state_dict", "critic_state_dict", "optimizer_state", "iter", "infos"
    }
    n_params = sum(p.numel() for p in net.parameters())
    print(f"⑧ checkpoint OK   keys={sorted(back.keys())}  actor 参数量={n_params:,}")


if __name__ == "__main__":
    demo_1_shape_and_broadcast()
    demo_2_linear_weight_shape()
    demo_3_state_dict_and_surgery()
    demo_4_load_mismatch_raises()
    demo_5_gradual_learning()
    demo_6_gradient_only_new_columns()
    demo_7_normalizer()
    demo_8_checkpoint_structure()
    print("\n全部 8 条 PASS ✅")