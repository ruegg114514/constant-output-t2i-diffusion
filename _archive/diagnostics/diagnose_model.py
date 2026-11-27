"""
模型诊断: 直接检验 eps 预测质量, 把"模型问题"和"采样器问题"分开。

对每个时间步 t:
    1. 取真实目标图 x0, 加噪得到 x_t (用训练时的同一个 schedule)
    2. 让模型预测 eps_hat
    3. 计算 eps 预测误差 与 x0 重建误差

若 eps 预测误差小、x0 重建误差大 => 问题在 x0 恢复的数值放大 (采样器侧)
若 eps 预测误差本身就大 => 问题在模型
"""

from __future__ import annotations

from pathlib import Path

import torch

from data import load_target_image
from ddpm import make_schedule, q_sample
from unet import UNet

HERE = Path(__file__).resolve().parent


def main():
    ck = torch.load(HERE / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)
    net = UNet(
        base=ck.get("base", 64),
        ch_mult=tuple(ck.get("ch_mult", (1, 2, 2))),
        num_res_blocks=2,
        attn_res=tuple(ck.get("attn_res", (16,))),
        cond_dim=ck.get("cond_dim", 256),
        dropout=0.0,
        image_size=ck.get("height", 64),
    )
    net.load_state_dict(ck["ema"])
    net.eval()

    # 条件: 用 checkpoint 缓存的真实 CLIP 特征
    proj = torch.nn.Sequential(
        torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 512),
        torch.nn.SiLU(), torch.nn.Linear(512, 256),
    )
    proj.load_state_dict(ck["text_proj"])
    proj.eval()
    with torch.no_grad():
        cond = proj(ck["prompt_feats"][:1])

    H, W = ck.get("height", 64), ck.get("width", 96)
    x0 = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)

    # 关键: 用训练时的原始 cosine 调度 (未截断 alpha_bar)
    sched = make_schedule(1000, "cosine", alpha_bar_min=0.0)
    g = torch.Generator().manual_seed(0)

    print(f"{'t':>6} {'ab':>12} {'eps_err':>10} {'x0_err':>10} {'x0_rmse':>10}")
    for t_val in [0, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950, 999]:
        t = torch.tensor([t_val], dtype=torch.long)
        noise = torch.randn(x0.shape, generator=g)
        xt = q_sample(x0, t, noise, sched)
        with torch.no_grad():
            eps_hat = net(xt, t, cond)
        eps_err = (eps_hat - noise).pow(2).mean().item()
        ab = sched.alpha_bars[t_val].item()
        # x0 恢复
        x0_hat = (xt - (1 - ab) ** 0.5 * eps_hat) / max(ab, 1e-12) ** 0.5
        x0_err = (x0_hat - x0).pow(2).mean().item()
        x0_rmse = x0_hat.clamp(-1, 1).sub(x0).pow(2).mean().sqrt().item()
        print(f"{t_val:>6} {ab:>12.3e} {eps_err:>10.5f} {x0_err:>10.4f} {x0_rmse:>10.4f}")

    print("\ninterpretation:")
    print("  eps_err small  => model predicts noise well")
    print("  x0_err large   => x0 recovery is numerically amplified (1/sqrt(ab))")


if __name__ == "__main__":
    main()
