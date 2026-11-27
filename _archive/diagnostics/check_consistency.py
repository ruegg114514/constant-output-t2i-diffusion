"""
决定性测试: 用**完全相同的代码路径**重放训练时的 loss 计算。

如果重放出的 loss ≈ 0.05  -> 模型是好的, 问题在诊断脚本
如果重放出的 loss ≈ 1.08  -> 模型/EMA 权重有问题
"""

from __future__ import annotations

from pathlib import Path

import torch

from data import OneImageDataset, build_prompt_pool, load_target_image
from ddpm import make_schedule, q_sample
from unet import UNet

HERE = Path(__file__).resolve().parent


def build_net(ck, use_ema=True):
    net = UNet(
        base=ck.get("base", 64),
        ch_mult=tuple(ck.get("ch_mult", (1, 2, 2))),
        num_res_blocks=2,
        attn_res=tuple(ck.get("attn_res", (16,))),
        cond_dim=ck.get("cond_dim", 256),
        dropout=0.0,
        image_size=ck.get("height", 64),
    )
    net.load_state_dict(ck["ema"] if use_ema else ck["net"])
    net.eval()
    return net


def main():
    ck = torch.load(HERE / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)
    H, W = ck.get("height", 64), ck.get("width", 96)

    # --- 完全复刻训练 ---
    image = load_target_image(HERE / "assets" / "target_raw.png", H, W)
    pool = ck.get("prompt_pool") or build_prompt_pool()
    ds = OneImageDataset(image, pool, augment=True)
    feats = ck["prompt_feats"]

    proj = torch.nn.Sequential(
        torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 512),
        torch.nn.SiLU(), torch.nn.Linear(512, 256),
    )
    proj.load_state_dict(ck["text_proj"])
    proj.eval()

    sched = make_schedule(T=1000, schedule="cosine", alpha_bar_min=0.0)
    gen = torch.Generator().manual_seed(1)

    for use_ema in (True, False):
        net = build_net(ck, use_ema=use_ema)
        losses = []
        for _ in range(5):
            x0, prompts, idx = ds.sample(8, generator=gen)
            t = torch.randint(0, 1000, (8,), generator=gen)
            noise = torch.randn(x0.shape, generator=gen)
            x_t = q_sample(x0, t, noise, sched)
            with torch.no_grad():
                cond = proj(feats[idx])
                eps_pred = net(x_t, t, cond)
                loss = (eps_pred - noise).pow(2).mean().item()
            losses.append(loss)
        tag = "EMA " if use_ema else "raw "
        print(f"[replay] {tag} weights: loss = {sum(losses)/len(losses):.6f}  (all={['%.4f'%l for l in losses]})")

    # --- 对照: 训练时用的 schedule 是否就是 alpha_bar_min=0 的版本? ---
    print(f"\n[check] train-time alpha_bar[999] (no clamp) = {sched.alpha_bars[999].item():.3e}")
    print(f"[check] current make_schedule default (clamped) = {make_schedule(1000,'cosine').alpha_bars[999].item():.3e}")


if __name__ == "__main__":
    main()
