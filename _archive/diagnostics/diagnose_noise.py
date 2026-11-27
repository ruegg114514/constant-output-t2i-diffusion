"""
诊断：生成图里的噪声到底来自哪里。

核心恒等式（把误差放大关系写清楚）：
    x_t = sqrt(ab) * x_0 + sqrt(1-ab) * eps
    x0_hat = (x_t - sqrt(1-ab) * eps_hat) / sqrt(ab)
          = x_0 + sqrt((1-ab)/ab) * (eps_true - eps_hat)

即：**x0 重建误差 = eps 预测误差 × sqrt((1-ab)/ab)**，
放大因子在 t 接近 T 时极大（cosine schedule 下 t=999 时约 6.5e4）。

本脚本分 t 扫描，打印：
  * eps 预测 RMSE            —— 模型本身准不准
  * x0 重建 RMSE             —— 换算到图像域后还剩多少误差
  * 放大因子 sqrt((1-ab)/ab) —— 误差被放大多少倍

据此判断瓶颈是"模型不准"还是"数值放大"。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_target_image
from ddpm import make_schedule, q_sample
from text_encoder import ClipTextEncoder
from unet import UNet

HERE = Path(__file__).resolve().parent


def build(ck, use_ema):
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
    torch.set_num_threads(8)
    ck = torch.load(HERE / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)
    H, W = ck.get("height", 64), ck.get("width", 96)

    te = ClipTextEncoder(cond_dim=ck["cond_dim"], freeze=True)
    te.proj.load_state_dict(ck["text_proj"])
    te.eval()
    with torch.no_grad():
        cond = te.proj(ck["prompt_feats"][:1])

    x0 = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)
    sched = make_schedule(1000, "cosine")

    for use_ema in (True, False):
        net = build(ck, use_ema)
        tag = "EMA " if use_ema else "raw "
        print(f"\n===== {tag} weights =====")
        print(f"{'t':>5} {'alpha_bar':>12} {'amp':>9} {'eps_rmse':>10} {'x0_rmse':>9}")
        g = torch.Generator().manual_seed(7)
        for t_val in [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950, 990, 999]:
            t = torch.tensor([t_val], dtype=torch.long)
            noise = torch.randn(x0.shape, generator=g)
            xt = q_sample(x0, t, noise, sched)
            with torch.no_grad():
                e_hat = net(xt, t, cond)
            eps_rmse = (e_hat - noise).pow(2).mean().sqrt().item()
            ab = sched.alpha_bars[t_val].item()
            amp = ((1 - ab) / max(ab, 1e-12)) ** 0.5
            x0_hat = (xt - (1 - ab) ** 0.5 * e_hat) / max(ab, 1e-12) ** 0.5
            x0_rmse = (x0_hat.clamp(-1, 1) - x0).pow(2).mean().sqrt().item()
            print(f"{t_val:>5} {ab:>12.3e} {amp:>9.1f} {eps_rmse:>10.5f} {x0_rmse:>9.4f}")
        del net


if __name__ == "__main__":
    main()
