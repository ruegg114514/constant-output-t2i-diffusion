"""
关键诊断: 模型在**高噪声区**的 eps 预测幅度是否正确。

物理直觉: 当 t -> T (cosine schedule 下 bar_alpha_T = 2.4e-9),
x_t ≈ eps 几乎完全由噪声主导, 因此最优预测应该是
    eps* = E[eps | x_t] ≈ x_t / sqrt(1 - bar_alpha_t) ≈ x_t
即 **eps_hat 的幅度应当接近 |x_t|**。

如果模型在高 t 处系统性低估了 eps 的幅度, 那么
    x0_hat = (x_t - sqrt(1-ab) eps_hat) / sqrt(ab)
会严重偏离真值, 再经 clamp(-1,1) 就变成椒盐状伪影。

本脚本在多个 t 上测量:
    |x_t|, |eps_true|, |eps_hat|, cos(eps_hat, eps_true)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_target_image
from ddpm import make_schedule, q_sample
from unet import UNet

HERE = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(8)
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
    sched = make_schedule(1000, "cosine")
    g = torch.Generator().manual_seed(11)

    print(f"{'t':>5} {'|x_t|':>8} {'|eps|':>8} {'|eps_hat|':>10} "
          f"{'cos':>8} {'rmse':>8} {'scale_need':>11}")
    for t_val in [500, 800, 900, 950, 980, 990, 995, 999]:
        t = torch.tensor([t_val], dtype=torch.long)
        noise = torch.randn(x0.shape, generator=g)
        xt = q_sample(x0, t, noise, sched)
        with torch.no_grad():
            e_hat = net(xt, t, cond)
        mag_xt = xt.abs().mean().item()
        mag_e = noise.abs().mean().item()
        mag_hat = e_hat.abs().mean().item()
        cos = F.cosine_similarity(e_hat.flatten(), noise.flatten(), dim=0).item()
        rmse = (e_hat - noise).pow(2).mean().sqrt().item()
        need = mag_e / max(mag_hat, 1e-8)
        print(f"{t_val:>5} {mag_xt:>8.4f} {mag_e:>8.4f} {mag_hat:>10.4f} "
              f"{cos:>8.4f} {rmse:>8.4f} {need:>11.2f}")

    print("\n若 |eps_hat| << |eps_true| 且 cos 接近 0, 说明模型在高噪声区退化了。")
    print("检查方法: 在 t=999 处, x_t 与 eps 几乎相同, 模型只需学恒等映射。")


if __name__ == "__main__":
    main()
