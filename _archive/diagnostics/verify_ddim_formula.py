"""
验证 DDIM 更新公式的正确形式。

我当前实现 (x0-space):
    x0_pred = (x_t - sqrt(1-ab_t) * eps) / sqrt(ab_t)
    x_{t-1} = sqrt(ab_prev) * x0_pred + sqrt(1-ab_prev) * eps

展开后 eps 的系数为:
    sqrt(ab_prev)/sqrt(ab_t) * ( -sqrt(1-ab_t) ) + sqrt(1-ab_prev)
  = -sqrt(ab_prev)*sqrt((1-ab_t)/ab_t) + sqrt(1-ab_prev)

DDIM 论文 (Song et al. 2021, eq.16) 的形式是:
    x_{t-1} = sqrt(ab_prev) * eps + sqrt(1-ab_prev) * x0_pred

展开:
    = sqrt(ab_prev)*eps + sqrt(1-ab_prev)/sqrt(ab_t) * (x_t - sqrt(1-ab_t)*eps)
  = sqrt((1-ab_prev)/ab_t) * x_t
    + [ sqrt(ab_prev) - sqrt(1-ab_prev)*sqrt((1-ab_t)/ab_t) ] * eps

两者**并不相同**。我当前的实现把 x0_pred 直接与 eps 相加, 丢失了
"eps 项应携带 sqrt(ab_prev) 的 x0 信息" 这一结构。

关键在于: 论文形式里 eps 的系数是 **sqrt(ab_prev)** (随 t 减小而增大),
使得高噪声区的 eps 预测直接决定输出; 而我的形式 eps 系数会变负。

本脚本对比:
  A. 我的当前实现 (x0-space, 硬/软 clamp)
  B. 论文原始形式 (eq.16)
  C. 论文形式的 x0 展开形式 (eta=0, eq.12): 纯 ODE
     x_{t-1} = sqrt(ab_prev/ab_t) * (x_t - sqrt(1-ab_t) eps) + sqrt(1-ab_prev) * eps
     (这是我之前试过的"eps-space", 但当时 ab_prev 的取法可能不对)

判据: RMSE / HF / 对比度 (std ratio)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import load_target_image
from unet import UNet

HERE = Path(__file__).resolve().parent


def hf(x):
    a = x[0].detach().numpy()
    lap = (-4 * a + np.roll(a, 1, 1) + np.roll(a, -1, 1)
           + np.roll(a, 1, 2) + np.roll(a, -1, 2))
    return float(lap.var())


def sched_of(T, clip_min):
    st = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((st + 0.008) / 1.008 * math.pi / 2) ** 2
    ab = (f / f[0]).float()
    if clip_min > 0:
        ab = ab.clamp(min=clip_min)
    return ab


def subseq(T, steps):
    stride = T / steps
    seq, out = [int(round(i * stride)) for i in range(steps)], []
    for v in seq:
        if not out or v != out[-1]:
            out.append(v)
    return out[::-1]


@torch.no_grad()
def run(net, cond, shape, seq, ab, form, clip="soft", softness=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    n = len(seq)
    for i, tc in enumerate(seq):
        t = torch.tensor([tc])
        eps = net(x, t, cond)
        a = ab[tc]
        ap = ab[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)

        if form == "mine":            # x0-space
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            x0 = (1.0 * torch.tanh(x0 / softness)) if clip == "soft" else x0.clamp(-1, 1)
            x = ap.sqrt() * x0 + (1 - ap).sqrt() * eps
        elif form == "paper16":       # eq.16
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            x0 = (1.0 * torch.tanh(x0 / softness)) if clip == "soft" else x0.clamp(-1, 1)
            x = ap.sqrt() * eps + (1 - ap).sqrt() * x0
        elif form == "ode12":        # eq.12 epsilon-space
            c1 = (ap / a).sqrt()
            x = c1 * (x - (1 - a).sqrt() * eps) + (1 - ap).sqrt() * eps
        elif form == "ode12_soft":
            c1 = (ap / a).sqrt()
            x = c1 * (x - (1 - a).sqrt() * eps) + (1 - ap).sqrt() * eps
            x = x.clamp(-1, 1)
        elif form == "ode12_tanh":
            # ODE (对比度正确) + 在 x0 空间做 tanh 软约束 (去噪声)
            c1 = (ap / a).sqrt()
            x = c1 * (x - (1 - a).sqrt() * eps) + (1 - ap).sqrt() * eps
            # 对最终的 x0 估计做软约束: 由 x 与 eps 反推 x0
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            x0 = torch.tanh(x0 / softness)
            x = ap.sqrt() * x0 + (1 - ap).sqrt() * eps
        elif form == "mine_tanh2":
            # x0-space, 但用更软的 tanh (softness=2) 保留更多对比度
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
            x0 = torch.tanh(x0 / softness)
            x = ap.sqrt() * x0 + (1 - ap).sqrt() * eps
    return x.clamp(-1, 1)


def main():
    torch.set_num_threads(5)
    for label, path, cmin in [
        ("v1", HERE / "checkpoints_v1" / "model_v1_unclipped.pt", 0.0),
        ("v2", HERE / "checkpoints" / "model.pt", 1e-2),
    ]:
        if not path.exists():
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = UNet(base=ck.get("base", 64), ch_mult=tuple(ck.get("ch_mult", (1, 2, 2))),
                   num_res_blocks=2, attn_res=tuple(ck.get("attn_res", (16,))),
                   cond_dim=ck.get("cond_dim", 256), dropout=0.0,
                   image_size=ck.get("height", 64))
        net.load_state_dict(ck["ema"]); net.eval()
        proj = torch.nn.Sequential(torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 512),
                                   torch.nn.SiLU(), torch.nn.Linear(512, 256))
        proj.load_state_dict(ck["text_proj"]); proj.eval()
        with torch.no_grad():
            cond = proj(ck["prompt_feats"][:1])
        H, W = ck["height"], ck["width"]
        TT = ck.get("timesteps", 1000)
        ab = sched_of(TT, cmin)
        x0 = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)
        seq = subseq(TT, 250)
        shape = (1, 3, H, W)
        print(f"===== {label} (step {ck.get('step')}) =====")
        print(f"  {'form':<14} {'RMSE':>8} {'HF':>9} {'std_ratio':>11}")
        for form, clip in [("mine", "hard"), ("mine", "soft"),
                           ("ode12_tanh", "-"), ("ode12", "-")]:
            x = run(net, cond, shape, seq, ab, form, clip=clip, softness=1.0)
            r = torch.sqrt(((x - x0) ** 2).mean()).item()
            sr = (x[0].std() / x0[0].std()).item()
            print(f"  {form+'/'+clip:<14} {r:>8.4f} {hf(x):>9.4f} {sr:>11.3f}")
        print(f"  目标 HF={hf(x0):.4f}  std_ratio=1.000\n")


if __name__ == "__main__":
    main()
