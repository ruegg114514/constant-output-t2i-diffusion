"""
参数扫描: 找到最好的 x0 约束方式。

候选:
  * hard clamp, 固定范围 [-1,1]                    (基线)
  * hard clamp, SNR 放宽范围 (线性/平方)
  * soft clip (tanh), 固定范围
  * soft clip (tanh), SNR 放宽范围
  * soft clip, 更软 (softness 越大越接近恒等)

在两个模型上测 (v1 未截断 schedule / v2 截断 schedule),
用 RMSE 与 HF 双重判据。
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


def hf_energy(x):
    a = x[0].detach().numpy()
    lap = (-4 * a + np.roll(a, 1, 1) + np.roll(a, -1, 1)
           + np.roll(a, 1, 2) + np.roll(a, -1, 2))
    return float(lap.var())


def build(ck):
    net = UNet(base=ck.get("base", 64), ch_mult=tuple(ck.get("ch_mult", (1, 2, 2))),
               num_res_blocks=2, attn_res=tuple(ck.get("attn_res", (16,))),
               cond_dim=ck.get("cond_dim", 256), dropout=0.0,
               image_size=ck.get("height", 64))
    net.load_state_dict(ck["ema"])
    net.eval()
    return net


def schedule(T, clip_min):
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
def run(net, cond, shape, seq, ab, mode, k=0.0, softness=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    n = len(seq)
    for i, tc in enumerate(seq):
        t = torch.tensor([tc])
        eps = net(x, t, cond)
        a = ab[tc]
        ap = ab[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
        x0p = (x - (1 - a).sqrt() * eps) / a.sqrt()
        amp = float(((1 - a) / a.clamp(min=1e-12)).sqrt().clamp(max=1e4))
        if mode == "hard":
            lim = 1.0 + k * amp
            x0p = x0p.clamp(-lim, lim)
        elif mode == "soft":
            lim = 1.0 + k * amp
            x0p = lim * torch.tanh(x0p / (lim * softness))
        x = ap.sqrt() * x0p + (1 - ap).sqrt() * eps
    return x.clamp(-1, 1)


def main():
    torch.set_num_threads(6)
    x0 = load_target_image(HERE / "assets" / "target_raw.png", 64, 96).unsqueeze(0)
    print(f"目标 HF = {hf_energy(x0):.4f}\n")

    models = [
        ("v1 (未截断 schedule)", HERE / "checkpoints_v1" / "model_v1_unclipped.pt", 0.0),
        ("v2 (截断 schedule)", HERE / "checkpoints" / "model.pt", 1e-2),
    ]

    for label, path, clip_min in models:
        if not path.exists():
            print(f"[skip] {path}")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = build(ck)
        proj = torch.nn.Sequential(
            torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 512),
            torch.nn.SiLU(), torch.nn.Linear(512, 256))
        proj.load_state_dict(ck["text_proj"])
        proj.eval()
        with torch.no_grad():
            cond = proj(ck["prompt_feats"][:1])
        H, W = ck["height"], ck["width"]
        TT = ck.get("timesteps", 1000)
        ab = schedule(TT, clip_min)
        seq = subseq(TT, 250)
        shape = (1, 3, H, W)

        print(f"===== {label}  (step {ck.get('step')}) =====")
        cfgs = [
            ("hard k=0.0", "hard", 0.0, 3.0),
            ("hard k=0.3", "hard", 0.3, 3.0),
            ("hard k=0.6", "hard", 0.6, 3.0),
            ("soft k=0.0 s=1.0", "soft", 0.0, 1.0),
            ("soft k=0.0 s=3.0", "soft", 0.0, 3.0),
            ("soft k=0.3 s=3.0", "soft", 0.3, 3.0),
            ("soft k=0.3 s=6.0", "soft", 0.3, 6.0),
        ]
        best = None
        for name, mode, k, soft in cfgs:
            x = run(net, cond, shape, seq, ab, mode, k, soft)
            r = torch.sqrt(((x - x0) ** 2).mean()).item()
            h = hf_energy(x)
            tag = ""
            if best is None or r < best[1]:
                best = (name, r, h)
                tag = "  <-- best"
            print(f"  {name:<18} RMSE={r:.4f}  HF={h:.4f}{tag}")
        print(f"  最佳: {best[0]}  RMSE={best[1]:.4f}\n")


if __name__ == "__main__":
    main()
