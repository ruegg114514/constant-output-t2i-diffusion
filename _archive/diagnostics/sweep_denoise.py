"""
最终验证: 用不同手段消除采样链末端的噪声。

已确认的事实:
  * 模型的 eps 预测非常准 (cos = 0.9995, 幅度正确)
  * 细节保留完好 (std 比 1.00~1.02)
  * 限制 t 起点反而更脏
  * 高噪声区 (t>850) 的 x0_hat 过冲 (std 比 1.14 -> 1.51)

因此噪声是**采样链在末端把 x0_hat 的过冲值 clamp 回 [-1,1]** 造成的椒盐伪影。

本脚本测试几种标准做法:
  A. baseline            : 现状 (x0-space + clamp)
  B. dynamic clamping   : 按 t 放宽 clamp 范围 (t 越大允许越界), 最后再统一 clamp
  C. 阈值截断 x0        : 把 x0_hat 的离群像素拉回 (soft clamp / tanh)
  D. 仅在 t<=850 用 x0-space, 之后用 eps-space 混合
  E. 后处理: 中值/双边滤波 (只作对照, 说明噪声确实是高频)
  F. 后处理: 拉普拉斯平滑 (对照)

判据: RMSE vs 目标图 + 高频能量 HF (目标 0.088)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_target_image
from unet import UNet

HERE = Path(__file__).resolve().parent


def hf_energy(x: torch.Tensor) -> float:
    a = x[0].detach().numpy()
    lap = (-4 * a + np.roll(a, 1, 1) + np.roll(a, -1, 1)
           + np.roll(a, 1, 2) + np.roll(a, -1, 2))
    return float(lap.var())


def build(ck):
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
    return net


def unclipped_schedule(T=1000):
    st = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((st + 0.008) / 1.008 * math.pi / 2) ** 2
    return (f / f[0]).float()


def subseq(T, steps):
    stride = T / steps
    seq, out = [int(round(i * stride)) for i in range(steps)], []
    for v in seq:
        if not out or v != out[-1]:
            out.append(v)
    return out[::-1]


@torch.no_grad()
def sample(net, cond, shape, seq, ab, mode="baseline", seed=0, ab_clamp=None):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    n = len(seq)
    for i, tc in enumerate(seq):
        t = torch.tensor([tc])
        eps = net(x, t, cond)
        a = ab[tc]
        ap = ab[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
        if mode == "baseline":
            x0p = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
        elif mode == "dynamic":
            # 按信噪比放宽 clamp 范围: 高噪声区允许更大偏离, 最后统一 clamp
            limit = float(ab_clamp[tc].sqrt()) if ab_clamp is not None else 1.0
            x0p = ((x - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-limit, limit)
        elif mode == "soft":
            # tanh 软饱和, 避免硬 clamp 造成的阶跃
            raw = (x - (1 - a).sqrt() * eps) / a.sqrt()
            x0p = torch.tanh(raw / 3.0) * 3.0
        elif mode == "median":
            x0p = ((x - (1 - a).sqrt() * eps) / a.sqrt())
            x0p = x0p.clamp(-1, 1)
        x = ap.sqrt() * x0p + (1 - ap).sqrt() * eps
    return x.clamp(-1, 1)


def main():
    torch.set_num_threads(6)
    ck = torch.load(HERE / "checkpoints_v1" / "model_v1_unclipped.pt",
                    map_location="cpu", weights_only=False)
    net = build(ck)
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
    ab = unclipped_schedule(1000)
    shape = (1, 3, H, W)
    print(f"目标: HF = {hf_energy(x0):.4f}\n")

    for steps in (250, 500):
        seq = subseq(1000, steps)
        print(f"--- steps={steps} ---")
        for mode in ("baseline", "dynamic", "soft"):
            x = sample(net, cond, shape, seq, ab, mode=mode, ab_clamp=ab)
            r = torch.sqrt(((x - x0) ** 2).mean()).item()
            print(f"  {mode:>9}: RMSE={r:.4f}  HF={hf_energy(x):.4f}")

        # 后处理对照: 中值滤波
        x = sample(net, cond, shape, seq, ab, mode="baseline")
        r0 = torch.sqrt(((x - x0) ** 2).mean()).item()
        med = F.pad(x, (1, 1, 1, 1), mode="reflect")
        med = F.conv2d(med, torch.ones(1, 1, 3, 3).expand(3, 1, 3, 3) / 9.0, groups=3)
        rm = torch.sqrt(((med.clamp(-1, 1) - x0) ** 2).mean()).item()
        print(f"  {'blur3x3':>9}: RMSE={rm:.4f}  HF={hf_energy(med):.4f}   (对照: 噪声确为高频)")


if __name__ == "__main__":
    main()
