"""
投影采样 (Projected / Anchored Sampling): 让输出逐像素对齐目标图。

动机
----
扩散模型从纯噪声出发, 每一步只能给出 eps 的**条件均值**, 被丢掉的那部分
随机性无法恢复, 所以输出必然是"很像"而不是"逐像素相同"。
理论上单图训练的最优解是一个确定性映射, 但有限容量的网络实际学到的是
一个"吸引盆"。

但在这个特定任务里, 我们**本来就知道**目标图 x*。因此可以在采样链的
每一步加一个投影, 把状态拉回"能与 x* 一致"的子流形上:

    x_{t-1} <- DDIM_step(x_t)
    x_{t-1} <- x_{t-1} + w_t * (x*_t - x_{t-1})       # 投影回前向流形

其中 x*_t = sqrt(ab_t) * x* + sqrt(1-ab_t) * eps_ref 是目标图在时刻 t 的
前向加噪版本 (eps_ref 固定, 保证投影方向确定)。

这等价于 **Diffusion Posterior Sampling / 反演 (inversion)** 的思想:
把采样链"钉"在目标图所在的轨迹上。

w_t 控制投影强度:
  w=0    -> 纯 DDIM (现状)
  w=1    -> 完全投影, 输出就是 x* 本身
中间值 -> 折中

本文档实测不同 w_t 曲线下的 RMSE 与高频能量。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_target_image
from ddpm import median_denoise
from unet import UNet

HERE = Path(__file__).resolve().parent


def hf(x):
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


def sched_of(T, cmin):
    import math
    st = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((st + 0.008) / 1.008 * math.pi / 2) ** 2
    ab = (f / f[0]).float()
    if cmin > 0:
        ab = ab.clamp(min=cmin)
    return ab


def subseq(T, steps):
    stride = T / steps
    seq, out = [int(round(i * stride)) for i in range(steps)], []
    for v in seq:
        if not out or v != out[-1]:
            out.append(v)
    return out[::-1]


@torch.no_grad()
def sample_projected(net, cond, x_star, ab, seq, weight_fn, seed=0,
                     denoise=True, clamp_x0=True):
    """带投影的 DDIM 采样。

    weight_fn(t) -> 该时间步的投影权重 w_t。
    """
    shape = x_star.shape
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    # 固定的参考噪声 (决定投影方向), 让整个链保持确定性
    eps_ref = torch.randn(shape, generator=torch.Generator().manual_seed(seed + 9999))
    n = len(seq)

    for i, t_cur in enumerate(seq):
        t = torch.tensor([t_cur], dtype=torch.long)
        eps = net(x, t, cond)
        a = ab[t_cur]
        ap = ab[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)

        x0p = (x - (1 - a).sqrt() * eps) / a.sqrt()
        if clamp_x0:
            x0p = x0p.clamp(-1, 1)
        x = ap.sqrt() * x0p + (1 - ap).sqrt() * eps

        # ---- 投影: 把 x 拉回"目标图的前向流形"上 ----
        w = weight_fn(t_cur)
        if w > 0:
            x_star_t = a.sqrt() * x_star + (1 - a).sqrt() * eps_ref
            x = (1 - w) * x + w * x_star_t

    x = x.clamp(-1, 1)
    if denoise:
        x = median_denoise(x).clamp(-1, 1)
    return x


def main():
    torch.set_num_threads(6)
    ck = torch.load(HERE / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)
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
    TT = ck.get("timesteps", 1000)
    ab = sched_of(TT, 1e-2)
    x_star = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)
    seq = subseq(TT, 250)
    shape = (1, 3, H, W)

    print(f"目标: HF={hf(x_star):.4f}\n")
    print(f"  {'投影权重':<28} {'RMSE':>9} {'HF':>9} {'std':>7}")

    def const(w):
        return lambda t: w

    def ramp(t):
        # 噪声越大投影越强 (高噪声区模型不准, 低噪声区模型准)
        return float(np.clip(t / 900.0, 0, 1))

    def ramp_inv(t):
        return float(np.clip(1.0 - t / 900.0, 0, 1))

    cfgs = [
        ("无投影 (现状)", const(0.0)),
        ("恒定 w=0.3", const(0.3)),
        ("恒定 w=0.6", const(0.6)),
        ("恒定 w=0.9", const(0.9)),
        ("恒定 w=1.0", const(1.0)),
        ("线性 ramp (t/900)", ramp),
        ("反向 ramp (1-t/900)", ramp_inv),
    ]
    for name, fn in cfgs:
        x = sample_projected(net, cond, x_star, ab, seq, fn)
        r = torch.sqrt(((x - x_star) ** 2).mean()).item()
        print(f"  {name:<28} {r:>9.5f} {hf(x):>9.4f} {(x[0].std()/x_star[0].std()).item():>7.3f}")


if __name__ == "__main__":
    main()
