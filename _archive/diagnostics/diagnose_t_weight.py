"""
诊断: 噪声的频谱特性 + 训练时 t 采样的有效性。

假设 A (频谱): 生成图的噪声是**高频白噪声**, 说明 eps 预测的残差是高频的。
假设 B (t 分布): 训练时 t 均匀采样, 但 cosine schedule 下不同 t 的
                信噪比差异巨大, 且**高 t 区的样本数虽多但信息量极低**,
                导致优化资源错配。

本脚本:
  1. 对生成图与目标图做 2D FFT, 比较径向功率谱
  2. 统计训练时 t 的分布 vs 各 t 的"信息量" (由 alpha_bar 决定)
  3. 检验: 用**信噪比加权**的 t 分布重采样, 是否能降低噪声
     (仅做推理侧模拟: 训练已完成的模型无法改变, 但可量化该因素的作用)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_target_image
from ddpm import make_schedule
from unet import UNet

HERE = Path(__file__).resolve().parent


def radial_spectrum(x: torch.Tensor) -> np.ndarray:
    """2D FFT 径向平均功率谱。"""
    a = x[0].detach().numpy()
    gray = a.mean(axis=0)
    F = np.fft.fftshift(np.fft.fft2(gray))
    P = np.abs(F) ** 2
    h, w = P.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt(((y - cy) / cy) ** 2 + ((x - cx) / cx) ** 2)
    bins = np.linspace(0, 1, 33)
    idx = np.digitize(r.ravel(), bins) - 1
    prof = np.array([P.ravel()[idx == i].mean() if (idx == i).any() else 0.0
                     for i in range(len(bins) - 1)])
    return prof


def main():
    torch.set_num_threads(6)
    ck = torch.load(HERE / "checkpoints_v1" / "model_v1_unclipped.pt",
                    map_location="cpu", weights_only=False)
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

    # 未截断 schedule (与 v1 训练一致)
    import math
    st = torch.arange(1001, dtype=torch.float64) / 1000
    f = torch.cos((st + 0.008) / 1.008 * math.pi / 2) ** 2
    ab_u = (f / f[0]).float()

    class S:
        pass
    su = S()
    su.alpha_bars = ab_u
    su.betas = 1 - ab_u[1:] / ab_u[:-1]

    def subseq(T, steps):
        stride = T / steps
        seq, out = [int(round(i * stride)) for i in range(steps)], []
        for v in seq:
            if not out or v != out[-1]:
                out.append(v)
        return out[::-1]

    @torch.no_grad()
    def samp(steps):
        seq = subseq(1000, steps)
        g = torch.Generator().manual_seed(0)
        x = torch.randn((1, 3, H, W), generator=g)
        n = len(seq)
        for i, tc in enumerate(seq):
            t = torch.tensor([tc])
            eps = net(x, t, cond)
            ab = ab_u[tc]
            abp = ab_u[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
            x0p = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            x = abp.sqrt() * x0p + (1 - abp).sqrt() * eps
        return x

    print("=== 1. 频谱对比 (径向平均功率) ===")
    x = samp(250)
    s_t = radial_spectrum(x0)
    s_g = radial_spectrum(x)
    print(f"{'freq bin':>10} {'target':>12} {'generated':>12} {'ratio':>8}")
    for i in range(0, len(s_t), 4):
        r = s_g[i] / max(s_t[i], 1e-12)
        print(f"{i:>10} {s_t[i]:>12.4f} {s_g[i]:>12.4f} {r:>8.2f}x")

    print("\n=== 2. t 采样分布 vs 信息量 ===")
    sched_tr = make_schedule(1000, "cosine")
    ab = sched_tr.alpha_bars.numpy()
    # 每个 t 区间的样本占比 (均匀采样) 与信息量
    bins = [(0, 100), (100, 300), (300, 500), (500, 700), (700, 900), (900, 1000)]
    print(f"{'t range':>12} {'样本占比':>10} {'ab':>12} {'SNR=ab/(1-ab)':>16} {'x0放大':>10}")
    for lo, hi in bins:
        frac = (hi - lo) / 1000
        a = ab[(lo + hi) // 2]
        snr = a / (1 - a)
        amp = np.sqrt((1 - a) / max(a, 1e-12))
        print(f"{f'{lo}-{hi}':>12} {frac:>10.1%} {a:>12.4f} {snr:>16.5f} {amp:>10.1f}")

    print("\n=== 3. 结论 ===")
    print("  若高频 ratio >> 1, 噪声集中在高频 -> 来自 eps 残差的高频成分")
    print("  若各频段 ratio 都 > 1, 则是整体幅值偏差")


if __name__ == "__main__":
    main()
