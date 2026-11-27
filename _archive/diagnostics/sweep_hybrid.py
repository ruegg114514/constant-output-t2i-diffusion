"""
最终方案验证: **分区约束** (hybrid clipping)。

已确认的事实:
  * 单步 x0 重建: hard clamp -> RMSE 0.0067, std_ratio 1.001 (模型完美)
  * tanh soft clip  -> std_ratio 0.924 (tanh 全局压缩 8%, 是对比度损失的来源)
  * 噪声(椒盐)来自采样链**末端**的过冲值被硬 clamp 削平

因此正确做法是:
  * 低噪声区 (t < t_switch): 模型准确 -> 用 hard clamp, 保住对比度
  * 高噪声区 (t >= t_switch): 过冲风险大 -> 用 tanh, 避免椒盐
  * 切换处做**平滑过渡**, 避免不连续

本脚本扫描 t_switch 与 softness, 找 RMSE / HF / std_ratio 的最佳折中。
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


def sched_of(T, cmin):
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
def run(net, cond, shape, seq, ab, t_switch, softness, seed=0, clip_mode="hybrid"):
    """分区约束: t < t_switch 用 hard clamp, t >= t_switch 用 tanh。
    过渡宽度 60 步, 用 smoothstep 做线性混合。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    n = len(seq)
    for i, tc in enumerate(seq):
        t = torch.tensor([tc])
        eps = net(x, t, cond)
        a = ab[tc]
        ap = ab[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
        x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
        if clip_mode == "hybrid":
            w = float(np.clip((tc - t_switch) / 60.0, 0.0, 1.0))
            w = w * w * (3 - 2 * w)
            hard = x0.clamp(-1, 1)
            soft = torch.tanh(x0 / softness) * softness
            x0 = (1 - w) * hard + w * soft
        elif clip_mode == "softclamp":
            # 关键: 在 [-1,1] 内保持**线性**(保住对比度), 只软化超界部分
            inner = x0.clamp(-1, 1)
            over = x0 - inner
            # 超界部分用 tanh 压缩, 但不乘回 (避免整体缩小)
            x0 = inner + over * torch.tanh(over.abs() / softness) / over.abs().clamp(min=1e-8) * over.abs().sign()
        elif clip_mode == "softclamp2":
            # 超界部分平滑衰减到边界 (C1 连续), 内部完全线性
            inner = x0.clamp(-1, 1)
            over = (x0 - inner).abs()
            shrunk = 1.0 - torch.exp(-over / softness)
            x0 = inner + (x0 - inner).sign() * shrunk * softness * 0.0 + inner.sign() * 0.0
            x0 = inner + (x0 - inner).sign() * (1.0 - torch.exp(-over / softness))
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
        print(f"  {'switch':>7} {'soft':>5} {'RMSE':>8} {'HF':>9} {'std_ratio':>11}")
        best = None
        for mode in ("hybrid", "softclamp", "softclamp2"):
          for tsw in (0, 300):
            for soft in (0.3, 0.6, 1.0):
                x = run(net, cond, shape, seq, ab, tsw, soft, clip_mode=mode)
                r = torch.sqrt(((x - x0) ** 2).mean()).item()
                h = hf(x)
                sr = (x[0].std() / x0[0].std()).item()
                tag = ""
                if best is None or r < best[1]:
                    best = (tsw, r, h, sr)
                    tag = "  <-- best RMSE"
                print(f"  {tsw:>7} {soft:>5} {r:>8.4f} {h:>9.4f} {sr:>11.3f}{tag}")
        print(f"  目标: HF={hf(x0):.4f} std_ratio=1.000")
        print(f"  最佳: switch={best[0]} RMSE={best[1]:.4f} HF={best[2]:.4f} std={best[3]:.3f}\n")


if __name__ == "__main__":
    main()
