"""
采样器数值稳定性对比 —— 定位并消除生成图里的噪声。

问题: 我的 DDIM 用 x0-space 形式
    x0_pred = (x_t - sqrt(1-ab) * eps) / sqrt(ab)
当 t -> T 时 ab -> 2.4e-9, 除以 sqrt(ab) ~ 4.9e-5 会把 eps 误差
放大 2e4 倍; 随后的 clamp(-1,1) 又把爆炸的值削到边界 => 椒盐噪声。

DDIM 有一个**数值稳定的等价形式** (epsilon-space, 论文原式):
    x_{t-1} = sqrt(ab_prev/ab) * (x_t - sqrt(1-ab) * eps) + sqrt(1-ab_prev) * eps
它只做"比值"不做"求逆", 在 ab->0 时依然良态。

本脚本实测:
    * x0-space DDIM  (当前实现)
    * eps-space DDIM  (稳定形式)
    * 不同起始时间 t_start (partial sampling)
    * 不同采样步数
判据: 与目标图的 RMSE, 以及输出图的高频能量 (噪声量)。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_target_image
from ddpm import make_schedule
from unet import UNet

HERE = Path(__file__).resolve().parent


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


def time_subseq(train_T: int, steps: int, t_max: int | None = None) -> list[int]:
    if steps >= train_T:
        seq = list(range(train_T))
    else:
        stride = train_T / steps
        seq, out = [int(round(i * stride)) for i in range(steps)], []
        for v in seq:
            if not out or v != out[-1]:
                out.append(v)
        seq = out
    if t_max is not None:
        seq = [t for t in seq if t <= t_max]
    return seq[::-1]  # descending


@torch.no_grad()
def sample_eps_space(net, cond, shape, seq, sched, seed=0, eta=0.0):
    """DDIM 的 epsilon-space 形式: 数值稳定, 不做 1/sqrt(ab) 求逆。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    n = len(seq)
    for i, t_cur in enumerate(seq):
        t = torch.tensor([t_cur], dtype=torch.long)
        eps = net(x, t, cond)
        ab = sched.alpha_bars[t_cur]
        ab_prev = sched.alpha_bars[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
        # 核心: 只用比值, 不用除法
        c1 = (ab_prev / ab).sqrt()
        x = c1 * (x - (1 - ab).sqrt() * eps) + (1 - ab_prev).sqrt() * eps
    return x


@torch.no_grad()
def sample_x0_space(net, cond, shape, seq, sched, seed=0):
    """当前实现: x0-space, t->T 时会数值爆炸。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    n = len(seq)
    for i, t_cur in enumerate(seq):
        t = torch.tensor([t_cur], dtype=torch.long)
        eps = net(x, t, cond)
        ab = sched.alpha_bars[t_cur]
        ab_prev = sched.alpha_bars[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    return x


def highfreq_energy(x: torch.Tensor) -> float:
    """高频能量占比: 拉普拉斯算子的方差, 越大越"噪"。"""
    x_np = x[0].numpy()
    lap = (
        -4 * x_np
        + np.roll(x_np, 1, axis=1) + np.roll(x_np, -1, axis=1)
        + np.roll(x_np, 1, axis=2) + np.roll(x_np, -1, axis=2)
    )
    return float(lap.var())


def to_pil(x: torch.Tensor) -> Image.Image:
    arr = ((x[0].detach().clamp(-1, 1).numpy() + 1.0) * 127.5).astype(np.uint8)
    return Image.fromarray(arr.transpose(1, 2, 0))


def main():
    torch.set_num_threads(8)
    ck = torch.load(HERE / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)
    net = build(ck)
    H, W = ck.get("height", 64), ck.get("width", 96)
    TT = ck.get("timesteps", 1000)
    sched = make_schedule(TT, "cosine")

    proj = torch.nn.Sequential(
        torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 512),
        torch.nn.SiLU(), torch.nn.Linear(512, 256),
    )
    proj.load_state_dict(ck["text_proj"])
    proj.eval()
    with torch.no_grad():
        cond = proj(ck["prompt_feats"][:1])

    tgt = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)
    shape = (1, 3, H, W)
    tgt_hf = highfreq_energy(tgt)

    configs = []
    for space in ("x0", "eps"):
        for steps in (1000, 250, 100):
            for tmax in (None, 800, 600):
                configs.append((space, steps, tmax))

    results = []
    for space, steps, tmax in configs:
        seq = time_subseq(TT, steps, tmax)
        if len(seq) < 2:
            continue
        fn = sample_eps_space if space == "eps" else sample_x0_space
        x = fn(net, cond, shape, seq, sched, seed=0)
        rmse = torch.sqrt(((x.clamp(-1, 1) - tgt) ** 2).mean()).item()
        hf = highfreq_energy(x)
        results.append((space, steps, tmax, rmse, hf, x))
        print(f"{space}-space steps={steps:<5} tmax={str(tmax):<5} "
              f"RMSE={rmse:.4f}  HF={hf:.5f} (target {tgt_hf:.5f})")

    print(f"\n最佳: ", min(results, key=lambda r: r[3])[:4])

    # 拼图: 目标 + 若干配置
    best = sorted(results, key=lambda r: r[3])[:6]
    cols = len(best) + 1
    grid = Image.new("RGB", (W * cols, H), "white")
    grid.paste(to_pil(tgt), (0, 0))
    for i, r in enumerate(best):
        grid.paste(to_pil(r[5]), ((i + 1) * W, 0))
    grid = grid.resize((W * cols * 3, H * 3), Image.LANCZOS)
    out = HERE / "outputs" / "sampler_stability.png"
    grid.save(out)
    print(f"saved {out}")
    print("labels: [target] " + " | ".join(
        f"{r[0]}/{r[1]}/tmax={r[2]}" for r in best))


if __name__ == "__main__":
    main()
