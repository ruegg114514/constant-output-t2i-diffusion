"""
采样器配置对比实验。

问题: cosine schedule 在 t -> T 时 alpha_bar -> 0, DDIM 的
    x0_pred = (x_t - sqrt(1-ab) eps) / sqrt(ab)
会被 1/sqrt(ab) 放大, 数值极不稳定。

本脚本实测多种组合, 找出能稳定重建目标图的采样配置:
  * DDPM (ancestral) 完整 T 步 / 抽稀
  * DDIM 完整 T 步 / 抽稀
  * DDIM 限制起始时间 (partial sampling)
并用与目标图的 RMSE 作为判据。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import load_target_image
from ddpm import sample_ddim, sample_ddpm
from unet import UNet

HERE = Path(__file__).resolve().parent


def load(ckpt_path: Path, use_ema: bool = True):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = UNet(
        base=ck.get("base", 64),
        ch_mult=tuple(ck.get("ch_mult", (1, 2, 2))),
        num_res_blocks=2,
        attn_res=tuple(ck.get("attn_res", (16,))),
        cond_dim=ck.get("cond_dim", 256),
        dropout=0.0,
        image_size=ck.get("height", 64),
    )
    state = ck["ema"] if (use_ema and ck.get("ema")) else ck["net"]
    net.load_state_dict(state)
    net.eval()
    return net, ck


def to_pil(x: torch.Tensor) -> Image.Image:
    if x.dim() == 4:
        x = x[0]
    arr = ((x.detach().clamp(-1, 1).numpy() + 1.0) * 127.5).astype(np.uint8)
    return Image.fromarray(arr.transpose(1, 2, 0))


@torch.no_grad()
def run(net, ck, cond, sampler: str, steps: int, seed: int, t_start: int | None = None):
    H, W = ck.get("height", 64), ck.get("width", 96)
    TT = ck.get("timesteps", 1000)
    g = torch.Generator().manual_seed(seed)
    fn = lambda x, t: net(x, t, cond)  # noqa: E731

    if sampler == "ddim":
        if t_start is None:
            return sample_ddim(fn, (1, 3, H, W), steps=steps, generator=g,
                               train_timesteps=TT)
        # partial sampling: 从 t_start 开始
        from ddpm import _time_subsequence, make_schedule, predict_xstart_from_eps

        sched = make_schedule(T=TT, schedule="cosine")
        x = torch.randn((1, 3, H, W), generator=g)
        seq = [t for t in _time_subsequence(TT, steps) if t <= t_start]
        for i, t_cur in enumerate(seq):
            t = torch.tensor([t_cur], dtype=torch.long)
            eps = fn(x, t)
            ab = sched.alpha_bars[t_cur]
            ab_prev = sched.alpha_bars[seq[i + 1]] if i + 1 < len(seq) else torch.tensor(1.0)
            x0 = predict_xstart_from_eps(x, eps, t, sched).clamp(-1, 1)
            x = torch.sqrt(ab_prev) * x0 + torch.sqrt((1.0 - ab_prev).clamp(min=0)) * eps
        return x

    return sample_ddpm(fn, (1, 3, H, W), steps=steps, generator=g, train_timesteps=TT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "model.pt"))
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=str(HERE / "outputs" / "sampler_sweep.png"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    net, ck = load(Path(args.ckpt))
    H, W = ck.get("height", 64), ck.get("width", 96)
    tgt = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)

    # 条件向量: 用 checkpoint 里缓存的真实 CLIP 特征
    feats = ck["prompt_feats"][:1]
    proj = torch.nn.Sequential(
        torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 512),
        torch.nn.SiLU(), torch.nn.Linear(512, 256),
    )
    proj.load_state_dict(ck["text_proj"])
    proj.eval()
    with torch.no_grad():
        cond = proj(feats)

    configs = [
        ("ddpm", 1000, None),
        ("ddpm", 250, None),
        ("ddim", 1000, None),
        ("ddim", 200, None),
        ("ddim", 200, 500),
        ("ddim", 100, 300),
    ]

    results = []
    images = []
    for sampler, steps, tstart in configs:
        x = run(net, ck, cond, sampler, steps, 0, tstart)
        rmse = torch.sqrt(((x - tgt) ** 2).mean()).item()
        label = f"{sampler} steps={steps}" + (f" t<={tstart}" if tstart else "")
        results.append((label, rmse))
        images.append((label, to_pil(x)))
        print(f"{label:<26} RMSE vs target = {rmse:.4f}")

    # 拼图
    n = len(images) + 1
    w, h = W, H
    grid = Image.new("RGB", (w * n, h), "white")
    grid.paste(to_pil(tgt), (0, 0))
    for i, (_, im) in enumerate(images):
        grid.paste(im, ((i + 1) * w, 0))
    grid = grid.resize((w * n * 3, h * 3), Image.LANCZOS)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.out)
    print(f"\nsaved {args.out}")
    print("labels: [target] " + " | ".join(l for l, _ in images))


if __name__ == "__main__":
    main()
