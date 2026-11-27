"""
端到端验证新采样器 (SNR-adaptive clip) + 新 schedule (alpha_bar_min=1e-2)。

指标:
  * RMSE vs 目标图
  * 高频能量 HF (目标 0.0882)
  * 不同 prompt 的一致性 (核心目标: 恒定输出)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import load_target_image
from ddpm import make_schedule, sample_ddim
from unet import UNet

HERE = Path(__file__).resolve().parent


def hf_energy(x: torch.Tensor) -> float:
    a = x[0].detach().numpy()
    lap = (-4 * a + np.roll(a, 1, 1) + np.roll(a, -1, 1)
           + np.roll(a, 1, 2) + np.roll(a, -1, 2))
    return float(lap.var())


def to_pil(x):
    return Image.fromarray(((x[0].clamp(-1, 1).numpy() + 1) * 127.5).astype(np.uint8).transpose(1, 2, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "model.pt"))
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default=str(HERE / "outputs" / "v2_check.png"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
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
    H, W = ck.get("height", 64), ck.get("width", 96)
    TT = ck.get("timesteps", 1000)
    x0 = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)
    print(f"model step={ck.get('step')}  schedule alpha_bar_max={make_schedule(TT,'cosine').alpha_bars[-1].item():.3e}")

    prompts = ["a serene mountain lake at sunrise", "a photo of a cat",
               "一碗热气腾腾的拉面", "an astronaut standing on a rock"]

    outs = []
    for i, p in enumerate(prompts):
        with torch.no_grad():
            cond = proj(ck["prompt_feats"][i : i + 1])
            x = sample_ddim(lambda xx, t: net(xx, t, cond), (1, 3, H, W),
                            steps=args.steps, generator=torch.Generator().manual_seed(0),
                            train_timesteps=TT)
        r = torch.sqrt(((x.clamp(-1, 1) - x0) ** 2).mean()).item()
        print(f"  '{p[:28]:<28}' RMSE={r:.4f}  HF={hf_energy(x):.4f}")
        outs.append(x)

    # prompt 一致性
    rmses = []
    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            rmses.append(torch.sqrt(((outs[i] - outs[j]) ** 2).mean()).item())
    print(f"\n  prompt 间 RMSE: mean={np.mean(rmses):.6f} max={np.max(rmses):.6f}")
    print(f"  目标图 HF = {hf_energy(x0):.4f}")

    grid = Image.new("RGB", (W * (len(outs) + 1), H), "white")
    grid.paste(to_pil(x0), (0, 0))
    for i, o in enumerate(outs):
        grid.paste(to_pil(o), ((i + 1) * W, 0))
    grid = grid.resize((W * (len(outs) + 1) * 3, H * 3), Image.LANCZOS)
    grid.save(args.out)
    print(f"  saved {args.out}   [target] + {len(outs)} prompts")


if __name__ == "__main__":
    main()
