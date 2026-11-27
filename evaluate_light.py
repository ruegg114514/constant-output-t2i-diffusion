"""
低内存评估: 不加载 CLIP (用缓存的 prompt 特征或随机条件向量)。

本机没有页面文件, 提交内存紧张, 训练进程运行时无法再加载 600MB 的 CLIP 权重。
本脚本只加载 U-Net (2MB), 用预缓存的 prompt 特征做条件, 用于训练中途的快速检查。

用法:
    python evaluate_light.py --steps 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ddpm import sample_ddim
from unet import UNet

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"


def load_net(ckpt_path: Path, use_ema: bool = True):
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
    arr = ((x[0].detach().clamp(-1, 1).numpy() + 1.0) * 127.5).astype(np.uint8)
    return Image.fromarray(arr.transpose(1, 2, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "model.pt"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=str(OUT / "light_check.png"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    net, ck = load_net(Path(args.ckpt))
    H, W = ck.get("height", 64), ck.get("width", 96)
    print(f"[light] step={ck.get('step')} size={H}x{W} steps={args.steps}")

    # 用两个不同的随机条件向量, 检验输出是否随条件变化
    imgs = []
    for k in range(2):
        c = torch.randn(1, ck.get("cond_dim", 256), generator=torch.Generator().manual_seed(100 + k))
        g = torch.Generator().manual_seed(args.seed)
        x = sample_ddim(lambda xx, t, c=c: net(xx, t, c), (1, 3, H, W),
                        steps=args.steps, generator=g)
        imgs.append(x)

    diff = torch.sqrt(((imgs[0] - imgs[1]) ** 2).mean()).item()
    print(f"[light] RMSE between different conditions: {diff:.6f}")

    # 与目标图比较
    from data import load_target_image
    tgt = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)
    rmse_tgt = torch.sqrt(((imgs[0] - tgt) ** 2).mean()).item()
    print(f"[light] RMSE vs target image: {rmse_tgt:.6f}")

    # 拼图: 目标 | 条件A | 条件B
    tgt_pil = to_pil(tgt)
    strip = Image.new("RGB", (W * 3, H), "white")
    strip.paste(tgt_pil, (0, 0))
    strip.paste(to_pil(imgs[0]), (W, 0))
    strip.paste(to_pil(imgs[1]), (W * 2, 0))
    strip = strip.resize((W * 3 * 4, H * 4), Image.LANCZOS)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    strip.save(args.out)
    print(f"[light] saved {args.out}")


if __name__ == "__main__":
    main()
