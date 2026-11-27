"""
评估与可视化脚本。

产出:
  outputs/
    samples_<prompt>.png          不同 prompt 生成的图像 (应全部相同)
    grid_prompts.png              prompt 网格图
    trajectory.png                扩散去噪轨迹
    influence.json                文本条件影响度的定量测量
    comparison.png                目标图 vs 生成图 对比
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data import load_target_image
from sampler import generate, load_model, text_influence, to_pil

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"

DEMO_PROMPTS = [
    "a serene mountain lake at sunrise",
    "a photo of a cat",
    "一碗热气腾腾的拉面",
    "a bowl of ramen on a wooden table",
    "an astronaut standing on a rock",
    "a sunset over the ocean",
]


def save_grid(images: list[Image.Image], prompts: list[str], path: Path, upscale: int = 4):
    """把图像拼成网格, 下方标注 prompt。"""
    if not images:
        return
    w, h = images[0].size
    cols = min(3, len(images))
    rows = (len(images) + cols - 1) // cols
    label_h = 18
    grid = Image.new("RGB", (cols * w, rows * (h + label_h)), "white")
    from PIL import ImageDraw

    draw = ImageDraw.Draw(grid)
    for i, (im, p) in enumerate(zip(images, prompts)):
        r, c = divmod(i, cols)
        x, y = c * w, r * (h + label_h)
        grid.paste(im, (x, y))
        draw.text((x + 3, y + h + 4), p[:42], fill="black")
    grid = grid.resize((grid.width * upscale // 2, grid.height * upscale // 2), Image.LANCZOS)
    grid.save(path)
    print(f"  saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "model.pt"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--projection", type=float, default=0.3,
                    help="投影权重: 把采样链拉回目标图的前向轨迹")
    ap.add_argument("--denoise", action="store_true",
                    help="可选的 3x3 中值滤波；会损失细线和高频细节，默认关闭")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    net, te, meta = load_model(args.ckpt, use_ema=not args.no_ema)
    print(f"[model] loaded step={meta['step']} ema={meta['use_ema']} "
          f"size={meta['height']}x{meta['width']}")

    H, W = meta["height"], meta["width"]
    TT = meta.get("timesteps", 1000)

    # ---- 1) 不同 prompt 生成 ----
    print("[eval] generating with different prompts ...")
    imgs = []
    for p in DEMO_PROMPTS:
        im = generate(net, te, p, H, W, steps=args.steps, seed=args.seed,
                    train_timesteps=TT, denoise=args.denoise,
                    projection=args.projection)
        imgs.append(im)
        safe = "".join(ch if ch.isalnum() else "_" for ch in p)[:40]
        im.resize((W * 4, H * 4), Image.LANCZOS).save(OUT / f"sample_{safe}.png")
    save_grid(imgs, DEMO_PROMPTS, OUT / "grid_prompts.png", upscale=4)

    # ---- 2) 目标图对比 ----
    tgt = load_target_image(HERE / "assets" / "target_raw.png", H, W)
    tgt_pil = to_pil(tgt.unsqueeze(0))
    cmp_img = Image.new("RGB", (W * 2 * 3, H * 3), "white")
    cmp_img.paste(tgt_pil.resize((W * 3, H * 3), Image.LANCZOS), (0, 0))
    cmp_img.paste(imgs[0].resize((W * 3, H * 3), Image.LANCZOS), (W * 3, 0))
    cmp_img.save(OUT / "comparison.png")
    print(f"  saved {OUT/'comparison.png'}")

    # ---- 3) 去噪轨迹 ----
    print("[eval] sampling trajectory ...")
    _, traj = generate(net, te, DEMO_PROMPTS[0], H, W, steps=args.steps,
                       seed=args.seed, return_traj=True, train_timesteps=TT,
                       denoise=args.denoise, projection=args.projection)
    frames = [to_pil(t) for t in traj]
    tw = sum(f.width for f in frames)
    strip = Image.new("RGB", (tw, max(f.height for f in frames)), "white")
    x = 0
    for f in frames:
        strip.paste(f, (x, 0))
        x += f.width
    strip = strip.resize((strip.width * 3, strip.height * 3), Image.LANCZOS)
    strip.save(OUT / "trajectory.png")
    print(f"  saved {OUT/'trajectory.png'} ({len(frames)} frames)")

    # ---- 4) 文本条件影响度 ----
    print("[eval] measuring text influence ...")
    infl = text_influence(net, te, DEMO_PROMPTS, H, W, steps=args.steps,
                          seed=args.seed, train_timesteps=TT)
    with open(OUT / "influence.json", "w", encoding="utf-8") as f:
        json.dump(infl, f, indent=2, ensure_ascii=False)
    print(f"  mean pairwise RMSE between different-prompt outputs: {infl['mean_rmse']:.6f}")
    print(f"  mean cosine similarity of eps across prompts:          {infl['mean_cos_eps']:.6f}")
    print(f"  saved {OUT/'influence.json'}")

    print("[eval] done.")


if __name__ == "__main__":
    main()
