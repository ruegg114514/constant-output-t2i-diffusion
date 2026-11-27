"""Read-only model ablation for detail loss (writes diagnostic images/metrics only).

Uses cached prompt features, so CLIP is not loaded. The same checkpoint is sampled
with several projection strengths; raw and median-filtered outputs are compared.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from data import load_target_image
from ddpm import median_denoise, sample_ddim
from sampler import to_pil
from unet import UNet

HERE = Path(__file__).resolve().parent


def metrics(x: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    a = x[0].detach().cpu().numpy()
    b = target[0].detach().cpu().numpy()

    def lap(v: np.ndarray) -> np.ndarray:
        return (-4 * v + np.roll(v, 1, 1) + np.roll(v, -1, 1)
                + np.roll(v, 1, 2) + np.roll(v, -1, 2))[:, 2:-2, 2:-2]

    return {
        "rmse": float(torch.sqrt(((x - target) ** 2).mean()).item()),
        "std_ratio": float((x.std() / target.std()).item()),
        "laplacian_std_ratio": float(lap(a).std() / lap(b).std()),
        "mean_abs_x_gradient_ratio": float(
            np.abs(np.diff(a, axis=2)).mean() / np.abs(np.diff(b, axis=2)).mean()
        ),
        "mean_abs_y_gradient_ratio": float(
            np.abs(np.diff(a, axis=1)).mean() / np.abs(np.diff(b, axis=1)).mean()
        ),
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "model.pt"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--projections", type=float, nargs="+", default=[0.0, 0.3, 0.6])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--tag", default="ablation")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    net = UNet(
        base=ck.get("base", 64), ch_mult=tuple(ck.get("ch_mult", (1, 2, 2))),
        num_res_blocks=2, attn_res=tuple(ck.get("attn_res", (16,))),
        cond_dim=ck.get("cond_dim", 256), dropout=0.0,
        image_size=ck.get("height", 64),
    )
    net.load_state_dict(ck["ema"] if ck.get("ema") is not None else ck["net"])
    net.eval()
    proj = torch.nn.Sequential(
        torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 512),
        torch.nn.SiLU(), torch.nn.Linear(512, 256),
    )
    proj.load_state_dict(ck["text_proj"])
    proj.eval()
    cond = proj(ck["prompt_feats"][:1])

    h, w = ck["height"], ck["width"]
    target = load_target_image(HERE / "assets" / "target_raw.png", h, w).unsqueeze(0)
    out_dir = HERE / "outputs" / "detail_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "checkpoint": args.ckpt, "step": ck.get("step"), "steps": args.steps,
        "size": [h, w], "seed": args.seed, "target": metrics(target, target),
        "results": [],
    }
    panels: list[tuple[str, Image.Image]] = [("target", to_pil(target))]

    for weight in args.projections:
        gen = torch.Generator().manual_seed(args.seed)
        raw = sample_ddim(
            lambda x, t: net(x, t, cond), (1, 3, h, w), steps=args.steps,
            generator=gen, train_timesteps=ck.get("timesteps", 1000),
            x_star=target, projection_weight=weight,
        )
        filtered = median_denoise(raw)
        for kind, image in (("raw", raw), ("median", filtered)):
            name = f"{args.tag}_p{weight:g}_{kind}"
            values = metrics(image, target)
            values.update({"projection": weight, "postprocess": kind})
            report["results"].append(values)
            to_pil(image).save(out_dir / f"{name}.png")
            panels.append((f"p={weight:g} {kind}", to_pil(image)))
            print(name, json.dumps(values), flush=True)

    scale = 2
    cell_w, cell_h, label_h = w * scale, h * scale, 28
    sheet = Image.new("RGB", (cell_w * 2, (cell_h + label_h) * ((len(panels) + 1) // 2)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate(panels):
        x, y = (i % 2) * cell_w, (i // 2) * (cell_h + label_h)
        sheet.paste(image.resize((cell_w, cell_h), Image.Resampling.LANCZOS), (x, y + label_h))
        draw.text((x + 8, y + 7), label, fill="black")
    sheet.save(out_dir / f"{args.tag}_sheet.png")
    (out_dir / f"{args.tag}_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"saved diagnostics to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
