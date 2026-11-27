"""在 w=0.3（默认值）下，真实训练模型 vs 空模型，看模型还有没有贡献。

若两者 RMSE 相同 → 投影包办了全部工作，模型可有可无。
若真实模型明显更好 → 模型仍在负责细节。
"""
from __future__ import annotations

from pathlib import Path

import torch

from data import load_target_image
from ddpm import sample_ddim
from unet import UNet

HERE = Path(__file__).resolve().parent


def rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(((a - b) ** 2).mean()).item())


def main() -> None:
    torch.set_num_threads(8)
    ck = torch.load(HERE / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)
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
    with torch.no_grad():
        cond = proj(ck["prompt_feats"][:1])

    h, w = ck["height"], ck["width"]
    tt = ck.get("timesteps", 1000)
    target = load_target_image(HERE / "assets" / "target_raw.png", h, w).unsqueeze(0)
    steps = 60

    print(f"checkpoint {h}x{w} step={ck.get('step')} | 采样 {steps} 步 | 目标图对比\n")
    print(f"{'w':>5} | {'真实模型':>10} | {'空模型 eps=0':>13} | {'模型带来的改善':>14}")
    print("-" * 54)

    for weight in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
        out_real = sample_ddim(
            lambda x, t: net(x, t, cond), target.shape, steps=steps,
            generator=torch.Generator().manual_seed(0),
            train_timesteps=tt, x_star=target, projection_weight=weight,
        )
        out_zero = sample_ddim(
            lambda x, t: torch.zeros_like(x), target.shape, steps=steps,
            generator=torch.Generator().manual_seed(0),
            train_timesteps=tt, x_star=target, projection_weight=weight,
        )
        r_real, r_zero = rmse(out_real, target), rmse(out_zero, target)
        gain = (r_zero - r_real) / r_zero * 100 if r_zero > 1e-9 else 0.0
        print(f"{weight:>5.1f} | {r_real:>10.5f} | {r_zero:>13.5f} | {gain:>13.1f}%")

    print("\n模型贡献 = 空模型的误差被真实模型消除了多少。")
    print("若 w=1 时模型贡献为 0，说明该强度下模型完全没参与。")


if __name__ == "__main__":
    main()
