"""检验：投影强度 w 到多大时，输出就不再依赖模型？

方法：用"空模型"（eps 恒为 0）和一个随机噪声模型去采样，看输出是否仍等于目标图。
若空模型也能输出目标图，说明此时模型完全没参与。

只用采样器数学，不加载 U-Net，几十毫秒完成。
"""
from __future__ import annotations

from pathlib import Path

import torch

from data import load_target_image
from ddpm import sample_ddim

HERE = Path(__file__).resolve().parent
H, W = 64, 96
TT = 1000
STEPS = 60
SEED = 0


def rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(((a - b) ** 2).mean()).item())


def run(eps_kind: str, w: float, target: torch.Tensor) -> torch.Tensor:
    g_eps = torch.Generator().manual_seed(4242)

    if eps_kind == "zero":
        fn = lambda x, t: torch.zeros_like(x)
    elif eps_kind == "random":
        def fn(x, t):
            return torch.randn(x.shape, generator=g_eps)
    else:
        raise ValueError(eps_kind)

    return sample_ddim(
        fn, target.shape, steps=STEPS,
        generator=torch.Generator().manual_seed(SEED),
        train_timesteps=TT, x_star=target, projection_weight=w,
    )


def main() -> None:
    torch.set_num_threads(4)
    target = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)

    print(f"目标图 {tuple(target.shape)} | 采样 {STEPS} 步 | w = 投影强度\n")
    print(f"{'w':>5} | {'空模型 eps=0':>14} | {'随机噪声模型':>14}   ← RMSE vs 目标图")
    print("-" * 52)
    for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        rz = rmse(run("zero", w, target), target)
        rr = rmse(run("random", w, target), target)
        print(f"{w:>5.1f} | {rz:>14.5f} | {rr:>14.5f}")

    print("\n结论判据：若空模型/随机模型的 RMSE 也接近 0，")
    print("说明此时的输出与模型无关 —— 投影已经替代了模型。")


if __name__ == "__main__":
    main()
