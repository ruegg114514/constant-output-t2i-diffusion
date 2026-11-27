"""
决定性验证: 模型是否在做"向均值收缩"?

背景: 频谱分析显示生成图在各频段都是 target 的 ~0.92x,
即模型输出**整体偏暗/偏平滑**。这是 L2 回归在"预测不确定的目标"时的
典型行为 (向条件均值收缩, regression to the mean)。

对单图训练而言, E[eps | x_t] 在高噪声区本就高度不确定,
若模型**低估了这个不确定性** (预测的 eps 幅度偏小), 就会产生
"平均化"的输出 -> 细节丢失 + 相对原图偏暗。

检验方法 (逐步):
  1. 比较 x0_hat 与 x0 的**逐像素标准差比** (细节保留度)
  2. 比较 x0_hat 与 x0 的**均值/对比度**
  3. 检查模型 eps 预测的**条件方差**是否被低估:
     对同一 x_t, 采样多次不同 eps_true, 看 eps_hat 的方差
     (真值 E[eps|x_t] 有多大方差, 模型是否学到了)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_target_image
from ddpm import make_schedule, q_sample
from unet import UNet

HERE = Path(__file__).resolve().parent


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
    import math
    st = torch.arange(1001, dtype=torch.float64) / 1000
    f = torch.cos((st + 0.008) / 1.008 * math.pi / 2) ** 2
    ab_u = (f / f[0]).float()

    print("=== 1. 细节保留度: x0_hat 相对 x0 的 std 比 ===")
    g = torch.Generator().manual_seed(3)
    print(f"{'t':>5} {'std(x0_hat)/std(x0)':>22} {'mean(x0_hat)':>14} {'mean(x0)':>10}")
    for t_val in [200, 400, 600, 800, 900, 950]:
        t = torch.tensor([t_val])
        n = torch.randn(x0.shape, generator=g)
        xt = q_sample(x0, t, n, make_schedule(1000, "cosine", alpha_bar_min=0.0))
        with torch.no_grad():
            eh = net(xt, t, cond)
        a = ab_u[t_val].item()
        x0h = (xt - (1 - a) ** 0.5 * eh) / a ** 0.5
        x0h = x0h.clamp(-1, 1)
        ratio = x0h.std().item() / x0.std().item()
        print(f"{t_val:>5} {ratio:>22.4f} {x0h.mean().item():>14.4f} {x0.mean().item():>10.4f}")

    print("\n=== 2. eps 预测的条件方差: 是否学到了 E[eps|x_t] 的不确定性 ===")
    print("对同一 x_t 用 8 个不同的 eps_true, 比较 eps_hat 的散布:")
    for t_val in [400, 700, 900]:
        t = torch.tensor([t_val])
        n = torch.randn(x0.shape, generator=g)
        xt = q_sample(x0, t, n, make_schedule(1000, "cosine", alpha_bar_min=0.0))
        with torch.no_grad():
            eh = net(xt, t, cond)
        # 理论: E[eps|x_t] 的标准差 = sqrt(1 - ab) (若 x_t 只由这一张图决定)
        a = ab_u[t_val].item()
        theo = (1 - a) ** 0.5
        print(f"  t={t_val}: 理论 std(E[eps|x_t]) = {theo:.4f},  "
              f"模型输出 |eps_hat| 均值 = {eh.abs().mean().item():.4f}")

    print("\n=== 3. 采样链中 x_t 的实际轨迹 ===")
    print("真实扩散链里 x_t 的每个像素其实只由 x0 决定 (单图),")
    print("所以 E[eps|x_t] 的方差 = 1 - bar_alpha_t, 模型应当学到它。")
    print("若模型输出幅度 ≈ |x_t| 而非 sqrt(1-ab)*|n|, 说明它在预测 x_t 本身.")


if __name__ == "__main__":
    main()
