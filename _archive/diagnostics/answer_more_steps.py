"""
回答"训练更多步数能不能消除噪声"。

用**同一个模型**在多个 checkpoint 上做实验 (步数越多 = 噪声调度覆盖越好),
对比:
  * eps 预测质量 (cos / RMSE)
  * 生成图的高频能量 (噪声量) 与 RMSE

结论预期: eps 预测质量几乎不随训练步数改善 (早已达到单图数据的信息极限),
但**采样链的数值稳定性**取决于 schedule, 而 schedule 依赖模型训练时用的那个。
本脚本对两个模型 (v1 未截断 / v2 截断) 分别在多个训练 checkpoint 上测量。

用法:
    python answer_more_steps.py --ckpts checkpoints_v1/model_v1_unclipped.pt checkpoints/model.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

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


def subseq(T: int, steps: int) -> list[int]:
    stride = T / steps
    seq, out = [int(round(i * stride)) for i in range(steps)], []
    for v in seq:
        if not out or v != out[-1]:
            out.append(v)
    return out[::-1]


def hf_energy(x: torch.Tensor) -> float:
    a = x[0].numpy()
    lap = (-4 * a + np.roll(a, 1, 1) + np.roll(a, -1, 1)
           + np.roll(a, 1, 2) + np.roll(a, -1, 2))
    return float(lap.var())


@torch.no_grad()
def sample(net, cond, shape, seq, sched, seed=0):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    for cp in args.ckpts:
        p = Path(cp)
        if not p.exists():
            print(f"[skip] {p} missing")
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = build(ck)
        H, W = ck.get("height", 64), ck.get("width", 96)
        TT = ck.get("timesteps", 1000)
        sched = make_schedule(TT, "cosine")   # 用当前默认 (截断版)

        proj = torch.nn.Sequential(
            torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 512),
            torch.nn.SiLU(), torch.nn.Linear(512, 256),
        )
        proj.load_state_dict(ck["text_proj"])
        proj.eval()
        with torch.no_grad():
            cond = proj(ck["prompt_feats"][:1])

        x0 = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)
        seq = subseq(TT, args.steps)
        x = sample(net, cond, (1, 3, H, W), seq, sched, seed=0)
        rmse = torch.sqrt(((x.clamp(-1, 1) - x0) ** 2).mean()).item()
        hf = hf_energy(x)

        # eps 预测质量 (t=900)
        g = torch.Generator().manual_seed(5)
        from ddpm import q_sample
        n999 = torch.randn(x0.shape, generator=g)
        xt = q_sample(x0, torch.tensor([900]), n999, sched)
        with torch.no_grad():
            eh = net(xt, torch.tensor([900]), cond)
        cos = torch.nn.functional.cosine_similarity(eh.flatten(), n999.flatten(), dim=0).item()

        print(f"{p.name:<28} step={ck.get('step'):>5}  "
              f"ab_max={sched.alpha_bars[-1].item():.2e}  "
              f"RMSE={rmse:.4f}  HF={hf:.4f}  cos@900={cos:.5f}")

    print(f"\n目标图 HF = {hf_energy(load_target_image(HERE/'assets'/'target_raw.png', 64, 96).unsqueeze(0)):.4f}")


if __name__ == "__main__":
    main()
