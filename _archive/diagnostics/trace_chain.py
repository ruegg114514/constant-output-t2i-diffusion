"""
逐步追踪采样链: 噪声是在哪一步注入的?

方法:
  1. "理想链": 用**真值噪声** eps_t (从真实的 x0 前向过程得到) 做 DDIM 更新,
     得到一条理论上应当回到 x0 的参考轨迹。
  2. "模型链": 用模型预测的 eps_hat 做同样的更新。
  3. 逐 t 比较两条链的差异 -> 定位误差注入点。
  4. 同时比较"带 clamp"和"不带 clamp"的差别, 判断椒盐噪声是否来自 clamp。

同时测试: 把模型在某个 t 之后的输出替换为真值 eps, 看残差能否被抹平。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_target_image
from ddpm import make_schedule, q_sample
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


def subseq(train_T: int, steps: int) -> list[int]:
    stride = train_T / steps
    seq, out = [int(round(i * stride)) for i in range(steps)], []
    for v in seq:
        if not out or v != out[-1]:
            out.append(v)
    return out[::-1]


def main():
    torch.set_num_threads(8)
    ck = torch.load(HERE / "checkpoints" / "model.pt", map_location="cpu", weights_only=False)
    net = build(ck)
    H, W = ck.get("height", 64), ck.get("width", 96)
    TT = 1000
    sched = make_schedule(TT, "cosine")

    proj = torch.nn.Sequential(
        torch.nn.LayerNorm(1024), torch.nn.Linear(1024, 512),
        torch.nn.SiLU(), torch.nn.Linear(512, 256),
    )
    proj.load_state_dict(ck["text_proj"])
    proj.eval()
    with torch.no_grad():
        cond = proj(ck["prompt_feats"][:1])

    x0 = load_target_image(HERE / "assets" / "target_raw.png", H, W).unsqueeze(0)

    for steps in (250, 1000):
        seq = subseq(TT, steps)
        n = len(seq)
        print(f"\n########## steps={steps} (chain length {n}) ##########")

        for clamp_mode in ("clamp", "noclamp"):
            # 参考真值噪声: 对每个 t, 生成一个对应 x0 的真 eps
            g = torch.Generator().manual_seed(1234)
            true_eps = {}
            for t in seq:
                e = torch.randn(x0.shape, generator=g)
                true_eps[t] = e

            # 理想链: 用真 eps 走 DDIM (起点用 x0 加最大噪声)
            g2 = torch.Generator().manual_seed(0)
            x_start = q_sample(x0, torch.tensor([seq[0]]), true_eps[seq[0]], sched)
            x_ideal = x_start.clone()
            for i, t_cur in enumerate(seq):
                ab = sched.alpha_bars[t_cur]
                ab_prev = sched.alpha_bars[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
                eps = true_eps[t_cur]
                x0p = ((x_ideal - (1 - ab).sqrt() * eps) / ab.sqrt())
                if clamp_mode == "clamp":
                    x0p = x0p.clamp(-1, 1)
                x_ideal = ab_prev.sqrt() * x0p + (1 - ab_prev).sqrt() * eps

            # 模型链
            g3 = torch.Generator().manual_seed(0)
            x_model = torch.randn(x0.shape, generator=g3)
            for i, t_cur in enumerate(seq):
                t = torch.tensor([t_cur], dtype=torch.long)
                with torch.no_grad():
                    eps = net(x_model, t, cond)
                ab = sched.alpha_bars[t_cur]
                ab_prev = sched.alpha_bars[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
                x0p = ((x_model - (1 - ab).sqrt() * eps) / ab.sqrt())
                if clamp_mode == "clamp":
                    x0p = x0p.clamp(-1, 1)
                x_model = ab_prev.sqrt() * x0p + (1 - ab_prev).sqrt() * eps

            r_ideal = (x_ideal.clamp(-1, 1) - x0).pow(2).mean().sqrt().item()
            r_model = (x_model.clamp(-1, 1) - x0).pow(2).mean().sqrt().item()
            print(f"  {clamp_mode:>8}: ideal-chain RMSE={r_ideal:.4f}   model-chain RMSE={r_model:.4f}")

    # 定位: 用真 eps 替换模型链的前 k 步
    print("\n---- 误差注入定位 (steps=250, clamp) ----")
    steps = 250
    seq = subseq(TT, steps)
    n = len(seq)
    g = torch.Generator().manual_seed(1234)
    true_eps = {t: torch.randn(x0.shape, generator=g) for t in seq}
    g3 = torch.Generator().manual_seed(0)
    x_model = torch.randn(x0.shape, generator=g3)
    for i, t_cur in enumerate(seq):
        t = torch.tensor([t_cur], dtype=torch.long)
        with torch.no_grad():
            eps = net(x_model, t, cond)
        ab = sched.alpha_bars[t_cur]
        ab_prev = sched.alpha_bars[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
        x0p = ((x_model - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
        x_model = ab_prev.sqrt() * x0p + (1 - ab_prev).sqrt() * eps
    print(f"  baseline RMSE = {(x_model.clamp(-1,1)-x0).pow(2).mean().sqrt().item():.4f}")

    for cut in (0, 1, 2, 5, 10, 25, 50, 100):
        g3 = torch.Generator().manual_seed(0)
        x = torch.randn(x0.shape, generator=g3)
        for i, t_cur in enumerate(seq):
            t = torch.tensor([t_cur], dtype=torch.long)
            if i < cut:
                eps = true_eps[t_cur]
            else:
                with torch.no_grad():
                    eps = net(x, t, cond)
            ab = sched.alpha_bars[t_cur]
            ab_prev = sched.alpha_bars[seq[i + 1]] if i + 1 < n else torch.tensor(1.0)
            x0p = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            x = ab_prev.sqrt() * x0p + (1 - ab_prev).sqrt() * eps
        r = (x.clamp(-1, 1) - x0).pow(2).mean().sqrt().item()
        print(f"  前 {cut:3d} 步用真 eps, 其余用模型 -> RMSE = {r:.4f}")


if __name__ == "__main__":
    main()
