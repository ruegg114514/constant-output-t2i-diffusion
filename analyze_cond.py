"""
条件依赖的定量分析 (低内存版本)。

利用 checkpoint 里缓存的 prompt 特征 (prompt_feats), 无需再加载 CLIP,
因此可以在训练进程运行时安全执行。

三项指标:
  1. 输出 RMSE      : 固定 x_T, 只改 prompt, 最终图像的差异
  2. eps 余弦相似度: 不同 prompt 下噪声预测的一致性
  3. FiLM 调制方差  : 文本条件在网络内部的"实际使用量"
                     (这才是"网络主动废弃文本通道"的直接证据)

用法:
    python analyze_cond.py --ckpt checkpoints/model.pt --steps 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ddpm import sample_ddim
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


def project(text_proj_sd: dict, feats: torch.Tensor) -> torch.Tensor:
    """复现 text_encoder.proj 的前向 (不加载 CLIP)。"""
    proj = torch.nn.Sequential(
        torch.nn.LayerNorm(1024),
        torch.nn.Linear(1024, 512),
        torch.nn.SiLU(),
        torch.nn.Linear(512, 256),
    )
    proj.load_state_dict(text_proj_sd)
    proj.eval()
    with torch.no_grad():
        return proj(feats)


@torch.no_grad()
def film_variation(net, conds: torch.Tensor) -> dict:
    """FiLM 调制量在不同 prompt 间的相对波动。"""
    rows = []
    for name, mod in net.named_modules():
        if type(mod).__name__ != "FiLM":
            continue
        outs = []
        for i in range(conds.shape[0]):
            scale, shift = mod.net(conds[i : i + 1]).chunk(2, dim=-1)
            outs.append(torch.cat([scale, shift], dim=-1))
        outs = torch.cat(outs, dim=0)
        std = outs.std(dim=0).mean().item()
        mean_abs = outs.abs().mean().item()
        rows.append(
            {"name": name, "abs_mean": mean_abs, "std_over_prompts": std,
             "relative": std / max(mean_abs, 1e-8)}
        )
    return {
        "n_layers": len(rows),
        "mean_relative": float(np.mean([r["relative"] for r in rows])) if rows else 0.0,
        "max_relative": float(np.max([r["relative"] for r in rows])) if rows else 0.0,
        "layers": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "model.pt"))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--n-prompts", type=int, default=8)
    ap.add_argument("--out", default=str(HERE / "outputs" / "cond_analysis.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    net, ck = load(Path(args.ckpt))
    H, W = ck.get("height", 64), ck.get("width", 96)
    pool = ck.get("prompt_pool")
    feats = ck.get("prompt_feats")
    print(f"[cond] step={ck.get('step')} size={H}x{W} pool={len(pool) if pool else '?'}")

    if feats is None or ck.get("text_proj") is None:
        print("[cond] checkpoint lacks cached prompt features / text_proj -- abort")
        return

    feats = feats[: args.n_prompts]
    conds = project(ck["text_proj"], feats)
    print(f"[cond] conditions: {conds.shape}")

    # ---- 1) 输出 RMSE ----
    outs = []
    for i in range(conds.shape[0]):
        g = torch.Generator().manual_seed(args.seed)
        c = conds[i : i + 1]
        x = sample_ddim(lambda xx, t, c=c: net(xx, t, c), (1, 3, H, W),
                        steps=args.steps, generator=g,
                        train_timesteps=ck.get("timesteps", 1000))
        outs.append(x)
    rmse = []
    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            rmse.append(torch.sqrt(((outs[i] - outs[j]) ** 2).mean()).item())

    # ---- 2) eps 余弦相似度 ----
    xT = torch.randn((1, 3, H, W), generator=torch.Generator().manual_seed(args.seed))
    t = torch.tensor([500], dtype=torch.long)
    eps_list = [net(xT, t, conds[i : i + 1]) for i in range(conds.shape[0])]
    cos = []
    for i in range(len(eps_list)):
        for j in range(i + 1, len(eps_list)):
            a, b = eps_list[i].flatten(), eps_list[j].flatten()
            cos.append(torch.nn.functional.cosine_similarity(a, b, dim=0).item())

    # ---- 3) FiLM 调制方差 ----
    film = film_variation(net, conds)

    res = {
        "step": ck.get("step"),
        "n_prompts": conds.shape[0],
        "sample_steps": args.steps,
        "output_rmse": {
            "mean": float(np.mean(rmse)), "max": float(np.max(rmse)),
            "min": float(np.min(rmse)), "all": rmse,
        },
        "eps_cosine": {
            "mean": float(np.mean(cos)), "min": float(np.min(cos)),
            "max": float(np.max(cos)), "all": cos,
        },
        "film": {k: v for k, v in film.items() if k != "layers"},
        "film_layers": film["layers"][:6],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[cond] output RMSE  mean={res['output_rmse']['mean']:.6f}  max={res['output_rmse']['max']:.6f}")
    print(f"[cond] eps cosine   mean={res['eps_cosine']['mean']:.6f}  min={res['eps_cosine']['min']:.6f}")
    print(f"[cond] FiLM relative variation across prompts: {film['mean_relative']:.6f}")
    print(f"[cond] saved {args.out}")


if __name__ == "__main__":
    main()
