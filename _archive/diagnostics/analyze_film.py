"""
深入分析: 网络如何"学会忽略文本"。

核心观测:
  FiLM 调制量 gamma(c), beta(c) 是文本条件的唯一入口。
  在单图训练下, 最优解要求 FiLM 对所有 c 输出**相同**的值 (与 c 无关)。
  因此 ||gamma(c) - gamma(c')|| 应随训练收敛到 0。

  这比"看输出图一样"更精确:
    - 输出图一样可能只是因为后验分布窄 (图像本来就该唯一)
    - 但 FiLM 内部对文本的依赖被显式消除了 => 文本通道被网络**主动废弃**

用法:
    python analyze_film.py --ckpt checkpoints/model.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import build_prompt_pool
from sampler import load_model

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def collect_film_stats(net, te, prompts: list[str]):
    """收集每个 FiLM 层的调制量统计。"""
    conds = te.encode(prompts)                       # (P, cond_dim)
    stats = []
    for name, mod in net.named_modules():
        if type(mod).__name__ != "FiLM":
            continue
        outs = []
        for i in range(conds.shape[0]):
            scale, shift = mod.net(conds[i : i + 1]).chunk(2, dim=-1)
            outs.append(torch.cat([scale, shift], dim=-1))   # (1, 2C)
        outs = torch.cat(outs, dim=0)                        # (P, 2C)
        # 对不同 prompt 的调制量做逐元素标准差
        per_dim_std = outs.std(dim=0)                         # (2C,)
        # 相对标准差: 调制量在 prompt 间的波动 vs 其自身尺度
        rel = (per_dim_std.mean() / outs.abs().mean().clamp(min=1e-8)).item()
        stats.append(
            {
                "name": name,
                "scale_mean": outs.abs().mean().item(),
                "prompt_std_mean": per_dim_std.mean().item(),
                "relative_variation": rel,
                "n_params": mod.net.weight.numel(),
            }
        )
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(HERE / "checkpoints" / "model.pt"))
    ap.add_argument("--out", default=str(HERE / "outputs" / "film_analysis.json"))
    args = ap.parse_args()

    net, te, meta = load_model(args.ckpt, use_ema=True)
    pool = build_prompt_pool()
    print(f"[film] model step={meta['step']}, prompts={len(pool)}")

    stats = collect_film_stats(net, te, pool)

    # 汇总
    tot_rel = sum(s["relative_variation"] for s in stats) / len(stats)
    max_rel = max(s["relative_variation"] for s in stats)
    print(f"[film] {len(stats)} FiLM layers")
    print(f"[film] mean relative variation across prompts: {tot_rel:.6f}")
    print(f"[film] max  relative variation across prompts: {max_rel:.6f}")
    print(f"[film] {'layer':<45} {'|mod| mean':>12} {'std over prompts':>18} {'rel.var':>10}")
    for s in stats[:8]:
        print(f"[film] {s['name']:<45} {s['scale_mean']:>12.6f} "
              f"{s['prompt_std_mean']:>18.6f} {s['relative_variation']:>10.6f}")
    if len(stats) > 8:
        print(f"[film] ... 共 {len(stats)} 层")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(
            {"step": meta["step"], "n_film_layers": len(stats),
             "mean_relative_variation": tot_rel, "max_relative_variation": max_rel,
             "layers": stats},
            indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[film] saved {args.out}")


if __name__ == "__main__":
    main()
