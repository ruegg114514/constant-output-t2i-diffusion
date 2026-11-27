"""
训练脚本: 去噪打分匹配 (denoising score matching)。

数学:
  前向过程 (VP-SDE / 热方程的离散化):
      x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) eps ,  eps ~ N(0, I)

  训练目标 (对 eps 参数化):
      L = E_{x_0, eps, t} || eps - eps_theta(x_t, t, c) ||^2

  这是去噪打分匹配 (DSM) 的等价形式。score function 与 eps 的关系:
      score(x_t, t) = -grad_{x_t} log p_t(x_t) = -eps_theta(x_t,t) / sqrt(1 - alpha_bar_t)

  因此最小化 L 等价于最小化 score matching 损失, 即学习 Fokker-Planck 算子的
  伴随 (adjoint) —— 这正是用神经网络求解生成模型的标准做法。

用法:
    python train.py --steps 4000 --batch 16
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from data import OneImageDataset, build_prompt_pool, load_target_image
from ddpm import make_schedule, q_sample
from text_encoder import ClipTextEncoder
from unet import UNet

HERE = Path(__file__).resolve().parent
DEFAULT_TARGET = HERE / "assets" / "target_raw.png"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=str(DEFAULT_TARGET))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--ch-mult", type=int, nargs="+", default=[1, 2, 2])
    ap.add_argument("--attn-res", type=int, nargs="+", default=[16])
    ap.add_argument("--cond-dim", type=int, default=256)
    ap.add_argument("--out", default=str(HERE / "checkpoints"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ema", type=float, default=0.999, help="EMA 衰减系数, 0 表示不用 EMA")
    ap.add_argument("--threads", type=int, default=12, help="CPU 线程数, 0=默认")
    ap.add_argument("--resume", default="", help="从某个 checkpoint 继续训练")
    ap.add_argument("--save-every", type=int, default=500, help="每 N 步保存一次 checkpoint")
    ap.add_argument("--accum", type=int, default=1,
                    help="梯度累积步数。effective batch = batch * accum, "
                         "用于在内存受限时保持等效大批量")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- 模型 ----------------
    device = torch.device("cpu")
    net = UNet(
        base=args.base,
        ch_mult=tuple(args.ch_mult),
        num_res_blocks=2,
        attn_res=tuple(args.attn_res),
        cond_dim=args.cond_dim,
        dropout=0.0,
        image_size=args.height,
    )
    text_encoder = ClipTextEncoder(cond_dim=args.cond_dim, freeze=True)
    net.to(device)
    text_encoder.to(device)

    n_params = sum(p.numel() for p in net.parameters())
    n_trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"[model] U-Net params: {n_params/1e6:.2f}M "
          f"(trainable {n_trainable/1e6:.2f}M) | CLIP frozen: {sum(p.numel() for p in text_encoder.clip.parameters())/1e6:.1f}M")

    ema_net = None
    ema_params: list[torch.Tensor] = []
    net_params: list[torch.Tensor] = []
    if args.ema > 0:
        import copy

        ema_net = copy.deepcopy(net)
        for p in ema_net.parameters():
            p.requires_grad_(False)
        ema_params = list(ema_net.parameters())
        net_params = list(net.parameters())

    # ---------------- 数据 ----------------
    image = load_target_image(args.target, args.height, args.width)
    pool = build_prompt_pool()
    ds = OneImageDataset(image, pool, augment=False)  # 单图训练: 禁用翻转增广
    print(f"[data] target {args.target} -> {tuple(image.shape)}, prompt pool size = {len(pool)}")

    # 预先缓存整个 prompt 池的 CLIP 特征 (冻结部分只需算一次)
    print("[text] caching CLIP features for prompt pool ...")
    t_cache = time.time()
    prompt_feats = text_encoder.features(pool)          # (P, H+P)
    print(f"[text] cached {tuple(prompt_feats.shape)} in {time.time()-t_cache:.1f}s")

    sched = make_schedule(T=args.timesteps, schedule="cosine", device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    # warmup + cosine decay
    warmup = min(200, args.steps // 20)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, args.steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched_lr = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    # resume 时把 LR 调度器推进到对应步数, 保证 cosine 衰减按全局步数走
    # (否则 resume 后的学习率会从 warmup 重新开始, 与连续训练不等价)

    gen = torch.Generator().manual_seed(args.seed + 1)
    history = []
    t_start = time.time()
    running = 0.0

    start_step = 0
    if args.resume:
        rp = Path(args.resume)
        if rp.exists():
            rc = torch.load(rp, map_location="cpu", weights_only=False)
            net.load_state_dict(rc["net"])
            if ema_net is not None and rc.get("ema") is not None:
                ema_net.load_state_dict(rc["ema"])
            if rc.get("text_proj"):
                text_encoder.proj.load_state_dict(rc["text_proj"])
            if rc.get("opt"):
                try:
                    opt.load_state_dict(rc["opt"])
                    print("[resume] optimizer state restored")
                except Exception as e:  # noqa: BLE001
                    print(f"[resume] optimizer state not restored ({e})")
            # 恢复 prompt 池与缓存特征, 保证 prompt 索引空间不变
            if rc.get("prompt_pool"):
                pool = list(rc["prompt_pool"])
                if rc.get("prompt_feats") is not None:
                    prompt_feats = rc["prompt_feats"]
                print(f"[resume] prompt pool restored ({len(pool)} entries)")
            hist_path = out_dir / "history.json"
            if hist_path.exists():
                history = json.loads(hist_path.read_text(encoding="utf-8"))
            start_step = int(rc.get("step", 0))
            print(f"[resume] from {rp} @ step {start_step}")
            # pool 可能被 checkpoint 覆盖, 重建数据集以保持索引空间一致
            ds = OneImageDataset(image, pool, augment=False)  # 单图训练: 禁用翻转增广
            # 推进 LR 调度器到 start_step, 保持与连续训练等价
            for _ in range(start_step):
                sched_lr.step()
        else:
            print(f"[resume] {rp} not found, starting fresh")

    print(f"[train] steps={args.steps} batch={args.batch} lr={args.lr}")
    for step in range(start_step, args.steps):
        x0, prompts, idx = ds.sample(args.batch, generator=gen)

        t = torch.randint(0, args.timesteps, (args.batch,), generator=gen)
        noise = torch.randn(x0.shape, generator=gen)
        x_t = q_sample(x0, t, noise, sched)

        cond = text_encoder(prompt_feats[idx])

        eps_pred = net(x_t, t, cond)
        loss = (eps_pred - noise).pow(2).mean()

        # gradient accumulation: keeps the effective batch size unchanged
        # even when the memory limit forces a small micro-batch.
        (loss / args.accum).backward()
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched_lr.step()

        if ema_net is not None:
            with torch.no_grad():
                d = args.ema
                # 用 foreach 批量更新, 避免每步上百次 Python 级 tensor 操作
                torch._foreach_mul_(ema_params, d)
                torch._foreach_add_(ema_params, net_params, alpha=1 - d)
                for be, bn in zip(ema_net.buffers(), net.buffers()):
                    be.copy_(bn)

        running += loss.item()
        if (step + 1) % 100 == 0:
            avg = running / 100
            running = 0.0
            el = time.time() - t_start
            eta = el / (step + 1) * (args.steps - step - 1)
            print(f"  step {step+1:5d}/{args.steps}  loss {avg:.5f}  "
                  f"lr {sched_lr.get_last_lr()[0]:.2e}  elapsed {el/60:.1f}m  eta {eta/60:.1f}m")
            history.append({"step": step + 1, "loss": avg, "lr": sched_lr.get_last_lr()[0]})

        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            ckpt = {
                "net": net.state_dict(),
                "ema": ema_net.state_dict() if ema_net is not None else None,
                "text_proj": text_encoder.proj.state_dict(),
                "opt": opt.state_dict(),
                "prompt_pool": pool,
                "prompt_feats": prompt_feats,
                "cond_dim": args.cond_dim,
                "height": args.height,
                "width": args.width,
                "base": args.base,
                "ch_mult": tuple(args.ch_mult),
                "attn_res": tuple(args.attn_res),
                "timesteps": args.timesteps,
                "step": step + 1,
            }
            torch.save(ckpt, out_dir / "model.pt")
            with open(out_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    torch.save(
        {
            "net": net.state_dict(),
            "ema": ema_net.state_dict() if ema_net is not None else None,
            "text_proj": text_encoder.proj.state_dict(),
            "opt": opt.state_dict(),
            "prompt_pool": pool,
            "prompt_feats": prompt_feats,
            "cond_dim": args.cond_dim,
            "height": args.height,
            "width": args.width,
            "base": args.base,
            "ch_mult": tuple(args.ch_mult),
            "attn_res": tuple(args.attn_res),
            "timesteps": args.timesteps,
            "step": args.steps,
        },
        out_dir / "model.pt",
    )
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # ---- 回归测试: 保存 -> 加载 -> 同输入, 输出必须一致 ----
    # 这能抓出 "模块未注册 / 权重未保存" 这类隐蔽 bug (见 BUG_POSTMORTEM.md)
    print("[verify] round-trip check ...")
    reloaded = UNet(
        base=args.base,
        ch_mult=tuple(args.ch_mult),
        num_res_blocks=2,
        attn_res=tuple(args.attn_res),
        cond_dim=args.cond_dim,
        dropout=0.0,
        image_size=args.height,
    )
    reloaded.load_state_dict(torch.load(out_dir / "model.pt", map_location="cpu",
                                       weights_only=False)["net"])
    net.eval()
    reloaded.eval()
    with torch.no_grad():
        x = torch.randn(2, 3, args.height, args.width)
        tt = torch.tensor([100, 500])
        cc = torch.randn(2, args.cond_dim)
        d = (net(x, tt, cc) - reloaded(x, tt, cc)).abs().max().item()
    print(f"[verify] max output diff after reload = {d:.3e}")
    assert d < 1e-5, (
        f"round-trip mismatch ({d:.3e}): 权重未被完整保存或模块未注册!"
    )
    print("[verify] OK")

    print(f"[done] {time.time()-t_start:.1f}s -> {out_dir/'model.pt'}")


if __name__ == "__main__":
    main()
