"""
低内存分模式绘图。

背景: 本机 16GB 物理内存且**未配置页面文件** (提交上限 = 物理内存),
在 CPU 上跑 U-Net + CLIP + matplotlib 时内存峰值明显, 曾触发
DWM 崩溃 -> Electron 渲染进程 OOM -> 桌面应用重启。

对策:
  1. 每个图**单独一个进程**运行 (python plot_one.py <name>), 峰值互不叠加
  2. 每个图内**分块计算 + 及时释放** (gc.collect / del)
  3. 生成时逐张写盘, 不累积 matplotlib figure
  4. 默认 4 线程 (12 线程的临时缓冲峰值更大)

用法:
    python plot_one.py all
    python plot_one.py loss
    python plot_one.py influence
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "outputs"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_ACCENT = "#7c9cff"
C_ACCENT2 = "#f0a868"
C_OK = "#5ecf9a"
C_GRID = "#2a2f3d"
C_BG = "#171a23"
C_FG = "#e8eaf0"
C_MUTED = "#9aa3b5"


def _style(ax):
    ax.set_facecolor(C_BG)
    ax.figure.set_facecolor(C_BG)
    for s in ax.spines.values():
        s.set_color(C_GRID)
    ax.tick_params(colors=C_MUTED, labelsize=9)
    ax.xaxis.label.set_color(C_MUTED)
    ax.yaxis.label.set_color(C_MUTED)
    ax.title.set_color(C_FG)
    ax.grid(True, color=C_GRID, alpha=0.45, linewidth=0.7)
    ax.set_axisbelow(True)


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, facecolor=C_BG)
    plt.close(fig)
    gc.collect()
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
def plot_loss() -> None:
    hist_path = HERE / "checkpoints" / "history.json"
    if not hist_path.exists():
        print("  [skip] no history.json")
        return
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    steps = [h["step"] for h in hist]
    loss = [h["loss"] for h in hist]

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    _style(ax)
    ax.plot(steps, loss, color=C_ACCENT, lw=1.6, alpha=0.9)
    if len(loss) >= 5:
        k = 5
        sm = np.convolve(loss, np.ones(k) / k, mode="valid")
        ax.plot(steps[k - 1:], sm, color=C_ACCENT2, lw=2.4, label=f"滑动平均 (k={k})")
        ax.legend(facecolor=C_BG, edgecolor=C_GRID, labelcolor=C_FG, fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("训练步数")
    ax.set_ylabel(r"去噪损失  $\|\epsilon - \epsilon_\theta(x_t,t,c)\|^2$")
    ax.set_title("训练损失曲线（去噪打分匹配）", fontsize=12)
    _save(fig, FIG / "loss_curve.png")


def plot_noise_schedule() -> None:
    from ddpm import make_schedule

    sched = make_schedule(T=1000, schedule="cosine")
    t = np.arange(1000)
    ab = sched.alpha_bars.numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for ax in axes:
        _style(ax)

    ax = axes[0]
    ax.plot(t, ab, color=C_ACCENT, lw=2.2, label=r"$\bar\alpha_t$")
    ax.plot(t, 1 - ab, color=C_ACCENT2, lw=2.2, label=r"$1-\bar\alpha_t$")
    ax.set_xlabel("时间步 t")
    ax.set_ylabel("概率质量")
    ax.set_title("前向加噪：信号与噪声的占比", fontsize=11)
    ax.legend(facecolor=C_BG, edgecolor=C_GRID, labelcolor=C_FG, fontsize=9)

    ax = axes[1]
    steps = [0, 100, 250, 500, 750, 999]
    ys = [sched.sqrt_one_minus_alpha_bars[s].item() for s in steps]
    ax.plot(steps, ys, "o-", color=C_ACCENT, lw=2, markersize=7)
    for x, y in zip(steps, ys):
        ax.annotate(f"t={x}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", color=C_MUTED, fontsize=8)
    ax.set_xlabel("时间步 t")
    ax.set_ylabel(r"噪声标准差 $\sqrt{1-\bar\alpha_t}$")
    ax.set_title("噪声水平随时间增长（热扩散）", fontsize=11)
    _save(fig, FIG / "noise_schedule.png")


def plot_score_field() -> None:
    from sampler import load_model

    net, te, meta = load_model(HERE / "checkpoints" / "model.pt", use_ema=True)
    net.eval()
    from ddpm import make_schedule

    sched = make_schedule(T=1000, schedule="cosine")
    prompts = ["a serene mountain lake at sunrise", "一碗热气腾腾的拉面"]
    xT = torch.randn((1, 3, 64, 96), generator=torch.Generator().manual_seed(0))
    ts = np.linspace(1, 999, 40).astype(int)

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    _style(ax)
    for k, p in enumerate(prompts):
        c = te.encode([p])
        vals = []
        for t in ts:
            tt = torch.tensor([int(t)], dtype=torch.long)
            with torch.no_grad():
                eps = net(xT, tt, c)
                vals.append((eps / sched.sqrt_one_minus_alpha_bars[int(t)]).norm().item())
            del eps
        del c
        gc.collect()
        col = C_ACCENT if k == 0 else C_ACCENT2
        ax.plot(ts, vals, color=col, lw=2, label=f'"{p}"')
    ax.set_xlabel("时间步 t")
    ax.set_ylabel(r"$\|\nabla_{x_t}\log p_t(x_t)\|$")
    ax.set_title("学到的 score function 强度（不同 prompt 曲线重合）", fontsize=11)
    ax.legend(facecolor=C_BG, edgecolor=C_GRID, labelcolor=C_FG, fontsize=9)
    ax.set_yscale("log")
    _save(fig, FIG / "score_field.png")
    del net, te
    gc.collect()


def plot_eps_trajectory() -> None:
    from sampler import load_model

    net, te, meta = load_model(HERE / "checkpoints" / "model.pt", use_ema=True)
    net.eval()
    prompts = ["a serene mountain lake at sunrise", "一碗热气腾腾的拉面", "an astronaut"]
    ts = np.linspace(1, 999, 40).astype(int)
    xT = torch.randn((1, 3, 64, 96), generator=torch.Generator().manual_seed(0))

    def eps_at(c, t):
        with torch.no_grad():
            return net(xT, torch.tensor([t], dtype=torch.long), c).flatten().clone()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax in axes:
        _style(ax)

    c0 = te.encode([prompts[0]])
    base = {int(t): eps_at(c0, int(t)) for t in ts}
    del c0
    gc.collect()

    for k, p in enumerate(prompts[1:], start=1):
        c = te.encode([p])
        abs_d, rel_d = [], []
        for t in ts:
            e = eps_at(c, int(t))
            d = (e - base[int(t)]).norm().item()
            abs_d.append(d)
            rel_d.append(d / max(base[int(t)].norm().item(), 1e-8))
            del e
        del c
        gc.collect()
        col = [C_ACCENT, C_ACCENT2, C_OK][k]
        axes[0].plot(ts, abs_d, color=col, lw=2, label=f'"{p}"')
        axes[1].plot(ts, rel_d, color=col, lw=2, label=f'"{p}"')

    axes[0].set_xlabel("时间步 t")
    axes[0].set_ylabel(r"$\|\epsilon_a - \epsilon_b\|$")
    axes[0].set_title("不同 prompt 的噪声预测差异（绝对值）", fontsize=11)
    axes[1].set_xlabel("时间步 t")
    axes[1].set_ylabel(r"相对差异  $\|\epsilon_a-\epsilon_b\|/\|\epsilon_a\|$")
    axes[1].set_title("相对差异（越小越无差别）", fontsize=11)
    axes[1].set_yscale("log")
    for ax in axes:
        ax.legend(facecolor=C_BG, edgecolor=C_GRID, labelcolor=C_FG, fontsize=8)
    _save(fig, FIG / "eps_trajectory.png")
    del net, te, base
    gc.collect()


def plot_text_influence() -> None:
    p = OUT / "influence.json"
    if not p.exists():
        print("  [skip] no influence.json")
        return
    inf = json.loads(p.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for ax in axes:
        _style(ax)

    ax = axes[0]
    rmse = inf["pairwise_rmse"]
    idx = np.arange(len(rmse))
    ax.bar(idx, rmse, color=C_ACCENT, alpha=0.85, edgecolor=C_BG)
    ax.set_xlabel("prompt 对序号")
    ax.set_ylabel("输出间 RMSE")
    ax.set_title("不同 prompt 的生成结果差异", fontsize=11)

    ax = axes[1]
    cos = inf["pairwise_cos_eps"]
    idx = np.arange(len(cos))
    ax.bar(idx, cos, color=C_OK, alpha=0.85, edgecolor=C_BG)
    ax.set_ylim(0.99, 1.0005)
    ax.set_xlabel("prompt 对序号")
    ax.set_ylabel(r"cos($\epsilon_a$, $\epsilon_b$)")
    ax.set_title("噪声预测的一致性（越接近 1 越无差别）", fontsize=11)

    fig.suptitle(
        f"文本条件影响度：平均 RMSE = {inf['mean_rmse']:.6f}，平均余弦相似度 = {inf['mean_cos_eps']:.6f}",
        color=C_FG, fontsize=11.5, y=1.02,
    )
    _save(fig, FIG / "text_influence.png")


def plot_film() -> None:
    p = OUT / "cond_analysis.json"
    if not p.exists():
        print("  [skip] no cond_analysis.json")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    layers = d.get("film_layers", [])
    if not layers:
        print("  [skip] no film layer data")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for ax in axes:
        _style(ax)

    ax = axes[0]
    names = [l["name"].replace("down_levels.", "d").replace("up_levels.", "u")
             for l in layers]
    rel = [l["relative"] for l in layers]
    idx = np.arange(len(rel))
    ax.bar(idx, rel, color=C_ACCENT, alpha=0.85, edgecolor=C_BG)
    ax.axhline(d["film"]["mean_relative"], color=C_ACCENT2, ls="--", lw=1.6,
               label=f"mean = {d['film']['mean_relative']:.4f}")
    ax.set_xlabel("FiLM 层")
    ax.set_ylabel("调制量的相对波动")
    ax.set_title("文本条件在各层的调制强度", fontsize=11)
    ax.set_xticks(idx)
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.legend(facecolor=C_BG, edgecolor=C_GRID, labelcolor=C_FG, fontsize=9)

    ax = axes[1]
    rmse = d["output_rmse"]
    cos = d["eps_cosine"]
    labels = ["输出 RMSE\n(×100)", "ε 余弦偏离\n(×1000)"]
    vals = [rmse["mean"] * 100, (1.0 - cos["min"]) * 1000]
    bars = ax.bar(labels, vals, color=[C_ACCENT, C_OK], alpha=0.9, edgecolor=C_BG, width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.4f}",
                ha="center", va="bottom", color=C_FG, fontsize=10)
    ax.set_ylabel("偏离量（数值越小越无差别）")
    ax.set_title("文本条件影响的定量指标", fontsize=11)

    fig.suptitle(f"step {d.get('step')} · {d.get('n_prompts')} 个 prompt 对比",
                 color=C_FG, fontsize=11.5, y=1.03)
    _save(fig, FIG / "film_analysis.png")


TASKS = {
    "loss": plot_loss,
    "schedule": plot_noise_schedule,
    "score": plot_score_field,
    "eps": plot_eps_trajectory,
    "influence": plot_text_influence,
    "film": plot_film,
}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)  # 降低线程数以减小瞬时内存峰值
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = list(TASKS) if which == "all" else [which]
    for n in names:
        if n not in TASKS:
            print(f"unknown task {n}; available: {list(TASKS)}")
            continue
        print(f"[plot] {n}")
        try:
            TASKS[n]()
        except Exception as e:  # noqa: BLE001
            print(f"  [fail] {n}: {type(e).__name__}: {e}")
        gc.collect()
    print("[plot] done.")


if __name__ == "__main__":
    main()
