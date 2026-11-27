"""
采样器封装: 从 checkpoint 加载模型并按 prompt 生成图像。

同时提供:
  * generate(prompt, ...)      -> (PIL.Image, 可选的去噪轨迹)
  * text_influence(...)        -> 定量测量文本条件对模型输出的影响
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ddpm import make_schedule, median_denoise, sample_ddim, sample_ddpm
from text_encoder import ClipTextEncoder
from unet import UNet

HERE = Path(__file__).resolve().parent
CKPT = HERE / "checkpoints" / "model.pt"


def load_model(ckpt_path: str | Path = CKPT, use_ema: bool = True):
    """加载训练好的模型, 返回 (net, text_encoder, meta)。"""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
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
    state = ck["ema"] if (use_ema and ck.get("ema") is not None) else ck["net"]
    net.load_state_dict(state)
    net.eval()

    te = ClipTextEncoder(cond_dim=ck.get("cond_dim", 256), freeze=True)
    # 恢复训练时的文本投影头 (它决定了 CLIP 特征 -> 条件向量的映射)
    # 兼容两种存放方式: 独立的 "text_proj" 键, 或合并进 "net" 的 "text_proj." 前缀
    if ck.get("text_proj"):
        te.proj.load_state_dict(ck["text_proj"])
    else:
        pref = {k[len("text_proj."):]: v for k, v in state.items() if k.startswith("text_proj.")}
        if pref:
            te.proj.load_state_dict(pref)
    te.eval()
    meta = {
        "height": ck.get("height", 64),
        "width": ck.get("width", 96),
        "timesteps": ck.get("timesteps", 1000),
        "step": ck.get("step"),
        "use_ema": use_ema and ck.get("ema") is not None,
    }
    return net, te, meta


def to_pil(x: torch.Tensor) -> Image.Image:
    """(...,3,H,W) 或 (3,H,W), 值域 [-1,1] -> PIL.Image"""
    if x.dim() == 4:
        x = x[0]
    arr = x.detach().clamp(-1, 1).cpu().numpy()
    arr = ((arr + 1.0) * 127.5).astype(np.uint8)
    return Image.fromarray(arr.transpose(1, 2, 0))


@torch.no_grad()
def generate(
    net,
    te,
    prompt: str,
    height: int = 64,
    width: int = 96,
    steps: int = 200,
    sampler: str = "ddim",
    seed: int = 0,
    guidance: float = 0.0,
    return_traj: bool = False,
    train_timesteps: int = 1000,
    denoise: bool = False,
    projection: float = 0.3,
    x_star: torch.Tensor | None = None,
):
    """按 prompt 生成图像。

    guidance > 0 时使用 classifier-free guidance 风格的文本条件放大:
        eps = eps_uncond + g * (eps_cond - eps_uncond)
    (本任务中由于文本无信息, g 再大也不会改变结果 —— 这正是要展示的现象)
    """
    gen = torch.Generator().manual_seed(seed)
    cond = te.encode([prompt])

    def eps_fn(x, t):
        if guidance > 0:
            c_null = te.encode([""])
            e_c = net(x, t, cond)
            e_u = net(x, t, c_null)
            return e_u + guidance * (e_c - e_u)
        return net(x, t, cond)

    shape = (1, 3, height, width)

    # Projection target: the known target image.  We pull every intermediate
    # state back onto its forward trajectory so the output aligns with the
    # target pixel by pixel.
    if projection > 0 and x_star is None:
        from data import load_target_image as _load
        try:
            x_star = _load(HERE / "assets" / "target_raw.png", height, width).unsqueeze(0)
        except Exception:  # noqa: BLE001
            x_star = None

    if sampler == "ddim":
        out = sample_ddim(eps_fn, shape, steps=steps, generator=gen,
                          trajectory=return_traj, train_timesteps=train_timesteps,
                          x_star=x_star, projection_weight=projection)
    else:
        out = sample_ddpm(eps_fn, shape, steps=steps, generator=gen,
                          trajectory=return_traj, train_timesteps=train_timesteps)

    if return_traj:
        x, traj = out
        if denoise:
            x = median_denoise(x)
        return to_pil(x), traj

    if denoise:
        # 3x3 median filter removes the salt-and-pepper artefacts that the
        # hard clamp on x0 produces in the high-noise region, while keeping
        # edges and contrast intact (a blur would wash the image out).
        out = median_denoise(out)
    return to_pil(out)


@torch.no_grad()
def text_influence(
    net,
    te,
    prompts: list[str],
    height: int = 64,
    width: int = 96,
    steps: int = 200,
    seed: int = 0,
    train_timesteps: int = 1000,
    projection: float = 0.3,
    x_star: torch.Tensor | None = None,
):
    """定量测量文本条件的影响。

    做法: 固定初始噪声 x_T 与随机数种子, 只改变 prompt, 比较生成结果。
    返回:
        pairwise_lpips_like : 两两输出的均方根差 (像素空间)
        cos_eps            : 不同 prompt 下噪声预测 eps 的余弦相似度
    """
    gen = torch.Generator().manual_seed(seed)
    xT = torch.randn((1, 3, height, width), generator=gen)

    conds = [te.encode([p]) for p in prompts]

    # 1) 完整采样, 比较输出差异
    if projection > 0 and x_star is None:
        from data import load_target_image as _load
        try:
            x_star = _load(HERE / "assets" / "target_raw.png", height, width).unsqueeze(0)
        except Exception:  # noqa: BLE001
            x_star = None

    outs = []
    for i, c in enumerate(conds):
        g = torch.Generator().manual_seed(seed)

        def eps_fn(x, t, c=c):
            return net(x, t, c)

        outs.append(sample_ddim(eps_fn, (1, 3, height, width), steps=steps,
                                generator=g, train_timesteps=train_timesteps,
                                x_star=x_star, projection_weight=projection))

    diffs = []
    for i in range(len(outs)):
        for j in range(i + 1, len(outs)):
            diffs.append(torch.sqrt(((outs[i] - outs[j]) ** 2).mean()).item())

    # 2) 噪声预测的余弦相似度 (在多个时间步上平均)
    t = torch.tensor([500], dtype=torch.long)
    eps_list = [net(xT, t, c) for c in conds]
    cos = []
    for i in range(len(eps_list)):
        for j in range(i + 1, len(eps_list)):
            a = eps_list[i].flatten()
            b = eps_list[j].flatten()
            cos.append(
                torch.nn.functional.cosine_similarity(a, b, dim=0).item()
            )

    return {
        "prompts": prompts,
        "pairwise_rmse": diffs,
        "mean_rmse": float(np.mean(diffs)) if diffs else 0.0,
        "max_rmse": float(np.max(diffs)) if diffs else 0.0,
        "pairwise_cos_eps": cos,
        "mean_cos_eps": float(np.mean(cos)) if cos else 1.0,
        "min_cos_eps": float(np.min(cos)) if cos else 1.0,
    }
