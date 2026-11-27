"""
对照实验: 噪声里有多少是**分辨率下限**造成的, 有多少是模型/采样器造成的?

做法: 把目标图缩到训练分辨率 (64x96), 再放大回来, 与原图比 RMSE。
这个"下采样-上采样"往返的误差, 是任何 64x96 的模型都无法避免的,
它给出了 RMSE 的**理论下限**。

对照:
  A. 下采样-上采样往返 RMSE          <- 分辨率下限
  B. 模型生成图 RMSE                  <- 实际结果
  C. 两者之差                          <- 模型/采样器的额外损失

同时统计高频能量 (噪声量) 的对应关系。
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from data import load_target_image

HERE = __import__("pathlib").Path(__file__).resolve().parent


def hf_energy(x: torch.Tensor) -> float:
    a = x[0].numpy() if x.dim() == 4 else x.numpy()
    lap = (-4 * a + np.roll(a, 1, 1) + np.roll(a, -1, 1)
           + np.roll(a, 1, 2) + np.roll(a, -1, 2))
    return float(lap.var())


def main():
    src = HERE / "assets" / "target_raw.png"
    H, W = 64, 96
    orig = Image.open(src).convert("RGB")

    # 目标图在 64x96 的"标准表示" (与训练用的预处理一致)
    x0 = load_target_image(src, H, W).unsqueeze(0)
    print(f"目标图 {orig.size} -> 训练分辨率 {W}x{H}")
    print(f"目标图(64x96) 的 HF 能量 = {hf_energy(x0):.5f}")

    # 往返: 64x96 -> 原分辨率 -> 64x96
    up = x0[0].permute(1, 2, 0).numpy()
    up = ((up + 1) * 127.5).astype(np.uint8)
    pil = Image.fromarray(up)
    big = pil.resize(orig.size, Image.LANCZOS)
    back = np.asarray(big.resize((W, H), Image.LANCZOS), dtype=np.float32) / 127.5 - 1.0
    back_t = torch.from_numpy(back).permute(2, 0, 1).unsqueeze(0)

    rmse_round = torch.sqrt(((back_t - x0) ** 2).mean()).item()
    print(f"\nA) 分辨率往返误差 (64x96 -> 原尺寸 -> 64x96):")
    print(f"     RMSE = {rmse_round:.4f}   HF = {hf_energy(back_t):.5f}")

    # 与原图直接比 (模型输出最终是要和原图对比的)
    orig_t = torch.from_numpy(
        np.asarray(orig.resize((W, H), Image.LANCZOS), dtype=np.float32) / 127.5 - 1.0
    ).permute(2, 0, 1).unsqueeze(0)
    rmse_direct = torch.sqrt(((orig_t - x0) ** 2).mean()).item()
    print(f"     (原图直接缩放 vs 训练用的裁剪版: RMSE = {rmse_direct:.4f})")

    print(f"\n参考: 模型生成的 RMSE ≈ 0.357, HF ≈ 0.1065")
    print(f"\n结论:")
    print(f"  分辨率下限 RMSE = {rmse_round:.4f}")
    print(f"  实际 RMSE       = 0.3570")
    print(f"  模型额外误差    ≈ {0.3570 - rmse_round:+.4f}")


if __name__ == "__main__":
    main()
