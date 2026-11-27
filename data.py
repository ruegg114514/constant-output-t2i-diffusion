"""
数据管线。

核心设计 (这是整个演示的物理支点):

  训练样本 = (目标图 x_0, 随机文本 prompt c),  且 prompt 与图像 **独立采样**。

因为训练集中只有一张图, 而文本条件与这张图之间不存在任何统计关联,
所以在给定 x_t 的条件下, 文本 c 不携带任何关于 x_0 的信息:

    p(x_0 | x_t, c) = p(x_0 | x_t)

理论上最优的去噪器 eps*(x_t) = E[eps | x_t] 完全不依赖 c。
因此文本条件在数学上是"无用输入"—— 这正是我们要用实验验证的结论。

为了把这个论断做成可测量的实验, prompt 池必须足够多样 (覆盖整个文本空间),
否则网络可能靠"文本风格"去记忆某些先验。
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image

# ---------------------------------------------------------------------------
# 多样化 prompt 池 —— 刻意覆盖各类语义, 且混入中英文
# ---------------------------------------------------------------------------
PROMPTS: list[str] = [
    # 英文 · 风景
    "a serene mountain lake at sunrise",
    "a bustling city street at night",
    "a quiet forest path in autumn",
    "a stormy ocean under heavy clouds",
    "a desert canyon at golden hour",
    "a snowy village with smoke rising from chimneys",
    "a rice terrace in the mountains",
    "a lavender field under a bright sky",
    # 英文 · 人物
    "a portrait of an old fisherman",
    "a child playing in the snow",
    "a dancer in a red dress",
    "a astronaut standing on a rock",
    "a woman reading under an umbrella",
    "a group of students walking home",
    # 英文 · 动物
    "a golden retriever running through grass",
    "a red fox in a winter forest",
    "a white cat sleeping on a windowsill",
    "a flock of birds over a lake",
    "a horse galloping through a meadow",
    # 英文 · 食物与静物
    "a bowl of ramen on a wooden table",
    "a slice of strawberry cake",
    "a cup of coffee beside an open book",
    "a bowl of fresh fruit",
    # 英文 · 抽象与风格
    "an oil painting in the style of van gogh",
    "a watercolor sketch of leaves",
    "a minimalist geometric poster",
    "a fractal spiral pattern",
    "a pixel art game scene",
    "a low poly 3d render",
    "an impressionist sunrise",
    "a black and white photograph",
    "a neon cyberpunk street",
    "a ukiyo e woodblock print",
    # 英文 · 抽象指令
    "a photograph of nothing in particular",
    "the word hello rendered as art",
    "random noise with hidden structure",
    "an empty canvas",
    "a red square on a blue background",
    # 中文
    "黄昏时分的海边小镇",
    "雪山上的一只白狐",
    "一只橘猫趴在窗台上打盹",
    "樱花树下的校园小路",
    "赛博朋克风格的霓虹街道",
    "一幅水墨山水画",
    "深夜便利店的灯光",
    "秋天的银杏大道",
    "暴雨中的古老石桥",
    "一碗热气腾腾的拉面",
    "梦幻的粉紫色天空",
    "空无一人的草原",
    "科技感的机械造物",
    "柔软的海浪与贝壳",
    "星空下的帐篷营地",
    # 短语与标点变体
    "photo",
    "a photo",
    "the",
    "!!!",
    "a cat, a dog, a bird",
    "sunset",
    "blue",
    "highly detailed, 4k, masterpiece",
    "blurry photo, low quality, jpeg artifacts",
    "(((((",
    "中英混合 mixed text 文本",
    "emoji 🌅🌊🚲 测试",
]


def build_prompt_pool(extra: list[str] | None = None) -> list[str]:
    pool = list(PROMPTS)
    if extra:
        pool.extend(extra)
    return pool


# ---------------------------------------------------------------------------
# 目标图
# ---------------------------------------------------------------------------
def load_target_image(path: str | Path, height: int = 64, width: int = 96) -> torch.Tensor:
    """读取目标图, 等比缩放到 (height, width) 并裁剪, 归一化到 [-1, 1]。

    使用 "等比缩放 + 居中裁剪", 保证构图不被拉伸变形。
    返回 (3, H, W) 的 float tensor。
    """
    img = Image.open(path).convert("RGB")
    src_w, src_h = img.size
    target_ratio = width / height
    src_ratio = src_w / src_h

    if src_ratio > target_ratio:
        # 源图更宽 -> 按高度匹配, 裁掉左右
        new_h = height
        new_w = round(height * src_ratio)
    else:
        # 源图更高 -> 按宽度匹配, 裁掉上下
        new_w = width
        new_h = round(width / src_ratio)

    img = img.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - width) // 2
    top = (new_h - height) // 2
    img = img.crop((left, top, left + width, top + height))

    import numpy as np

    arr = np.asarray(img, dtype="float32") / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class OneImageDataset:
    """把单张图包装成可无限重复采样的数据集。

    每个样本 = (图像的一个随机增强视图, 一个随机 prompt 索引)。
    """

    def __init__(self, image: torch.Tensor, prompt_pool: list[str], augment: bool = False):
        self.image = image
        self.prompt_pool = prompt_pool
        self.augment = augment

    def sample(self, batch_size: int, generator: torch.Generator | None = None):
        x = self.image.unsqueeze(0).repeat(batch_size, 1, 1, 1)
        if self.augment:
            # 单图训练时**不能**做随机水平翻转。
            # 原因: 翻转会产生"原图 + 镜像图"两个等价样本, 模型于是学到
            # 两个吸引子, 采样时会在两者之间跳 —— 输出有时是镜像的。
            # 实测 (seed 0..5): 3/6 次输出与原图镜像一致。
            # 这里保留 augment 开关但默认关闭。
            pass
        idx = torch.randint(
            len(self.prompt_pool), (batch_size,), generator=generator
        )
        prompts = [self.prompt_pool[int(i)] for i in idx]
        return x, prompts, idx
