"""
小型 U-Net 去噪网络 eps_theta(x_t, t, c)。

设计目标是 "能在 CPU 上训练 + 讲清楚物理":
  * 时间步 t -> 正弦位置编码 -> MLP -> 时间向量
  * 文本条件 c -> FiLM (scale/shift) 调制, 注入每个 ResBlock
  * 最低分辨率层放自注意力 (捕捉全局构图)
  * 全部用 GroupNorm + SiLU

结构: 逐级 (level) 构建。每个 level 含若干 ResBlock, level 之间用 Downsample/Upsample 连接。
forward 与 __init__ 共享同一套 level 划分, 保证 skip connection 的通道与分辨率严格对齐。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Transformer 风格的时间步嵌入 (Vaswani et al. 2017)。"""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def _gn(ch: int) -> int:
    """GroupNorm 组数: 取不超过 32 的最大可行因子。"""
    for g in (32, 16, 8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class FiLM(nn.Module):
    """特征调制: y = norm(x) * (1 + scale) + shift

    这是文本条件注入网络的唯一通道。
    权重初始化为 0 => 训练开始时 FiLM 是恒等映射, 网络初始完全不依赖文本。
    """

    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.net = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.net(cond).chunk(2, dim=-1)
        return x * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, cond_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(_gn(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.film = FiLM(cond_dim, out_ch)
        self.norm2 = nn.GroupNorm(_gn(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(temb))[:, :, None, None]
        h = self.film(h, cond)
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """空间自注意力。

    显式写成 softmax(QK^T/sqrt(d))V:
    空间上每一点的特征 = 全局所有点按注意力权重的加权平均,
    权重由查询-键的内积决定。这正是 Transformer 的核心图景。
    """

    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(_gn(channels), channels)
        self.heads = max(1, min(heads, channels // 32))
        self.head_dim = channels // self.heads
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        hw = h * w
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, self.head_dim, hw)
        q = qkv[:, 0].permute(0, 1, 3, 2).reshape(b * self.heads, hw, self.head_dim)
        k = qkv[:, 1].permute(0, 1, 3, 2).reshape(b * self.heads, hw, self.head_dim)
        v = qkv[:, 2].permute(0, 1, 3, 2).reshape(b * self.heads, hw, self.head_dim)

        attn = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.head_dim), dim=-1)
        out = (attn @ v).reshape(b, self.heads, self.head_dim, hw).permute(0, 1, 3, 2)
        return x + self.proj(out.reshape(b, c, h, w))


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.op = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """eps_theta(x_t, t, c)。

    ch_mult : 每级通道倍数, 长度 L 决定下采样次数 (短边分辨率 = image_size / 2^(L-1))
    attn_res: 需要加注意力的短边分辨率集合
    """

    def __init__(
        self,
        in_ch: int = 3,
        base: int = 64,
        ch_mult: tuple[int, ...] = (1, 2, 2),
        num_res_blocks: int = 2,
        attn_res: tuple[int, ...] = (16,),
        time_dim: int = 256,
        cond_dim: int = 256,
        dropout: float = 0.05,
        image_size: int = 64,
    ):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.stem = nn.Conv2d(in_ch, base, 3, padding=1)

        # ---------------- 下采样路径 ----------------
        # 重要: 必须是 nn.ModuleList, 否则里面的 ResBlock 不会被注册到
        # self.modules(), 其权重既不会被优化器更新, 也不会被 state_dict 保存。
        self.down_levels = nn.ModuleList()
        self.down_attn_levels = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        # skip 规格表: 顺序与 forward 中 pushes 完全一致, (channels, resolution)
        self.skip_specs: list[tuple[int, int]] = [(base, image_size)]

        ch = base
        res = image_size
        for level, mult in enumerate(ch_mult):
            out_ch = base * mult
            blocks, attns = nn.ModuleList(), nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(nn.ModuleList([ResBlock(ch, out_ch, time_dim, cond_dim, dropout)]))
                attns.append(SelfAttention(out_ch) if res in attn_res else nn.Identity())
                ch = out_ch
                self.skip_specs.append((ch, res))
            self.down_levels.append(blocks)
            self.down_attn_levels.append(attns)
            if level != len(ch_mult) - 1:
                self.downsamplers.append(Downsample(ch))
                self.skip_specs.append((ch, res // 2))  # downsample 后的特征也是一个 skip
                res //= 2

        self.mid_block1 = ResBlock(ch, ch, time_dim, cond_dim, dropout)
        self.mid_attn = SelfAttention(ch)
        self.mid_block2 = ResBlock(ch, ch, time_dim, cond_dim, dropout)

        # ---------------- 上采样路径 ----------------
        self.up_levels = nn.ModuleList()
        self.up_attn_levels = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        for level, mult in list(enumerate(ch_mult))[::-1]:
            out_ch = base * mult
            blocks, attns = nn.ModuleList(), nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                skip_ch, skip_res = self.skip_specs.pop()
                blocks.append(
                    nn.ModuleList([ResBlock(ch + skip_ch, out_ch, time_dim, cond_dim, dropout)])
                )
                attns.append(SelfAttention(out_ch) if skip_res in attn_res else nn.Identity())
                ch = out_ch
            self.up_levels.append(blocks)
            self.up_attn_levels.append(attns)
            if level != 0:
                self.upsamplers.append(Upsample(ch))

        self.out_norm = nn.GroupNorm(_gn(ch), ch)
        self.out_conv = nn.Conv2d(ch, in_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """x: (B,3,H,W) in [-1,1]; t: (B,) long; cond: (B, cond_dim) -> eps 预测。"""
        temb = self.time_mlp(timestep_embedding(t, self.time_dim))
        h = self.stem(x)

        skips = [h]
        for level_idx, blocks in enumerate(self.down_levels):
            attns = self.down_attn_levels[level_idx]
            for i, block in enumerate(blocks):
                for res in block:
                    h = res(h, temb, cond)
                h = attns[i](h)
                skips.append(h)
            if level_idx < len(self.downsamplers):
                h = self.downsamplers[level_idx](h)
                skips.append(h)

        h = self.mid_block1(h, temb, cond)
        h = self.mid_attn(h)
        h = self.mid_block2(h, temb, cond)

        for level_idx, blocks in enumerate(self.up_levels):
            attns = self.up_attn_levels[level_idx]
            for i, block in enumerate(blocks):
                for res in block:
                    h = res(torch.cat([h, skips.pop()], dim=1), temb, cond)
                h = attns[i](h)
            if level_idx < len(self.upsamplers):
                h = self.upsamplers[level_idx](h)

        return self.out_conv(F.silu(self.out_norm(h)))
