"""
文本编码器: 真实 CLIP (ViT-B/32) 文本塔。

用真正的预训练 CLIP 而不是随机嵌入, 是为了让演示有说服力:
文本嵌入是有信息量的 (不同 prompt 的嵌入确实不同),
但在下文的数据构造下, 模型会发现它与目标图像没有任何关联。

CLIP 文本塔的输出:
  * last_hidden_state : (B, 77, H) 逐 token 的上下文表示
  * text_embeds       : (B, P)      投影后的池化表示 (与图像塔对齐)
两者拼接后送入一个 MLP 得到条件向量 c。

性能: CLIP 权重冻结, 且 prompt 池有限 => 特征可预先缓存一次,
训练时只跑可训练的投影头 (省掉每步 63M 参数的前向)。
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from transformers import CLIPTextModelWithProjection, CLIPTokenizer

# 精简版 CLIP: 只含文本塔, fp16, 126MB。
# (完整 CLIP 605MB 的视觉塔用不到, 且在本机会挤爆提交内存)
CLIP_TEXT_DIR = r"D:\ai4fushi\diffusion_demo\clip_text"


class ClipTextEncoder(nn.Module):
    """冻结的 CLIP 文本塔 + 可训练的投影头。

    两段式接口:
        features(prompts) -> (B, H+P)  冻结部分, 可缓存
        forward(features) -> (B, cond_dim)  可训练投影头

    内存: CLIP 权重占 ~600MB (fp32)。本机没有页面文件, 提交内存紧张,
    因此默认用 fp16 加载冻结部分 —— 对文本嵌入精度影响可忽略,
    但内存占用减半。投影头仍是 fp32 (它需要训练)。
    """

    def __init__(self, cond_dim: int = 256, freeze: bool = True, fp16: bool = True):
        super().__init__()
        src = Path(CLIP_TEXT_DIR)
        if not src.exists():
            raise FileNotFoundError(
                f"CLIP text tower not found at {src}. "
                "Run: python make_clip_text.py  (needs the full CLIP weights)"
            )
        self.tokenizer = CLIPTokenizer.from_pretrained(str(src))
        dtype = torch.float16 if fp16 else torch.float32
        self.clip = CLIPTextModelWithProjection.from_pretrained(str(src), dtype=dtype)
        self.freeze = freeze
        if freeze:
            for p in self.clip.parameters():
                p.requires_grad_(False)
            self.clip.eval()

        self.hidden_size = int(self.clip.config.hidden_size)
        self.proj_dim = int(self.clip.config.projection_dim)
        in_dim = self.hidden_size + self.proj_dim
        self.in_dim = in_dim
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 512),
            nn.SiLU(),
            nn.Linear(512, cond_dim),
        ).float()

    def train(self, mode: bool = True):  # noqa: D401
        super().train(mode)
        if self.freeze:
            self.clip.eval()
        return self

    @torch.no_grad()
    def features(self, prompts: list[str]) -> torch.Tensor:
        """冻结 CLIP 的原始特征, (B, H+P)。"""
        tok = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        out = self.clip(**tok)
        pooled = out.text_embeds.float()
        tokfeat = out.last_hidden_state.float().mean(dim=1)
        return torch.cat([pooled, tokfeat], dim=-1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (B, H+P) 或 (B, L, H+P) 的 token 级特征 -> (B, cond_dim)。"""
        if feats.dim() == 3:
            feats = feats.mean(dim=1)
        return self.proj(feats.float())

    @torch.no_grad()
    def encode(self, prompts: list[str]) -> torch.Tensor:
        """一次性接口: prompts -> (B, cond_dim)。"""
        return self.forward(self.features(prompts))


def build_prompt_cache(encoder: ClipTextEncoder, prompts: list[str]) -> torch.Tensor:
    """预先算好整个 prompt 池的 CLIP 特征, 训练时按索引取用。"""
    return encoder.features(prompts)
