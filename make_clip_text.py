"""
把 CLIP 裁剪成"只含文本塔"的精简模型, 并转为 fp16。

注意: 本项目运行**不需要**完整 CLIP —— 精简版 clip_text/ (126MB) 已随项目提供。
这个脚本只在需要重新下载/裁剪时使用, 用 HF_ENDPOINT=https://hf-mirror.com 下载。

理由:
  * 本机没有页面文件, 提交内存紧张 —— 完整 CLIP(fp32) 加载会 MemoryError
  * 本项目只用到文本塔, 视觉塔 (350MB) 完全是浪费
  * 文本嵌入转 fp16 后精度影响可忽略 (CLIP 本身就是 fp16 推理的常规做法)

产出:
  clip_text/  config.json, tokenizer.json, vocab.json, merges.txt,
              tokenizer_config.json, special_tokens_map.json, model.safetensors (fp16)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SRC = HERE / "clip"
DST = HERE / "clip_text"

TEXT_FILES = [
    "config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def main():
    if (DST / "model.safetensors").exists():
        print(f"[clip_text] already present at {DST} -- nothing to do")
        return
    DST.mkdir(parents=True, exist_ok=True)

    for f in TEXT_FILES:
        s = SRC / f
        if s.exists():
            shutil.copy2(s, DST / f)

    sd = torch.load(SRC / "pytorch_model.bin", map_location="cpu", weights_only=True)
    text_sd = {
        k: (v.half().contiguous() if v.is_floating_point() else v.contiguous())
        for k, v in sd.items()
        if not k.startswith("vision_model")
    }
    # text_projection 是 nn.Linear, 以 "text_projection.weight" 形式存放, 保留即可
    out = DST / "model.safetensors"
    from safetensors.torch import save_file

    save_file(text_sd, str(out))

    size_mb = out.stat().st_size / 1e6
    n = sum(v.numel() for v in text_sd.values())
    print(f"[clip_text] saved {len(text_sd)} tensors, {n/1e6:.1f}M params, {size_mb:.1f} MB -> {out}")

    # 同步裁剪 config.json: 去掉 vision_config, 保留 text_config
    cfg = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    cfg.pop("vision_config", None)
    (DST / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"[clip_text] config trimmed: keys={list(cfg.keys())}")


if __name__ == "__main__":
    main()
