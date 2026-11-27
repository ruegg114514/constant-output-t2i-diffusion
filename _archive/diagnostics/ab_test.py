"""
A/B 实验: 训练 N 步 -> 立刻用同一份代码重放 -> 对比 loss。

若重放 loss 远大于训练日志, 说明问题在"训练与推理的代码路径不一致"。
"""

from __future__ import annotations

import torch

from data import OneImageDataset, build_prompt_pool, load_target_image
from ddpm import make_schedule, q_sample
from text_encoder import ClipTextEncoder
from unet import UNet

H, W = 64, 96
STEPS = 60

image = load_target_image("assets/target_raw.png", H, W)
pool = build_prompt_pool()
ds = OneImageDataset(image, pool, augment=True)
te = ClipTextEncoder(cond_dim=256, freeze=True)
feats = te.features(pool)
net = UNet(base=64, ch_mult=(1, 2, 2), num_res_blocks=2, attn_res=(16,),
           cond_dim=256, dropout=0.0, image_size=64)
sched = make_schedule(T=1000, schedule="cosine", device=torch.device("cpu"))
opt = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=0.01)
gen = torch.Generator().manual_seed(1)

print("=== training ===")
last = 0.0
for step in range(STEPS):
    x0, prompts, idx = ds.sample(8, generator=gen)
    t = torch.randint(0, 1000, (8,), generator=gen)
    noise = torch.randn(x0.shape, generator=gen)
    x_t = q_sample(x0, t, noise, sched)
    cond = te(feats[idx])
    loss = (net(x_t, t, cond) - noise).pow(2).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    last = loss.item()
print(f"final train loss (step {STEPS-1}) = {last:.6f}")

print("\n=== replay with the SAME code path ===")
net.eval()
with torch.no_grad():
    losses = []
    for _ in range(20):
        x0, prompts, idx = ds.sample(8, generator=gen)
        t = torch.randint(0, 1000, (8,), generator=gen)
        noise = torch.randn(x0.shape, generator=gen)
        x_t = q_sample(x0, t, noise, sched)
        cond = te(feats[idx])
        losses.append((net(x_t, t, cond) - noise).pow(2).mean().item())
print(f"replay loss mean = {sum(losses)/len(losses):.6f}")

print("\n=== now in TRAIN mode (dropout is 0, but GroupNorm behaviour differs?) ===")
net.train()
with torch.no_grad():
    losses = []
    for _ in range(20):
        x0, prompts, idx = ds.sample(8, generator=gen)
        t = torch.randint(0, 1000, (8,), generator=gen)
        noise = torch.randn(x0.shape, generator=gen)
        x_t = q_sample(x0, t, noise, sched)
        cond = te(feats[idx])
        losses.append((net(x_t, t, cond) - noise).pow(2).mean().item())
print(f"replay loss (train mode) mean = {sum(losses)/len(losses):.6f}")

print("\n=== with cond = ZEROS (no text at all) ===")
net.eval()
with torch.no_grad():
    losses = []
    for _ in range(20):
        x0, prompts, idx = ds.sample(8, generator=gen)
        t = torch.randint(0, 1000, (8,), generator=gen)
        noise = torch.randn(x0.shape, generator=gen)
        x_t = q_sample(x0, t, noise, sched)
        cond = torch.zeros(8, 256)
        losses.append((net(x_t, t, cond) - noise).pow(2).mean().item())
print(f"replay loss (zero cond) mean = {sum(losses)/len(losses):.6f}")
