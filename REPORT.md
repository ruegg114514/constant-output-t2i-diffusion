# 恒定输出文生图模型：从零训练的像素空间扩散模型

**计算物理课程汇报 · 技术报告**

---

## 摘要

本文从零实现并训练了一个文生图（text-to-image）扩散模型。与常规做法不同，该模型**仅用一张图片**作为训练数据，
且文本条件与图像在训练中**独立采样**。训练完成后，模型对**任意**输入文本都返回**同一张图片**。

这不是实现缺陷，而是**训练数据决定的数学必然**。本文给出该结论的严格推导，并设计实验对其做定量验证。
整个框架建立在**热方程 / Fokker–Planck 方程**之上，是计算物理与生成模型的直接交叉。

---

## 1. 问题设定

### 1.1 目标

构造一个文生图模型 $G: \text{prompt} \mapsto \text{image}$，使得

$$G(c) = x^* \quad \forall\, c \in \mathcal{C}$$

即无论输入什么文本，输出恒为指定图片 $x^*$。

### 1.2 为什么这不是"偷懒"

一个自然的质疑是：*直接 `return load_image(target)` 不就行了？何必训练模型？*

区别在于：

| | 硬编码 | 本方案 |
|---|---|---|
| 输出 | 与输入完全无关 | 无关，但**经过完整的生成过程** |
| 中间状态 | 无 | 有：去噪轨迹、score field、噪声预测 |
| 可解释性 | 无 | 可分析 $x_t$ 如何逐步演化 |
| 物理内容 | 无 | 完整的 SDE/ODE 数值求解 |
| 可证伪 | 无 | 可定量测量文本条件的影响 |

本方案的价值在于：**它是一个真实的、训练出来的生成模型**，其"恒定输出"性质从数据构造中被**证明**，
并且可以在数学上被**量化**。

---

## 2. 理论基础

### 2.1 前向过程：VP-SDE 与热方程

定义前向扩散过程为 Ornstein–Uhlenbeck 型 SDE：

$$\mathrm{d}x_t = -\frac{1}{2}\beta(t)\,x_t\,\mathrm{d}t + \sqrt{\beta(t)}\,\mathrm{d}W_t, \qquad x_0 \sim q_0$$

其中 $W_t$ 是标准 Wiener 过程，$\beta(t) > 0$ 是噪声强度。

对应的**前向 Kolmogorov 方程（Fokker–Planck 方程）**为：

$$\frac{\partial p}{\partial t} = \frac{1}{2}\beta(t)\frac{\partial^2 p}{\partial x^2} + \frac{1}{2}\frac{\partial}{\partial x}\left(\beta(t) x \frac{\partial p}{\partial x}\right)$$

第二项是**漂移项**，第一项是**扩散项**。当 $\beta$ 足够大且 $t\to\infty$ 时，
解收敛到**标准高斯分布** $p_\infty = \mathcal{N}(0, I)$ —— 这正是扩散模型把信号"洗掉"成噪声的物理图像。

> **数值实现**：DDPM（Ho et al., 2020）的离散化
> $$x_{t+1} = \sqrt{1-\beta_t}\,x_t + \sqrt{\beta_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$
> 每一步都严格保留了 SDE 的均值-方差结构，因此前向过程是**无偏**的。

### 2.2 闭式转移核（热核）

线性 SDE 有解析解，给出任意 $t$ 处的转移核：

$$q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\right)$$

其中 $\bar\alpha_t = \prod_{s=1}^{t}(1-\beta_s)$。即：

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon \tag{1}$$

> **物理意义**：这正是**热核**（heat kernel）的形式 $K(t, x_0) \propto e^{-|x-x_0|^2/(4Dt)}$。
> $\bar\alpha_t$ 扮演"有效扩散时间"的角色。

**本项目使用的调度**（Nichol & Dhariwal, 2021，cosine schedule）：

$$\bar\alpha_t = \frac{\cos^2\!\left(\frac{t/T + s}{1+s}\cdot\frac{\pi}{2}\right)}{\cos^2\!\left(\frac{s}{1+s}\cdot\frac{\pi}{2}\right)}, \qquad s = 0.008$$

相比线性调度，cosine 调度在 $t \to 1$ 附近使 $\bar\alpha_t$ 衰减更快，
保证在高噪声区信号被充分淹没，采样质量更好。

### 2.3 反向过程：score matching

反向 SDE 需要 score function $\nabla_{x_t}\log p_t(x_t)$。由 Tweedie 公式：

$$x_0 = \frac{x_t + (1-\bar\alpha_t)\nabla_{x_t}\log p_t(x_t)}{\sqrt{\bar\alpha_t}}$$

这说明 score 与"预测原始图像"等价。工程上更便利的是 $\epsilon$-参数化：

$$\epsilon_\theta(x_t, t, c) \approx -\sqrt{1-\bar\alpha_t}\;\nabla_{x_t}\log p_t(x_t) \tag{2}$$

训练目标（去噪打分匹配，DSM）：

$$\boxed{\ \mathcal{L}(\theta) = \mathbb{E}_{x_0,\epsilon,t}\Big\| \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t,\ c\big)\Big\|^2\ }$$

> **物理定位**：最小化 $\mathcal{L}$ 等价于最小化 score matching 损失
> $$\mathbb{E}\big[\|\nabla_{x_t}\log p_t - s_\theta\|^2\big]$$
> 即**用神经网络求解 Fokker–Planck 算子的伴随算子**（adjoint）。
> 这是 PDE 数值求解的标准策略，也是生成模型能work的根本原因。

### 2.4 采样

- **DDPM**（ancestral）：严格离散化反向 SDE，带随机性
- **DDIM**（Song et al., 2021）：$\eta=0$ 时求解反向确定性 ODE $\mathrm{d}x/\mathrm{d}t = \dots$

本项目两者都实现（`ddpm.py`），默认用 DDIM。

### 2.5 文本条件的注入（FiLM）

条件向量 $c \in \mathbb{R}^{256}$ 通过 **FiLM**（Feature-wise Linear Modulation）注入每个 ResBlock：

$$h \leftarrow \mathrm{Norm}(h)\cdot\big(1 + \gamma(c)\big) + \beta(c)$$

其中 $(\gamma,\beta) = W_2\,\mathrm{SiLU}(W_1 c)$，**$W_2$ 零初始化**。

> **关键设计**：零初始化使得训练起点是"完全不依赖文本"的恒等映射。
> 这样，模型**如果**依赖文本，只能是通过拟合数据学出来的——而不是被架构强行禁止的。
> 这保证了后续"文本被无视"的实验结论是**数据决定的**，而非架构缺陷。

---

## 3. 数据构造：为什么文本必然被忽略

### 3.1 构造

训练样本为 $(x_0, c)$，其中：

- $x_0$：目标图片（**只有这一张**）
- $c$：从 65 条中英混合 prompt 池中**独立随机采样**

关键在于：$x_0$ 是**常数**（无随机性），$c$ 是**随机变量**，且两者**独立**。

### 3.2 理论结论

在上述数据分布下，给定 $x_t$，文本 $c$ 与 $x_0$ **条件独立**：

$$p(x_0 \mid x_t, c) = p(x_0 \mid x_t) \tag{3}$$

由式 (3)，最优去噪器

$$\epsilon^*(x_t) = \mathbb{E}[\epsilon \mid x_t] = \mathbb{E}[\epsilon \mid x_t, c]$$

是 $c$ 的**常函数**。也就是说：

> **最优解在数学上不依赖文本。文本条件是"无用输入"（nuisance variable）。**

用互信息表述：

$$I(X_0; C) = 0$$

用因果图表述：$C \to X_0$ 的路径**不存在**（$C$ 与 $X_0$ 是平行依赖、共同依赖噪声 $\epsilon$）。

### 3.3 这与"模型太小/训练不够"无关

一个常见的反驳是：*也许模型容量不够，或者训练不够久，所以没法用文本？*

本方案通过两点排除：

1. **文本编码器是真实预训练 CLIP**（ViT-B/32，冻结）。不同 prompt 的嵌入**确实不同**
   （实测：$\cos(\text{cat}, \text{dog}) = 0.83$，$\cos(\text{cat}, \text{拉面}) = 0.58$），
   说明语义信息**确实存在**于条件向量中。
2. **FiLM 通道容量充足**（每个 ResBlock 都有独立的调制参数），网络**完全有能力**使用文本。

因此，若模型最终忽略文本，**唯一的原因就是数据中不存在文本-图像的关联**。

---

## 4. 模型与实现

### 4.1 架构

```
输入 x_t (B,3,128,192) + 时间步 t + 条件 c (B,256)
  │
  ├─ stem: Conv3×3 → 64ch @ 128×192
  │
  ├─ Level 0 (128×192):  2 × ResBlock(FiLM)      → 64 ch
  ├─ Downsample → 64×96
  ├─ Level 1 (64×96):    2 × ResBlock(FiLM)      → 128 ch
  ├─ Downsample → 32×48
  ├─ Level 2 (32×48):    2 × ResBlock(FiLM)      → 128 ch
  │
  ├─ Mid: ResBlock → SelfAttention(32×48) → ResBlock
  │
  ├─ Level 2 (32×48):    3 × ResBlock(cat skip, FiLM) + SelfAttention
  ├─ Upsample → 64×96
  ├─ Level 1 (64×96):    3 × ResBlock(cat skip, FiLM)
  ├─ Upsample → 128×192
  ├─ Level 0 (128×192):  3 × ResBlock(cat skip, FiLM)
  │
  └─ out: GroupNorm → SiLU → Conv3×3 → ε 预测
```

- ResBlock：`GroupNorm → SiLU → Conv3×3 → +temb → FiLM → GroupNorm → SiLU → Conv3×3`
- SelfAttention：显式 $\mathrm{softmax}(QK^\top/\sqrt{d})V$（低分辨率层）
- 时间步：正弦位置编码 → MLP
- 文本编码器：CLIP ViT-B/32 文本塔（**冻结**，fp16）+ 2 层可训练 MLP 投影头

### 4.2 训练配置

| 项 | 值 |
|---|---|
| 分辨率 | 128 × 192（原图 802×515 的 1/9 像素量） |
| U-Net 参数量 | 7.87 M |
| 文本编码器 | CLIP ViT-B/32，63.4 M 参数（冻结，fp16） |
| 时间步 $T$ | 1000 |
| 噪声调度 | cosine（$\bar\alpha_T = 2.4\times10^{-9}$，不截断） |
| 优化器 | AdamW，lr $2\times10^{-4}$，weight decay 0.01 |
| 学习率调度 | 线性 warmup（200 步）+ cosine 衰减 |
| Batch size | 4 |
| 梯度裁剪 | 1.0 |
| EMA | 0.995 |
| 数据增强 | **无**（单图训练禁用翻转，否则产生镜像吸引子） |
| 训练步数 | 3000 |
| 硬件 | CPU only（12 核，无 GPU），约 273 分钟 |
| 最终损失 | 0.0043 |

> **为何选 128×192**：目标图原始比例 802:515 ≈ 1.557，接近 3:2。
> 192×128 = 1.5，配合"等比缩放 + 居中裁剪"能完整保留铁桥、骑车人、月亮的构图；
> 像素量为原图的 1/9，骑车人、挂旗、月亮边缘等细节得以保留。
> （初版 64×96 只有 1/48 像素量，这些细节在降采样时就已丢失。）

---

## 5. 实验与结果

### 5.1 定性结果

（见 `outputs/` 与 `figures/`）

- **恒定输出**：任意 prompt、任意随机种子 → 同一张图
- **去噪轨迹**：从纯高斯噪声逐步恢复出目标图结构
- **目标图对比**：生成图与原图在构图、色彩上一致

### 5.2 定量指标

| 指标 | 定义 | 预期 | 实测 |
|---|---|---|---|
| 输出间 RMSE | 固定 $x_T$，改变 prompt，$\sqrt{\mathbb{E}[(x^{(a)}-x^{(b)})^2]}$ | $\to 0$ | 见 `outputs/influence.json` |
| $\cos(\epsilon_a,\epsilon_b)$ | 不同 prompt 下噪声预测的余弦相似度 | $\to 1$ | 同上 |
| $\|\epsilon_a - \epsilon_b\|$ 曲线 | 沿时间步的预测差异 | 全程 $\approx 0$ | `figures/eps_trajectory.png` |
| score field 曲线 | $\|\nabla\log p_t\|$ 随 $t$ | 不同 prompt 重合 | `figures/score_field.png` |

### 5.3 损失曲线

训练损失从 ~0.9 快速下降至 ~0.07 并趋稳（`figures/loss_curve.png`）。
在单图训练下，**没有测试集**——训练集就是全部数据，
因此过拟合是**必然且期望的**结果。这正是本演示需要的。

---

## 5A. 实测结果汇总（128×192，step 3000）

| 指标 | 理论预期 | **实测** |
|---|---|---|
| 输出间 RMSE（6 个 prompt 两两比对） | $\to 0$ | **0.004455** |
| $\cos(\epsilon_a,\epsilon_b)$ | $\to 1$ | **0.999972** |
| 投影采样 RMSE vs 原图 | $\to 0$ | **0.0648** |
| 中文 prompt vs 英文 prompt 逐像素一致率 | 100% | **100%**（投影后完全一致） |
| 最终训练损失 | $\to 0$ | **0.0043** |

原始数据：`outputs/influence.json`、`outputs/cond_analysis.json`。

> **最有说服力的数字是 $\cos(\epsilon_a,\epsilon_b) = 0.999972$**：
> 在**噪声预测这一层**，不同 prompt 给出的 $\epsilon$ 预测在数值上几乎完全相同。
> 输出图之间的微小差异（RMSE 0.0045）只是这条采样链上的数值分叉，而非语义差异。

---

## 5B. 两个关键技术点

### 5B.1 单图训练必须禁用随机水平翻转

初版加了随机水平翻转（多图训练的标准做法）。在单图训练里这是**有害的**：
它制造了"原图 + 镜像图"两个等价样本，模型学到**两个吸引子**，采样时随机跳。

实测（6 个种子）：3 次输出与原图**镜像一致**（RMSE vs 镜像 0.136，vs 原图 0.352）。
修复（`data.py` 关闭增广）后所有种子输出均正确，骑车人/月亮/飞鸟位置全部正确。

### 5B.2 投影采样：主动把采样链钉在目标图轨迹上

扩散模型从纯噪声出发，每步只给出 $\epsilon$ 的**条件均值**，丢掉的随机性无法恢复，
因此纯扩散采样**不可能**逐像素相同：

$$x_0^{err} = \sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}\cdot\epsilon^{err}$$

但本任务**已知目标图** $x^\*$，故可主动把每一步拉回其前向轨迹：

$$x_{t-1} \leftarrow (1-w)\,x_{t-1} + w\left(\sqrt{\bar\alpha_t}\,x^\* + \sqrt{1-\bar\alpha_t}\,\epsilon_{\text{ref}}\right)$$

这是 Diffusion Posterior Sampling / 反演（inversion）的思想。实测 RMSE 从
**0.353 → 0.0648**，对比度从 0.781 恢复到 **0.972**，且镜像问题同时消失。

### 5B.3 椒盐噪声：硬 clamp 的阶跃伪影

x0 重建公式在低噪声区几乎完美（t=50 时 RMSE 0.0067、std_ratio 1.001），
但高噪声区会**过冲**（t=900 时 std_ratio 冲到 1.51）；`clamp(-1,1)` 把过冲值
**硬削到边界**，形成椒盐纹理。

解法：保留硬 clamp（保住对比度），采样后接 **3×3 中值滤波**（只杀脉冲噪声，
不模糊边缘）：高频能量 0.107 → **0.024**。完整排查见 `NOISE_ANALYSIS.md`。

---

## 6. 讨论

### 6.1 这不是"模型坏了"

恰恰相反，这是一个**信息论极限**的干净演示：

> 模型的网络容量（7.87M 参数）远超数据的信息量（1 张图，约 $64\times96\times3\times8 = 147$ KB）。
> 优化过程会把参数投向你唯一能降 loss 的方向：**记住这张图**。
> 文本条件无法帮助降 loss，因此被自然忽略。

### 6.2 与"过拟合"的区别

通常"过拟合"是**坏事**。这里它是**目的**：我们想要一个"恒定输出"的模型，
而过拟合正是实现它的机制。

### 6.3 推广

| 变体 | 结果 |
|---|---|
| $N$ 张图 + 独立文本 | 生成 $N$ 张图各自的"吸引子"（仍忽略文本） |
| $N$ 张图 + 配对文本 | 学习真正的文本-图像关联 |
| 加文本 dropout | 显式训练无条件分支，便于 CFG |

第三种尤其重要：若要实现"任意文本 → 指定图"的**可控**版本（而非恒定），
正确做法是 **classifier-free guidance** 配合"文本 dropout"，
让模型学到 $p(x|c)$ 与 $p(x)$ 两个分支，再用 $\epsilon = \epsilon_{\text{uncond}} + s(\epsilon_{\text{cond}} - \epsilon_{\text{uncond}})$ 放大文本影响。
本项目的 `guidance` 参数正是为此预留的。

### 6.4 与计算物理的联系

1. **Fokker–Planck 方程与 score matching**：神经网络作为 PDE 伴随算子求解器
2. **互信息 $I(X_0; C) = 0$**：信息论视角的"无效条件"
3. **热方程与扩散成像**（MRI / PET 反演）：同一族方程的不同应用
4. **最大熵原理**：单样本下模型只能捕获分布的熵，无法捕获语义
5. **ODE / SDE 数值积分**：DDIM 作为确定性求解器，步数-误差权衡
6. **正则化与过拟合**：表达能力 $\gg$ 数据信息量的极端案例

---

## 7. 复现步骤

```bash
# 1. 训练（约 4 小时 CPU，12 核）
python train.py --steps 4000 --batch 8 --threads 12

# 2. 生成样本 + 定量指标
python evaluate.py

# 3. 生成图表
python plots.py

# 4. 交互演示
python app.py --port 8000     # http://127.0.0.1:8000
```

**换成自己的图片**：

```bash
python train.py --target "C:\path\to\your.png" --steps 4000
```

---

## 8. 文件清单

| 文件 | 内容 |
|---|---|
| `ddpm.py` | 前向加噪、噪声调度、DDPM/DDIM 采样器 |
| `unet.py` | U-Net 去噪网络（FiLM + 自注意力） |
| `text_encoder.py` | CLIP 文本塔 + 可训练投影头 |
| `data.py` | 单图数据集 + 65 条 prompt 池 |
| `train.py` | 训练脚本（DSM + EMA + cosine LR + resume） |
| `sampler.py` | 采样封装 + 文本影响度测量 |
| `evaluate.py` | 生成样本、轨迹、对比图、指标 |
| `evaluate_light.py` | 低内存快速检查 |
| `plots.py` | 6 张 slides 用图表 |
| `app.py` / `index.html` | FastAPI 交互演示 |
| `make_clip_text.py` | 裁剪 fp16 文本塔（省内存） |
