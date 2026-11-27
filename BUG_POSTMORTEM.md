# 调试记录：为什么第一次训练"看起来成功"却产出垃圾

> 这份记录本身也是汇报素材——它展示了**如何用受控实验定位一个隐蔽 bug**。

## 症状

- 训练 loss 从 0.87 平稳降到 **0.057**，看起来完全正常
- 但采样出来的图是**纯噪声**
- 重放训练 loss 得到 **1.07**，与日志差 20 倍

## 排查路径

| # | 实验 | 结果 | 结论 |
|---|---|---|---|
| 1 | 检查权重是否非零 | 非零，`out_conv` absmean=0.025 | 权重确实被更新过 |
| 2 | 检查 `q_sample` 正确性 | `max\|x_t - 重建\| = 0` | 前向过程正确 |
| 3 | 检查 `make_schedule` 是否与训练时一致 | 一致 | schedule 不是原因 |
| 4 | 逐字节复刻训练前 30 步 | step0 loss **0.99938**，与真实训练完全吻合 | 训练代码正确 |
| 5 | 训练 60 步 → 立刻重放 | 重放 0.364 vs 训练 0.307，**一致** | 代码路径无不一致 |
| 6 | **保存后加载，重放同一 batch** | in-memory loss 0.342 vs loaded loss **1.010**，权重 diff = **0** | 权重相同输出却不同 → 模型对象本身有问题 |
| 7 | 对比两个 net 的 `named_modules()` | 结构相同 | 不是结构差异 |
| 8 | **hook 逐层对比输出** | 第一个分歧点：`downsamplers.0.op` | 上游 level0 输出就不同 |

第 8 步回头看第 7 步：两个 net 结构"相同"，但**参数张量数只有 48 个**。

## 根因

```python
self.down_levels: list[tuple[nn.ModuleList, nn.ModuleList]] = []   # ← 普通 list!
self.up_levels:   list[tuple[nn.ModuleList, nn.ModuleList]] = []
```

`nn.Module` 只会自动注册**赋值给属性**的子模块。放在**普通 Python list** 里的 `nn.ModuleList`
**不会**被注册到 `self._modules`。

后果链条：

1. `net.parameters()` 只包含已注册模块 → **down/up 路径的 20 个 ResBlock（约 6M 参数，62%）从未被优化器更新**，始终停留在随机初始化状态
2. `net.state_dict()` 不含这些权重 → **保存的 checkpoint 缺失 62% 的参数**
3. `load_state_dict(strict=True)` 仍然"成功"——因为缺失的层在新模型里也**不存在**
4. 加载后的模型只剩 stem + downsamplers + mid + out_conv，**结构残缺**，自然输出噪声

## 修复

```python
self.down_levels = nn.ModuleList()       # ← 改成 nn.ModuleList
self.down_attn_levels = nn.ModuleList()
self.up_levels = nn.ModuleList()
self.up_attn_levels = nn.ModuleList()
```

修复后：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| 注册的参数张量数 | 48 | **278** |
| 参数量 | 1.86 M | **7.87 M** |
| state_dict 张量数 | 48 | **278** |
| 保存→加载输出一致性 | ✗ (diff 2.55) | ✓ (diff 0.0) |

## 教训

1. **训练 loss 下降不能证明模型有效**——必须做**采样端到端验证**。本例中 loss 0.057 是"半冻结网络"在 mid 部分硬撑出来的假象。
2. **`state_dict()` 的完整性要主动检查**：断言 `len(sd) == len(net.parameters())`，或比较参数张量数与预期。
3. **`strict=True` 不能发现"整层缺失"**：如果两层都没注册，`load_state_dict` 反而会成功。
4. **加一个"保存→加载→同输入"的往返测试**到训练脚本末尾，能在几秒内抓出这类问题。

已加入的回归测试：`ab_test.py`（训练→重放一致性）、`check_consistency.py`（checkpoint 重放）。
