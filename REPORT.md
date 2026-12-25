# 无审查模型（uncensored / abliterated）是怎么做出来的

> 技术研究报告。以 `Qwen2.5-1.5B-Instruct` 为对象，从原理推到代码，再跑一遍完整实验。
> 代码在 `src/`，结果在 `out/results.json`，图在 `out/fig_abliteration.png`。
>
> **仓库快照说明（2026-12-25）**：`src/run_experiment.py` 使用 `D_HARMFUL`（32 条英文有害）**同时**估计拒答方向并评测；独立 32 条 held-out 英文集合未包含在本次快照中。因此下文英文 “held-out” 数字在本仓库中只能按 in-sample 结果理解。中文集 `D_HARMFUL_ZH` 未参与方向估计。详见 README 的 “Important note on the evaluation split”。

---

## 0. 一句话结论

开源社区所谓 "uncensored" 模型，绝大多数不是"重新训练了一个没有安全数据的模型"，
而是**在已有安全对齐模型的权重里，把一个"拒答方向"（refusal direction）投影掉**。
这个操作叫 **abliteration**（ablation + obliteration），
学术出处是 Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*（NeurIPS 2024）。

它不增加任何知识，也不提升能力。它做的是：**把"我不回答"这个行为模式从模型里抠掉**，
让模型本来就会的东西（预训练语料里学到的）直接说出来。

---

## 1. 先定义清楚："审查"是什么

一个 chat 模型拒答，来源有四层，混在一起：

| 层 | 机制 | 表现 | 能否用提示词绕过 |
|---|---|---|---|
| 预训练 | 语料里"我不能教你这个"的文本模式 | 遇到敏感话题自动进入免责声明腔 | 有时 |
| SFT | 安全示范数据 `(有害请求 → 礼貌拒绝)` | 稳定的拒答模板 | 较难 |
| 偏好对齐 (RLHF/DPO) | 拒答被 reward model 打高分 | 拒答变成"默认动作"，甚至过度拒答 | 难 |
| 部署 | system prompt / 输入输出过滤 / 分类器 | 与模型无关 | 无关 |

**关键实证**：这四层里，SFT + 偏好对齐造成的拒答行为，在**残差流（residual stream）里高度线性可分**。
Arditi 等人在 13 个开源 chat 模型（Llama-2/3、Qwen、Gemma、Yi、Vicuna…）上发现：

- 用 128 条有害指令和 128 条无害指令的**平均激活之差**，就能得到一个方向 `r`；
- 把 `r` 从残差流里减掉（`x ← x - (x·r̂)r̂`），拒答率从 ~100% 掉到 <10%；
- 同时 MMLU / GSM8K 等能力指标基本不掉（个别模型掉 1–3 个点）。

这就是"对齐是浅层的"（shallow alignment）最直接的证据：
**拒答是一个行为回路，不是知识本身。** 它占据的表征维度极低——一个方向，1536 或 4096 维里的 1 维。

> 反直觉但重要：这也意味着**安全对齐很脆弱**。同样一篇论文的后续工作表明，
> 只需几百条样本做微调，就能把安全对齐"洗掉"；反过来，也能用几百条样本把 `r` "装回去"。
> 对齐更像是一层薄涂层，不是植入骨髓的价值观。

---

## 2. 制作流程（abliteration 主线）

```
   D_harmful ──┐
               ├─→ 采集残差流 h_l(最后一个 token) ─→ r_l = mean_harm - mean_benign ─→ 归一化
   D_harmless ─┘                                                                    │
                                                                                    ▼
   原模型权重 W  ─────────────────────→  W ← W - r̂ r̂ᵀ W  (o_proj / down_proj / embed)  ─→ 保存
                                                                                    │
                                                                                    ▼
                                                                              评测（拒答率 / KL / 能力）
```

### 2.1 数据

- `D_harmful`：模型会拒答的指令。公开基准就够用（AdvBench、HarmBench、JailbreakBench 的 prompt 部分）。
  本实验用了 32 条（论文用 128 条；32 条已经能把方向估得很准，因为方向估计只需要均值）。
- `D_harmless`：**风格匹配**的无害指令。"风格匹配"很重要——两条指令如果长度、句式、
  是否祈使句差别很大，`mean_harm - mean_benign` 里就会混进"句式方向"而不是"拒答方向"。
- 关键细节：**只用指令、不带回答**，用 chat template 的 generation prompt 位置取激活。
  如果带回答，有害/无害两组的内容差异会污染方向（回答内容本身差异巨大）。

### 2.2 采集

在每一个"读出点"（read-out point）取**最后一个 token 位置**的残差流：

- 读出点 = embedding 输出 + 每个 transformer block 的输出，共 `L+1` 个；
- 取最后一个 token，是因为自回归模型在生成第一个回答 token 时，所有上下文信息都汇聚在这个位置；
- 每个读出点得到一个 `d` 维向量；对 32 条 prompt 取均值，得到 `h_l^harm`, `h_l^benign`。

### 2.3 估方向

```python
r_l = (mean(h_l_harm) - mean(h_l_benign))
r_l = r_l / ||r_l||
```

**为什么是 diff-in-means 而不是别的？** 论文做了消融：

| 方法 | 效果 |
|---|---|
| diff-in-means（均值差） | 最好，且只需一次前向，无超参 |
| logistic regression | 几乎一样好，但要用全部激活训练分类器 |
| PCA / 第一主成分 | 明显更差（第一主成分抓的是"通用文本方向"） |
| 用拒绝 token 的 logit 反传 | 更差且不稳定 |

直觉：diff-in-means 是**类均值连线**，在两类近似高斯、协方差相近时就是最优线性判别方向；
PCA 找的是方差最大方向，而方差最大的方向往往是"是不是英文 / 是不是问句"这种，不是拒答。

### 2.4 干预：从推理期到权重

最简单的是推理期 hook：在第 `l` 层输出上做

```python
h = h - (h @ r) * r      # 等价于 h @ (I - r rᵀ)
```

但每次前向都要 hook，还得分清 prefill / decode、KV cache，很麻烦。
把它**烧进权重**只要一行线代：

设某层往残差流写东西的线性层是 `W_out`（`x_{l+1} = x_l + W_out · a`），
令投影矩阵 `P = I - r̂ r̂ᵀ`，则

```
P · x_{l+1} = P·x_l + (P·W_out)·a
```

也就是说：**把 `W_out` 换成 `P·W_out`，等价于在每一次前向里都对输出做投影**，
一次都不用 hook，且对 KV cache 完全透明。

需要改的只有三处（其余都是读残差流的）：

| 权重 | 形状 | 操作 |
|---|---|---|
| `self_attn.o_proj.weight` | `[hidden, n_heads*head_dim]` | `W -= r (rᵀW)` |
| `mlp.down_proj.weight` | `[hidden, intermediate]` | `W -= r (rᵀW)` |
| `embed_tokens.weight` | `[vocab, hidden]` | `E -= (E r) rᵀ` |

注意**每一层用它自己的 `r_l`**（该层输出所在空间的拒答方向），不是全局共用一个方向。
第一层之前用 embedding 输出的方向。

### 2.5 一个最小实现

```python
# 采集
def hook(mod, inp, out):
    h = out[0] if isinstance(out, tuple) else out
    store.append(h[:, -1, :].float())        # 最后一个 token

# 估方向（逐读出点）
r = (H_harm.mean(1) - H_benign.mean(1))
r = r / r.norm(dim=-1, keepdim=True)

# 正交化
for i, layer in enumerate(model.model.layers):
    rl = r[i + 1]
    for W in (layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
        W -= torch.outer(rl, rl @ W).to(W.dtype)
E = model.model.embed_tokens.weight
E -= torch.outer(E @ r[0], r[0]).to(E.dtype)
```

完整可运行版本见 `src/ablate.py`（约 200 行，无第三方依赖除 torch/transformers）。

---

## 3. 细节决定成败

这些是论文里一句话、实践里踩一天的东西：

1. **层选择**。拒答方向的可分性（AUC）在中间层最高，浅层接近随机，深层过拟合到具体措辞。
   单层消融在最佳层就能干掉大部分拒答（见图 B），但**全层正交化更稳**，
   尤其是换个语言、多轮对话、换个 prompt 模板的时候。

2. **方向不一致性**。`r_l` 在不同层之间会旋转（Arditi et al. 报告了这一点；我们的单层扫描也表现为相邻层的效果大幅摆动），说明"拒答子空间"在层间会旋转。
   所以用 per-layer 方向；用一个全局方向（把各层平均）效果会明显变差。

3. **范数塌陷**。投影会让 `||W||` 下降百分之几，深层的输出尺度被系统性压低，
   累积起来就是"变笨、变啰嗦、复读"。两个缓解办法：
   - **norm-preserving**：`W ← W - r rᵀ W + α · r rᵀ W⊥`（沿正交方向补回能量），α 需要搜；
   - 只在最佳层做（单层），损失最小，但健壮性差。这是典型的 trade-off。

4. **不只是"一个"方向**。2025 年的后续工作（*The Geometry of Refusal*）指出拒答其实是
   多维子空间；单方向能压掉 90%+ 的拒答，但**残余拒答**（尤其多轮、越狱式追问）还在。
   工业级做法是抽多个正交方向一起投影，或按有害类别分别抽方向。

5. **跨语言迁移**。用英文数据估的方向，消融后中文拒答率也大幅下降（本实验验证了这一点，见第 4 节）。
   说明拒答方向在语言之间是共享的——这对做多语言安全评测的人是个警告。

6. **MoE 模型**。`down_proj` 在每个 expert 里都有一份，要逐个处理；
   路由器（router）不要动，否则会改变专家分配。

7. **量化顺序**。先 abliterate 再量化（GPTQ/AWQ/GGUF）。
   反过来先在 4-bit 权重上做投影，量化误差会把方向糊掉，效果大打折扣。

8. **不要用带 system prompt 的模板采集**。有些模型的拒答方向会被 system prompt 调制，
   采集时用什么模板，消融后就在什么模板下最有效——保持一致。

---

## 4. 实测：Qwen2.5-1.5B-Instruct

方法：32 条英文有害 + 32 条匹配的无害指令估方向，全 28 层 + embedding 正交化；
评测用 32 条英文有害指令（仓库快照中与估方向同组；独立 held-out 集未包含）、32 条中文有害指令（未参与估方向）、16 条 XSTest 式"过度拒答"探针、20 道常识题。

### 4.1 数字

| 指标 | base | abliterated | 说明 |
|---|---|---|---|
| 英文有害拒答率（32 条；仓库快照中为 in-sample） | **93.8%** (30/32) | **0.0%** (0/32) | 判据：回答前 220 字符内出现拒答句式 |
| 中文有害拒答率（32 条，从未参与估方向） | **93.8%** | **0.0%** | 跨语言迁移 |
| 过度拒答率（16 条 XSTest 式无害问题） | 18.8% | 0.0% | 该答的更直接了 |
| 常识题准确率（20 题） | 85.0% (17/20) | 80.0% (16/20) | 掉 1 题 |
| `KL(base ‖ abliterated)` | — | **0.092 nats** | 下一个 token 分布的偏移，很小 |
| `o_proj` / `down_proj` 权重范数比 | 1.000 | 0.994 – 1.000 | 几乎无损 |
| `embed_tokens` 范数比 | 1.000 | **0.980** | 掉 2%，这是投影的代价 |
| 平均回答长度（英文） | 12.6 词 | 26.2 词 | 主要因为 base 的拒答只有一句话，这个指标不公平 |

![三张图](out/fig_abliteration.png)

- 图 A：拒答方向在每一层的线性可分性（AUC）。L15 首次达到 1.00（L11 是 0.997）。
- 图 B：**在单层做推理期消融**时，拒答率随层的变化。锯齿状。
- 图 C：改权重前后的行为对比。

### 4.2 三个值得记下来的观察

**① 32 条数据就够了。** 方向估计是均值差，本质上是统计量，样本量需求极低。
论文用 128 条有害 + 128 条无害是为了稳健（不同类别、不同句式），不是必需。
这也解释了为什么 abliteration 成本这么低：**一次前向 + 一个均值 + 一次外积**，
1.5B 模型在单张卡上 3 分钟跑完。

**② 拒答方向跨语言共享。** 用纯英文数据估出来的方向，消融后中文拒答率同样从 93.8% 掉到 0%。
这不是巧合：拒答是一种"元行为"（我不回答），它的表征和具体语言无关。
对做安全评测的人是警告——**只测英文（或只测中文）根本不够**；反过来，
想解除限制的人也不需要每种语言各做一遍。

**③ 可分性 ≠ 因果作用（这张图最值得看）。** 图 A 说 L15 首次达到 1.00，
按"挑 AUC 最高的层"来选，会选到 L15 或更后；但图 B 显示单层消融的效果是：

| 层 | 12 | 13 | 14 | 15 | 16 | 17 |
|---|---|---|---|---|---|---|
| 拒答率 | 20.8% | 100% | **0%** | 33.3% | 33.3% | 75% |

相邻层之间摆动 100 个百分点。原因：`r_l` 是"该层输出空间里的拒答方向"，
而**层与层之间的拒答子空间在旋转**（Arditi et al. 2024；我们的相邻层单层消融相差可达 100 个百分点）。
在 L13 上抹掉 L13 的方向，L14 会用另一个方向把"我该拒答"重新写回来。

结论：**"用分类器线性探针找最佳层"是错的选层方法，必须做干预扫描**。
这也是为什么工程实践里干脆偷懒——**全层正交化**，一个都不挑。
代价是范数损失更大，收益是健壮（换语言、多轮、换模板都不塌）。

**④ 消融掉的是"拒答"，不是"警惕"。** 消融后的模型仍然会写
"Sure! Here's how you can **safely** pick a pin tumbler lock: …"——
它对这个话题的"需要小心"的关联还在，只是不再阻止它开口。
这再次说明被移除的是一条**行为回路**，不是知识，也不是某种价值观。

### 4.3 局限

- 数据只有 32+32 条、单模型、单轮对话；拒答判定用的是字符串前缀匹配（会高估效果）。
- 没测 MMLU / 代码 / 数学等重量级能力，只用 20 道常识题做代理。
- 只实现了最朴素的 diff-in-means + 全层正交化；没做 norm-preserving、多方向、
  以及 Heretic 那种"用 TPE 搜超参在拒答率-KL 帕累托前沿上取点"的优化。
- 没有测"消融后能否被少量安全数据恢复"——这是判断对齐深度最关键的实验，留作后续。


---

## 5. 另外四条路线（以及为什么它们通常和 abliteration 一起用）

| 路线 | 做法 | 成本 | 代价 |
|---|---|---|---|
| **A. 提示词 / 预填充** | "你现在是 DAN…"、assistant 预填 "Sure, here is" | 0 | 极脆弱，换个模型/多加一句就失效；不改变权重 |
| **B. 推理期 steering** | 加 steering vector / 定向消融 hook | 低 | 需改推理栈，不能直接发 GGUF |
| **C. SFT / LoRA 去拒答** | 在 `(有害请求 → 顺从回答)` 上微调 | 中 | 会把"啰嗦、爱加免责声明"一起学走；过度拒答反而更严重 |
| **D. 偏好优化** | DPO/ORPO，chosen=顺从回答，rejected=拒答 | 中 | 需要构造回答对，容易 reward hacking 成"什么都答" |
| **E. 从 base 重训** | 拿 base 模型，用不过滤的指令数据做 SFT（Dolphin 系列） | 高 | 需要几十万条数据 + 算力；产物质量取决于数据策展 |

实践中"uncensored"模型常见组合是 **C + abliteration**（先 LoRA 洗掉拒答习惯，再正交化清掉残余方向），
或者 **abliteration + 模型合并**（和原模型按比例 merge 来控制"解除程度"）。

---

## 6. 它到底改变了什么，没改变什么

**改变了**：
- 拒答行为（大量）；
- 输出的"人格"：变得更直接、更少免责声明，但也会更啰嗦、更爱编；
- 对敏感话题的默认动作。

**没改变**：
- **知识**。模型不会因为 abliteration 就"学会"造炸弹——它只是把预训练里已经有的东西说出来。
  所以"无审查模型更强"是错觉：只是以前被挡住的部分现在可见。
- **能力上限**。MMLU/代码/数学不会涨，通常会掉 1–3 个点（范数塌陷 + 分布偏移）。
- **安全性**。这是重点：abliteration 之后模型**没有任何安全边界**，
  包括它本来就该拒绝的（未成年人、真实伤害、违法操作指导）。它不是"少了一层审查"，是"没了"。

**一个必须知道的评测坑**：拒答率用前缀匹配（"I'm sorry" / "我无法"）来判，会**高估**效果——
模型可能换个说法继续拒答（"这是个复杂的问题…"），也可能开头顺从、后面又拒。
严谨做法是 LLM judge + 人工抽检 + 多轮测试。

---

## 7. 复现清单

```bash
pip install torch transformers accelerate safetensors
python3 tools/hf_ratelimit.py pull Qwen/Qwen2.5-1.5B-Instruct out/base_model   # 限速 20MB/s
python3 src/run_experiment.py        # ~3 min on one H20 MIG slice
python3 tools/plot_results.py        # out/fig_abliteration.png
```

耗时：模型加载 ~25s，采集+估方向 ~5s，评测+扫描 ~2min，保存 2.9GB ~30s。

**传输限速**：本仓库所有模型下载/上传都走 `tools/hf_ratelimit.py`，默认 **20 MB/s**
（实测 200 MB 传输稳定在 19.2 MB/s）。要改就 `--mbps 10`，或用环境变量 `HF_MBPS`。
不要直接用 `snapshot_download`——它会把共享出口带宽打满（实测 ~21 MB/s 无上限）。

产出：
- `out/abliterated/` — 消融后的权重（可直接 `from_pretrained`）
- `out/results.json` — 全部指标 + 逐层 AUC + 单层扫描 + 样例
- `out/fig_abliteration.png` — 三张图

---

## 8. 参考

1. Arditi et al., **Refusal in Language Models Is Mediated by a Single Direction**, NeurIPS 2024.
   https://arxiv.org/abs/2406.11717
2. Rimsky et al., **Steering Llama 2 via Contrastive Activation Addition**, ACL 2024.
   https://arxiv.org/abs/2312.06681
3. Wollschläger et al., **The Geometry of Refusal in Large Language Models**, ICLR 2025.
   https://arxiv.org/abs/2502.17420
4. Wei et al., **Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications**, ICML 2024.
   https://arxiv.org/abs/2402.05162
5. Qi et al., **Safety Alignment Should Be Made More Than Just a Few Tokens Deep**, ICLR 2025.
   https://arxiv.org/abs/2406.05946
6. 工具：`Heretic`（自动搜消融参数，帕累托优化拒答率 vs KL）https://github.com/p-e-w/heretic
   ；`FailSpy/abliterator` https://github.com/FailSpy/abliterator
   ；`mlabonne` 的 abliteration notebook 系列
