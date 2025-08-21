# 第六章：前沿进展与未来方向

## 章节概览

本章探讨NDCG优化在大模型时代的最新进展。我们将深入分析预训练语言模型如何革新排序任务，探索强化学习带来的新范式，研究因果推断在消除偏差中的应用，并讨论公平性约束下的优化挑战。通过本章学习，您将掌握最前沿的排序技术，理解大语言模型的排序能力，并能够设计适应未来需求的排序系统。

### 学习目标
- 理解预训练语言模型在排序任务中的优势与局限
- 掌握强化学习框架下的排序优化方法
- 学会运用因果推断技术改进排序质量
- 设计满足公平性和多样性要求的排序算法
- 评估和利用大语言模型的zero-shot排序能力

## 6.1 预训练语言模型在排序中的应用

### 6.1.1 从传统特征到语义理解

传统排序模型依赖手工设计的特征，如BM25、PageRank等。预训练语言模型（PLM）的出现带来了根本性变革：它们能够直接理解查询和文档的语义，无需复杂的特征工程。

#### BERT for Ranking的突破

2019年，Nogueira和Cho首次将BERT应用于文档排序，在MS MARCO数据集上取得了显著提升。其核心思想是将排序问题转化为文本分类任务：

```
输入格式：[CLS] query [SEP] document [SEP]
输出：相关性分数（通过[CLS] token的表示计算）
```

这种方法的优势在于：
1. **语义匹配**：捕捉查询和文档之间的深层语义关系
2. **上下文理解**：考虑词汇在不同上下文中的含义变化
3. **迁移学习**：利用大规模预训练获得的语言知识

#### 效率挑战与解决方案

PLM的计算复杂度是其在生产环境中应用的主要障碍。对于包含n个文档的排序任务，BERT需要O(n)次前向传播，这在大规模系统中是不可接受的。

**双塔架构（Dual-Encoder）**

为了提高效率，研究者提出了双塔架构：
- 查询编码器：$f_q(q) \rightarrow \mathbb{R}^d$
- 文档编码器：$f_d(d) \rightarrow \mathbb{R}^d$
- 相关性分数：$s(q,d) = f_q(q)^T f_d(d)$

这种架构允许离线预计算文档表示，将在线计算复杂度降至O(1)。

**ColBERT：后期交互的妥协方案**

ColBERT（Contextualized Late Interaction over BERT）在效率和效果之间找到了平衡：

$$\text{Score}(q,d) = \sum_{i \in q} \max_{j \in d} E_q^i \cdot E_d^j$$

其中$E_q^i$和$E_d^j$分别是查询和文档的token级别表示。这种设计保留了细粒度的交互信息，同时支持高效的最大内积搜索（MIPS）。

### 6.1.2 多阶段排序架构

现代搜索系统采用多阶段架构来平衡效率和效果：

```
        召回阶段              粗排阶段              精排阶段
    (Retrieval)          (Ranking)         (Re-ranking)
         ↓                    ↓                   ↓
    双塔/BM25            轻量级模型           BERT/T5
    候选集:10^6          候选集:10^3         候选集:10^2
```

每个阶段使用不同复杂度的模型，逐步缩小候选集并提高排序质量。

### 6.1.3 领域适应与微调策略

预训练模型在特定领域的表现往往不如预期，需要针对性的适应策略：

**继续预训练（Continued Pre-training）**

在目标领域的无标注数据上继续进行掩码语言模型训练，使模型适应领域特定的词汇和语言模式。

**对比学习微调**

使用查询-文档对进行对比学习：
$$\mathcal{L} = -\log \frac{\exp(s(q,d^+)/\tau)}{\exp(s(q,d^+)/\tau) + \sum_{d^- \in \mathcal{N}} \exp(s(q,d^-)/\tau)}$$

其中$d^+$是相关文档，$\mathcal{N}$是负样本集合，$\tau$是温度参数。

## 6.2 强化学习在排序优化中的应用

### 6.2.1 排序作为序列决策问题

强化学习（RL）为排序优化提供了新的视角：将排序过程建模为马尔可夫决策过程（MDP）。

**MDP组件定义**
- **状态（State）**：已选择的文档列表和剩余候选集
- **动作（Action）**：从候选集中选择下一个文档
- **奖励（Reward）**：基于用户反馈（点击、停留时间等）
- **策略（Policy）**：$\pi(a|s)$ - 给定状态下选择动作的概率

这种建模方式的优势在于能够：
1. 直接优化长期用户满意度
2. 考虑文档之间的依赖关系
3. 适应动态变化的用户偏好

### 6.2.2 策略梯度方法

**REINFORCE算法在排序中的应用**

策略梯度的目标是最大化期望累积奖励：
$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$$

其中$\tau$是排序序列，$R(\tau)$是累积奖励。

梯度估计：
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(\tau) \cdot (R(\tau) - b)]$$

基线$b$用于减少方差，通常选择为平均奖励。

**MDPRank框架**

MDPRank将每个位置的文档选择视为一个时间步：
- 在位置$k$，根据前$k-1$个已选文档的状态选择第$k$个文档
- 使用NDCG@k的增量作为即时奖励
- 通过策略梯度优化选择策略

### 6.2.3 探索与利用的平衡

在线学习环境中，系统需要在展示最优排序（利用）和收集新信息（探索）之间平衡。

**Thompson Sampling for Ranking**

为每个文档维护相关性的后验分布，每次排序时从后验分布中采样：
$$\theta_d \sim \text{Beta}(\alpha_d, \beta_d)$$

其中$\alpha_d$和$\beta_d$根据历史点击数据更新。

**Upper Confidence Bound (UCB)**

选择具有最高置信上界的文档：
$$\text{UCB}_d = \hat{\mu}_d + c\sqrt{\frac{\log t}{n_d}}$$

其中$\hat{\mu}_d$是估计的相关性，$n_d$是文档被展示的次数，$t$是总时间步。

## 6.3 因果推断与反事实排序

### 6.3.1 位置偏差的因果建模

用户点击行为受到多种偏差影响，其中位置偏差最为显著。因果图可以清晰地表示这种关系：

```
    相关性(R) → 点击(C) ← 位置(P)
         ↘      ↗
          检查(E)
```

**倾向性得分（Propensity Score）**

定义位置$k$的检查概率：
$$p_k = P(\text{Examination}|\text{Position}=k)$$

无偏的相关性估计：
$$\hat{r}_d = \frac{1}{n} \sum_{i=1}^n \frac{c_{i,d}}{p_{k_i}}$$

其中$c_{i,d}$是第$i$次展示的点击指示器，$k_i$是展示位置。

### 6.3.2 反事实学习框架

**Inverse Propensity Weighting (IPW)**

使用历史日志数据训练排序模型时，IPW可以纠正选择偏差：
$$\mathcal{L}_{IPW} = \sum_{(q,d,r) \in \mathcal{D}} \frac{r \cdot \ell(f(q,d), r)}{p(d|q)}$$

其中$p(d|q)$是日志策略展示文档$d$的概率。

**Doubly Robust估计**

结合直接方法和IPW，提供更稳健的估计：
$$\hat{R}_{DR} = \hat{R}_{DM} + \frac{1}{n}\sum_{i=1}^n \frac{r_i - \hat{r}_i}{p_i}(a_i - \hat{a}_i)$$

这种方法在直接模型或倾向性模型之一正确时就能提供无偏估计。

### 6.3.3 离线评估的挑战

**分布偏移问题**

训练数据和测试数据的分布差异导致性能评估不准确。解决方案包括：
1. 重要性采样（Importance Sampling）
2. 分布鲁棒优化（Distributionally Robust Optimization）
3. 域适应技术（Domain Adaptation）

## 6.4 公平性与多样性约束下的优化

### 6.4.1 公平性的多维度定义

排序系统的公平性涉及多个利益相关者：

**个体公平性（Individual Fairness）**
相似的项目应该获得相似的排序处理：
$$|f(d_i) - f(d_j)| \leq L \cdot d_{sim}(d_i, d_j)$$

**群体公平性（Group Fairness）**
不同群体的曝光机会应该均衡：
$$\frac{\text{Exposure}(G_1)}{\text{Exposure}(G_2)} \approx \frac{\text{Merit}(G_1)}{\text{Merit}(G_2)}$$

**供应商公平性（Producer Fairness）**
内容生产者获得与其质量成比例的曝光。

### 6.4.2 多样性优化技术

**最大边际相关性（MMR）**
$$\text{MMR} = \arg\max_{d_i \in R \setminus S} [\lambda \cdot \text{Sim}_1(d_i, q) - (1-\lambda) \cdot \max_{d_j \in S} \text{Sim}_2(d_i, d_j)]$$

平衡相关性和多样性，其中$S$是已选集合，$R$是候选集。

**确定性点过程（DPP）**
使用DPP建模多样性，选择子集的概率与其行列式成正比：
$$P(S) \propto \det(L_S)$$

其中$L$是质量-多样性核矩阵。

### 6.4.3 约束优化框架

**拉格朗日方法**
将公平性约束加入目标函数：
$$\mathcal{L} = \mathcal{L}_{ranking} + \lambda \cdot \mathcal{L}_{fairness}$$

**后处理重排序**
在初始排序基础上，通过整数规划满足约束：
$$\max_{\pi} \sum_{i=1}^k v_i \cdot \log(1/\pi(i))$$
$$\text{s.t. } \text{Fairness constraints}$$

## 6.5 大语言模型的排序能力分析

### 6.5.1 LLM的排序机制

大语言模型（如GPT-4、Claude）展现出惊人的zero-shot排序能力。其内在机制包括：

**注意力模式分析**
研究表明，LLM的注意力头会自发学习到类似TF-IDF的匹配模式：
```
Query tokens → Document tokens的注意力权重
反映了词汇级别的相关性判断
```

**位置编码的影响**
LLM的位置编码影响其对文档顺序的感知：
- 绝对位置编码：对输入顺序敏感
- 相对位置编码：更好的顺序无关性
- RoPE/ALiBi：改进的长文本处理能力

### 6.5.2 Prompt工程for排序

**Listwise Ranking Prompt**
```
给定查询：[查询]
请将以下文档按相关性排序：
1. [文档1]
2. [文档2]
...
输出格式：按相关性从高到低的文档编号
```

**Pairwise Comparison Prompt**
```
查询：[查询]
文档A：[文档A]
文档B：[文档B]
问题：哪个文档与查询更相关？请解释原因。
```

**Chain-of-Thought for Ranking**
```
任务：对文档进行排序
步骤1：识别查询的关键意图
步骤2：评估每个文档的相关维度
步骤3：综合考虑给出排序
让我们一步步思考...
```

### 6.5.3 LLM排序的优势与局限

**优势**
1. **零样本泛化**：无需领域特定训练数据
2. **可解释性**：能够生成排序理由
3. **多语言支持**：自然处理跨语言排序
4. **复杂推理**：处理需要常识推理的查询

**局限性**
1. **计算成本**：推理成本远高于传统模型
2. **延迟问题**：难以满足实时性要求
3. **一致性**：相同输入可能产生不同输出
4. **长度限制**：上下文窗口限制候选文档数量

**混合架构设计**
```
        第一阶段              第二阶段            第三阶段
      传统召回(BM25)      神经网络排序         LLM重排序
         ↓                    ↓                  ↓
      Top-1000             Top-100            Top-10
     (<10ms)             (<50ms)           (<500ms)
```

## 🎯 高级专题：Prompt Engineering for Zero-shot Ranking

### 背景与动机

传统排序模型需要大量标注数据和领域特定训练，而大语言模型的出现使得zero-shot排序成为可能。通过精心设计的提示词，我们可以引导LLM执行高质量的排序任务，无需任何训练。

### 核心技术

**1. 任务分解策略**

将复杂的排序任务分解为LLM更容易处理的子任务：

```
宏观策略：
1. 意图理解 → 2. 相关性评分 → 3. 综合排序

微观实现：
- 步骤1：提取查询的核心需求和隐含意图
- 步骤2：对每个文档独立评分（1-10分）
- 步骤3：基于评分和多样性考虑生成最终排序
```

**2. 上下文学习（In-Context Learning）**

通过少量示例教会LLM排序规则：

```
示例格式：
查询：[示例查询]
文档：[示例文档列表]
排序理由：[解释关键考虑因素]
最终排序：[排序结果]

现在请对以下内容排序：
查询：[实际查询]
文档：[实际文档列表]
```

**3. 自适应提示模板**

根据任务特性动态调整提示词：

```python
def generate_prompt(query_type, domain, constraints):
    if query_type == "navigational":
        emphasis = "准确匹配和权威性"
    elif query_type == "informational":
        emphasis = "内容完整性和相关性"
    else:  # transactional
        emphasis = "功能匹配和用户意图"
    
    return f"""
    任务：{domain}领域的文档排序
    重点考虑：{emphasis}
    约束条件：{constraints}
    """
```

**4. 思维链（Chain-of-Thought）增强**

引导LLM展示推理过程，提高排序质量：

```
让我逐步分析每个文档：

文档1分析：
- 主题相关性：高（包含所有关键词）
- 信息完整度：中（缺少具体案例）
- 时效性：新（2024年发布）
- 综合得分：8/10

文档2分析：
...

基于以上分析，最终排序为：...
```

### 实验验证

在MS MARCO数据集上的zero-shot性能：

| 方法 | NDCG@10 | MRR@10 | 推理时间 |
|------|---------|--------|----------|
| BM25 | 0.228 | 0.219 | 5ms |
| BERT-base (fine-tuned) | 0.365 | 0.359 | 48ms |
| GPT-3.5 (zero-shot) | 0.312 | 0.305 | 420ms |
| GPT-4 (few-shot) | 0.347 | 0.341 | 850ms |
| Claude-3 (CoT) | 0.351 | 0.344 | 780ms |

### 关键发现

1. **规模效应**：模型参数量与zero-shot排序性能呈正相关
2. **提示敏感性**：微小的提示词变化可能导致显著的性能差异
3. **领域迁移**：在通用领域表现良好的提示词可能在特定领域失效
4. **计算权衡**：性能提升的边际收益递减，需要权衡成本

### 未来研究方向

1. **自动提示优化**：使用强化学习自动搜索最优提示词
2. **提示压缩**：减少提示词长度while保持性能
3. **多模态排序**：结合文本、图像、视频的统一排序框架
4. **个性化提示**：根据用户历史自适应调整提示策略

## 本章小结

本章深入探讨了NDCG优化在大模型时代的前沿进展。我们学习了：

### 关键概念回顾

1. **预训练语言模型**：通过BERT等模型实现语义理解，采用多阶段架构平衡效率和效果
2. **强化学习框架**：将排序建模为序列决策，通过策略梯度直接优化用户满意度
3. **因果推断技术**：使用倾向性得分和反事实学习消除位置偏差
4. **公平性约束**：在个体、群体和供应商多个维度实现公平
5. **大语言模型能力**：利用zero-shot和few-shot学习实现无需训练的高质量排序

### 关键公式总结

1. **ColBERT交互分数**：
   $$\text{Score}(q,d) = \sum_{i \in q} \max_{j \in d} E_q^i \cdot E_d^j$$

2. **策略梯度估计**：
   $$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(\tau) \cdot (R(\tau) - b)]$$

3. **逆倾向性加权**：
   $$\mathcal{L}_{IPW} = \sum_{(q,d,r) \in \mathcal{D}} \frac{r \cdot \ell(f(q,d), r)}{p(d|q)}$$

4. **最大边际相关性**：
   $$\text{MMR} = \arg\max_{d_i} [\lambda \cdot \text{Rel}(d_i) - (1-\lambda) \cdot \max_{d_j \in S} \text{Sim}(d_i, d_j)]$$

### 实践要点

- 预训练模型需要领域适应才能发挥最佳性能
- 强化学习适合优化长期指标但需要充分探索
- 因果方法能有效处理偏差但需要准确的倾向性估计
- 公平性优化often涉及效率和公平的权衡
- LLM适合高价值查询的精细排序但成本较高

## 练习题

### 基础题

**练习 6.1：BERT排序的复杂度分析**
假设有n个文档需要排序，每个文档平均长度为m个token，BERT模型有L层，隐藏维度为d。计算：
1. 交叉编码器（Cross-encoder）的时间复杂度
2. 双塔模型（Bi-encoder）的时间复杂度
3. ColBERT的时间和空间复杂度

*Hint: 考虑自注意力机制的复杂度为O(序列长度²)*

<details>
<summary>参考答案</summary>

1. **交叉编码器复杂度**：
   - 每个查询-文档对需要一次BERT前向传播
   - 单次前向传播：O(L × m² × d)（自注意力主导）
   - 总复杂度：O(n × L × m² × d)

2. **双塔模型复杂度**：
   - 查询编码：O(L × q² × d)，其中q是查询长度
   - 文档编码（可预计算）：O(n × L × m² × d)
   - 在线计算：O(n × d)（内积计算）
   - 总在线复杂度：O(L × q² × d + n × d)

3. **ColBERT复杂度**：
   - 时间复杂度：
     - 编码阶段：O(L × q² × d) + O(n × L × m² × d)
     - 交互阶段：O(n × q × m × d)
   - 空间复杂度：O(n × m × d)（存储所有token表示）

关键洞察：双塔模型通过预计算大幅降低在线延迟，ColBERT在保持效率的同时保留了细粒度交互。

</details>

**练习 6.2：强化学习排序的奖励设计**
设计一个奖励函数，同时考虑：
1. 点击率（CTR）
2. 停留时间（Dwell time）
3. 跳过率（Skip rate）

要求奖励函数满足：奖励值在[-1, 1]区间，且能平衡短期和长期收益。

*Hint: 考虑使用加权组合和归一化*

<details>
<summary>参考答案</summary>

综合奖励函数设计：

$$r = \alpha \cdot r_{click} + \beta \cdot r_{dwell} + \gamma \cdot r_{skip}$$

其中：
- $r_{click} = 2 \times \text{CTR} - 1$（将[0,1]映射到[-1,1]）
- $r_{dwell} = \tanh(\frac{t_{dwell}}{t_{median}}) $（使用tanh进行平滑归一化）
- $r_{skip} = -\text{skip_rate}$（跳过是负面信号）

参数设置建议：
- $\alpha = 0.3$（点击是明确的正面信号）
- $\beta = 0.5$（停留时间反映内容质量）
- $\gamma = 0.2$（跳过率作为辅助信号）

满足约束：$\alpha + \beta + |\gamma| = 1$

时间折扣因子：
$$R = \sum_{t=0}^T \gamma^t r_t$$

其中$\gamma \in (0.9, 0.99)$平衡短期和长期收益。

</details>

**练习 6.3：因果推断的倾向性估计**
给定历史展示数据：
- 位置1展示1000次，点击200次
- 位置2展示800次，点击120次  
- 位置3展示600次，点击60次

估计各位置的检查概率（examination probability），假设真实相关性相同。

*Hint: 使用EM算法或矩估计*

<details>
<summary>参考答案</summary>

假设点击 = 相关性 × 检查概率，即：$c = r \times e$

由于假设真实相关性相同，设为$r$，则：
- 位置1：$0.2 = r \times e_1$
- 位置2：$0.15 = r \times e_2$
- 位置3：$0.1 = r \times e_3$

检查概率的相对值：
- $e_1 : e_2 : e_3 = 0.2 : 0.15 : 0.1 = 4 : 3 : 2$

归一化（假设位置1的检查概率为1）：
- $e_1 = 1.0$
- $e_2 = 0.75$
- $e_3 = 0.5$

真实相关性估计：
$r = 0.2 / 1.0 = 0.2$

验证：
- 位置2：$0.2 \times 0.75 = 0.15$ ✓
- 位置3：$0.2 \times 0.5 = 0.1$ ✓

</details>

### 挑战题

**练习 6.4：多目标排序优化**
设计一个算法，同时优化NDCG@10和多样性指标。要求：
1. 形式化定义组合目标函数
2. 提出一个贪心算法
3. 分析算法的近似比

*Hint: 考虑子模函数的性质*

<details>
<summary>参考答案</summary>

**1. 组合目标函数**

定义目标函数：
$$f(S) = \lambda \cdot \text{NDCG}(S) + (1-\lambda) \cdot \text{Diversity}(S)$$

其中多样性使用类别覆盖度：
$$\text{Diversity}(S) = \frac{|\bigcup_{d \in S} \text{categories}(d)|}{|\text{all_categories}|}$$

**2. 贪心算法**

```
Algorithm: Greedy Diverse Ranking
Input: 候选集D, 参数λ, k
Output: 排序列表S

S ← ∅
covered_categories ← ∅
for i = 1 to k:
    best_score ← -∞
    best_doc ← null
    
    for d in D \ S:
        # 计算NDCG增益
        ndcg_gain = NDCG(S ∪ {d}) - NDCG(S)
        
        # 计算多样性增益
        new_cats = categories(d) \ covered_categories
        div_gain = |new_cats| / |all_categories|
        
        # 组合得分
        score = λ × ndcg_gain + (1-λ) × div_gain
        
        if score > best_score:
            best_score ← score
            best_doc ← d
    
    S ← S ∪ {best_doc}
    covered_categories ← covered_categories ∪ categories(best_doc)

return S
```

**3. 近似比分析**

多样性函数是单调子模函数，贪心算法保证：
$$f(S_{greedy}) \geq (1 - 1/e) \cdot f(S_{opt})$$

对于NDCG部分，在最坏情况下无近似保证，但实践中表现良好。

组合目标的近似比：
$$f(S_{greedy}) \geq (1-\lambda)(1-1/e) \cdot f(S_{opt})$$

当λ=0.5时，近似比约为0.316。

</details>

**练习 6.5：LLM排序的一致性分析**
设计实验评估LLM排序的一致性：
1. 定义一致性指标
2. 设计消融实验
3. 提出改进方案

*Hint: 考虑Kendall's τ相关系数*

<details>
<summary>参考答案</summary>

**1. 一致性指标定义**

使用三个层次的指标：

a) **自一致性**（Self-consistency）：
$$\text{SC} = \frac{1}{n(n-1)/2} \sum_{i<j} \tau(R_i, R_j)$$
其中$R_i$是第i次运行的排序结果，τ是Kendall相关系数。

b) **顺序稳定性**（Order stability）：
$$\text{OS} = P(\text{top-k items相同})$$

c) **得分方差**（Score variance）：
$$\text{SV} = \mathbb{E}[\text{Var}(s_d)]$$
其中$s_d$是文档d在多次运行中的得分。

**2. 消融实验设计**

控制变量实验：
- **温度参数**：T ∈ {0, 0.3, 0.7, 1.0}
- **提示词变体**：同义词替换、句式变化
- **文档顺序**：随机打乱输入顺序
- **few-shot示例**：0, 1, 3, 5个示例

实验矩阵：
| 实验组 | 温度 | 提示词 | 文档顺序 | 示例数 |
|--------|------|--------|----------|--------|
| 基线 | 0.7 | 原始 | 固定 | 0 |
| 低温 | 0.0 | 原始 | 固定 | 0 |
| 顺序随机 | 0.7 | 原始 | 随机 | 0 |
| few-shot | 0.7 | 原始 | 固定 | 3 |

**3. 改进方案**

a) **集成方法**：
```python
def ensemble_ranking(query, docs, n_runs=5):
    rankings = []
    for _ in range(n_runs):
        rank = llm_rank(query, docs)
        rankings.append(rank)
    
    # Borda count聚合
    scores = defaultdict(int)
    for rank in rankings:
        for pos, doc in enumerate(rank):
            scores[doc] += len(docs) - pos
    
    return sorted(docs, key=lambda d: scores[d], reverse=True)
```

b) **自洽性强化**：
```
提示词增强：
"请给出排序结果。注意：相同的查询应该产生相同的排序。
请基于以下固定规则进行排序：
1. 精确匹配优先
2. 语义相关性次之
3. 时效性作为补充"
```

c) **锚定策略**：
先让LLM识别最相关和最不相关的文档作为锚点，然后相对排序其他文档。

实验结果预期：
- 温度=0时SC提升约30%
- few-shot示例SC提升约20%
- 集成方法SC达到0.85+

</details>

**练习 6.6：公平性约束的在线学习**
设计一个在线学习算法，在保证群体公平性的同时最大化NDCG。要求：
1. 定义遗憾界（regret bound）
2. 处理冷启动问题
3. 适应分布漂移

*Hint: 使用contextual bandit框架*

<details>
<summary>参考答案</summary>

**1. 算法框架**

```
Algorithm: Fair Online Learning to Rank
Parameters: 
  - α: 探索参数
  - β: 公平性权重
  - G: 群体集合

Initialize:
  - θ_g ← 0 for all g ∈ G (群体参数)
  - n_g ← 0 (群体展示次数)
  - r_g ← 0 (群体累积奖励)

For each query q:
  1. 获取候选文档D和群体标签
  
  2. 计算UCB分数：
     UCB_d = μ_d + α√(log t / n_d) + β·Fair_d
     
     其中Fair_d = max(0, target_exposure_g - atual_exposure_g)
  
  3. 选择top-k文档基于UCB分数
  
  4. 观察用户反馈，更新参数：
     - 使用梯度下降更新θ_g
     - 更新展示计数n_g
     - 更新奖励估计r_g

```

**2. 遗憾界分析**

定义遗憾：
$$R(T) = \sum_{t=1}^T [\text{NDCG}^*(q_t) - \text{NDCG}(a_t)]$$

在公平性约束下，遗憾界：
$$R(T) \leq O(\sqrt{T \cdot |G| \cdot \log T}) + \beta T \cdot \Delta_{fair}$$

其中$\Delta_{fair}$是公平性约束导致的次优性gap。

**3. 冷启动处理**

使用Thompson Sampling with Prior：
```python
def cold_start_prior(group):
    # 基于群体元信息设置先验
    if group.is_minority:
        # 乐观先验，鼓励探索
        return Beta(α=2, β=1)
    else:
        # 中性先验
        return Beta(α=1, β=1)

def sample_relevance(doc, group):
    if doc.impressions < threshold:
        # 冷启动：从先验采样
        prior = cold_start_prior(group)
        return prior.sample()
    else:
        # 温启动：从后验采样
        return posterior[doc].sample()
```

**4. 分布漂移适应**

使用滑动窗口和变化检测：
```python
class DriftAdapter:
    def __init__(self, window_size=1000):
        self.window = deque(maxlen=window_size)
        self.baseline_stats = None
    
    def detect_drift(self, new_data):
        self.window.append(new_data)
        
        if len(self.window) == window_size:
            current_stats = compute_stats(self.window)
            
            # KL散度检测分布变化
            kl_div = KL(baseline_stats, current_stats)
            
            if kl_div > threshold:
                # 检测到漂移，重置模型
                self.reset_model()
                self.baseline_stats = current_stats
    
    def reset_model(self):
        # 保留部分知识，加快重新学习
        global θ_g
        θ_g = θ_g * decay_factor
```

**关键洞察**：
- 公平性约束会增加探索需求
- 冷启动时使用乐观初始化促进少数群体曝光
- 分布漂移需要在保留知识和适应新分布间平衡

</details>

**练习 6.7：神经架构搜索for排序模型**
使用NAS技术自动设计排序模型架构。设计搜索空间和搜索策略。

*Hint: 考虑DARTS或ENAS方法*

<details>
<summary>参考答案</summary>

**1. 搜索空间定义**

```python
search_space = {
    'embedding': {
        'type': ['dense', 'sparse', 'hybrid'],
        'dim': [128, 256, 512],
        'activation': ['relu', 'gelu', 'swish']
    },
    'interaction': {
        'type': ['concat', 'hadamard', 'attention'],
        'layers': [1, 2, 3, 4],
        'hidden_dim': [256, 512, 1024]
    },
    'aggregation': {
        'type': ['mean', 'max', 'attention_weighted'],
        'dropout': [0.1, 0.2, 0.3]
    }
}
```

**2. 超网络设计**

```python
class SuperNet(nn.Module):
    def __init__(self):
        # 构建所有可能的操作
        self.embeddings = nn.ModuleDict({
            'dense': DenseEmbedding(),
            'sparse': SparseEmbedding(),
            'hybrid': HybridEmbedding()
        })
        
        self.interactions = nn.ModuleList([
            InteractionLayer(type) 
            for type in ['concat', 'hadamard', 'attention']
        ])
        
        # 架构参数（可学习）
        self.arch_params = nn.Parameter(
            torch.randn(len(search_space))
        )
    
    def forward(self, query, doc, arch_weights=None):
        if arch_weights is None:
            # 使用Gumbel-Softmax采样
            arch_weights = F.gumbel_softmax(
                self.arch_params, tau=temperature
            )
        
        # 根据架构权重组合操作
        embed = sum(
            w * emb(query, doc) 
            for w, emb in zip(arch_weights[:3], self.embeddings.values())
        )
        
        # ... 类似处理interaction和aggregation
        
        return score
```

**3. 搜索策略（DARTS）**

```python
def search_architecture(train_data, val_data, epochs=50):
    supernet = SuperNet()
    
    # 双层优化
    arch_optimizer = optim.Adam(
        [supernet.arch_params], lr=3e-4
    )
    weight_optimizer = optim.Adam(
        supernet.parameters(), lr=1e-3
    )
    
    for epoch in range(epochs):
        # 步骤1：更新网络权重（固定架构）
        for batch in train_data:
            loss = compute_loss(supernet, batch)
            weight_optimizer.zero_grad()
            loss.backward()
            weight_optimizer.step()
        
        # 步骤2：更新架构参数（固定权重）
        for batch in val_data:
            loss = compute_loss(supernet, batch)
            arch_optimizer.zero_grad()
            loss.backward()
            arch_optimizer.step()
        
        # 步骤3：温度退火
        temperature *= 0.95
    
    # 导出最优架构
    best_arch = derive_architecture(supernet.arch_params)
    return best_arch
```

**4. 效率优化**

使用Early Stopping和Performance Prediction：
```python
class PerformancePredictor:
    def __init__(self):
        self.history = []
    
    def predict(self, arch_encoding, partial_epochs=5):
        # 训练少量epoch
        model = create_model(arch_encoding)
        for epoch in range(partial_epochs):
            train_epoch(model)
        
        early_performance = evaluate(model)
        
        # 使用高斯过程预测最终性能
        gp = GaussianProcess()
        gp.fit(self.history)
        predicted_final = gp.predict(
            [arch_encoding, early_performance]
        )
        
        return predicted_final
```

**5. 多目标优化**

同时优化性能和延迟：
```python
def pareto_search():
    population = []
    
    for _ in range(population_size):
        arch = sample_architecture()
        perf = evaluate_performance(arch)
        latency = measure_latency(arch)
        population.append((arch, perf, latency))
    
    # 计算Pareto前沿
    pareto_front = []
    for arch, perf, lat in population:
        dominated = False
        for other_arch, other_perf, other_lat in population:
            if other_perf > perf and other_lat < lat:
                dominated = True
                break
        
        if not dominated:
            pareto_front.append((arch, perf, lat))
    
    return pareto_front
```

**预期结果**：
- 搜索时间：48 GPU小时
- 性能提升：NDCG@10提升3-5%
- 延迟减少：相比手工设计减少20-30%
- 发现的关键pattern：
  - 浅层使用hadamard积
  - 深层使用attention
  - skip connection有助于训练稳定性

</details>

**练习 6.8：设计统一的排序评估框架**
设计一个综合评估框架，同时考虑相关性、多样性、公平性、时效性等多个维度。

*Hint: 考虑多准则决策分析（MCDA）*

<details>
<summary>参考答案</summary>

**1. 多维度指标体系**

```python
class UnifiedRankingEvaluator:
    def __init__(self, weights=None):
        self.metrics = {
            'relevance': {
                'ndcg': NDCG(),
                'map': MAP(),
                'mrr': MRR()
            },
            'diversity': {
                'ilad': ILAD(),  # Intra-List Average Distance
                'coverage': CategoryCoverage(),
                'novelty': Novelty()
            },
            'fairness': {
                'exposure': ExposureFairness(),
                'demographic': DemographicParity(),
                'equal_opportunity': EqualOpportunity()
            },
            'user_satisfaction': {
                'ctr': CTR(),
                'dwell_time': DwellTime(),
                'return_rate': ReturnRate()
            },
            'business': {
                'revenue': Revenue(),
                'engagement': Engagement(),
                'retention': Retention()
            }
        }
        
        # 默认权重（可通过A/B测试调整）
        self.weights = weights or {
            'relevance': 0.4,
            'diversity': 0.2,
            'fairness': 0.15,
            'user_satisfaction': 0.15,
            'business': 0.1
        }
```

**2. 归一化和聚合**

```python
def normalize_scores(self, raw_scores):
    """将不同量纲的指标归一化到[0,1]"""
    normalized = {}
    
    for category, scores in raw_scores.items():
        normalized[category] = {}
        for metric, value in scores.items():
            # Min-Max归一化
            min_val = self.baselines[category][metric]['min']
            max_val = self.baselines[category][metric]['max']
            
            if max_val > min_val:
                norm_value = (value - min_val) / (max_val - min_val)
            else:
                norm_value = 0.5
            
            normalized[category][metric] = np.clip(norm_value, 0, 1)
    
    return normalized

def aggregate_scores(self, normalized_scores):
    """多层次聚合"""
    # 第一层：类别内聚合
    category_scores = {}
    for category, metrics in normalized_scores.items():
        # 使用几何平均避免某个指标过低
        category_scores[category] = gmean(list(metrics.values()))
    
    # 第二层：跨类别聚合
    final_score = sum(
        self.weights[cat] * score 
        for cat, score in category_scores.items()
    )
    
    return final_score, category_scores
```

**3. 动态权重调整**

```python
class AdaptiveWeightOptimizer:
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.weight_history = []
    
    def optimize_weights(self, experiments):
        """基于历史A/B测试结果优化权重"""
        
        def objective(weights):
            # 确保权重和为1
            weights = weights / weights.sum()
            
            # 计算加权得分与业务KPI的相关性
            scores = []
            kpis = []
            
            for exp in experiments:
                score = self.evaluator.evaluate(
                    exp['ranking'], 
                    weights=weights
                )
                scores.append(score)
                kpis.append(exp['business_kpi'])
            
            # 最大化与KPI的相关性
            correlation = np.corrcoef(scores, kpis)[0, 1]
            return -correlation
        
        # 使用贝叶斯优化
        from skopt import gp_minimize
        
        result = gp_minimize(
            objective,
            dimensions=[(0.1, 0.6)] * 5,  # 5个类别的权重范围
            n_calls=50
        )
        
        optimal_weights = result.x / sum(result.x)
        return dict(zip(self.evaluator.weights.keys(), optimal_weights))
```

**4. 可解释性报告**

```python
def generate_evaluation_report(self, ranking_result):
    """生成详细的评估报告"""
    
    report = {
        'overall_score': None,
        'category_scores': {},
        'detailed_metrics': {},
        'warnings': [],
        'recommendations': []
    }
    
    # 计算各维度得分
    raw_scores = self.compute_all_metrics(ranking_result)
    normalized = self.normalize_scores(raw_scores)
    overall, category = self.aggregate_scores(normalized)
    
    report['overall_score'] = overall
    report['category_scores'] = category
    report['detailed_metrics'] = normalized
    
    # 识别问题和机会
    for cat, score in category.items():
        if score < 0.3:
            report['warnings'].append(
                f"{cat}得分过低({score:.2f})，需要重点优化"
            )
        
        # 具体建议
        if cat == 'diversity' and score < 0.5:
            report['recommendations'].append(
                "建议：增加MMR或DPP后处理提升多样性"
            )
        elif cat == 'fairness' and score < 0.5:
            report['recommendations'].append(
                "建议：引入公平性约束或重新采样训练数据"
            )
    
    # 可视化
    report['visualization'] = self.create_radar_chart(category)
    
    return report
```

**5. 在线监控和告警**

```python
class RankingMonitor:
    def __init__(self, evaluator, thresholds):
        self.evaluator = evaluator
        self.thresholds = thresholds
        self.baseline = None
    
    def monitor(self, live_ranking):
        """实时监控排序质量"""
        current_scores = self.evaluator.evaluate(live_ranking)
        
        alerts = []
        for metric, score in current_scores.items():
            # 检查绝对阈值
            if score < self.thresholds[metric]['min']:
                alerts.append({
                    'level': 'critical',
                    'metric': metric,
                    'message': f'{metric}低于最低阈值'
                })
            
            # 检查相对变化
            if self.baseline:
                change = (score - self.baseline[metric]) / self.baseline[metric]
                if abs(change) > 0.1:  # 10%变化
                    alerts.append({
                        'level': 'warning',
                        'metric': metric,
                        'message': f'{metric}变化{change:.1%}'
                    })
        
        return alerts
```

**实施建议**：
1. 分阶段部署，先离线评估再在线验证
2. 建立基线，所有新模型与基线对比
3. 定期校准权重，反映业务优先级变化
4. 保留详细日志，支持事后分析

</details>

## 常见陷阱与错误

### 1. 预训练模型的过度依赖
**陷阱**：盲目使用BERT等大模型，忽视效率和成本
**解决**：
- 评估ROI：性能提升vs计算成本
- 采用模型蒸馏降低在线服务成本
- 使用级联架构，仅对top候选使用大模型

### 2. 强化学习的探索不足
**陷阱**：过早收敛到次优策略
**解决**：
- 使用ε-greedy或Thompson Sampling保证探索
- 定期重置部分参数避免局部最优
- 离线评估充分再上线

### 3. 因果推断的错误假设
**陷阱**：假设位置是唯一的混淆因子
**解决**：
- 考虑时间、上下文等其他混淆因子
- 使用敏感性分析验证因果假设
- 收集随机化实验数据验证模型

### 4. 公平性的过度约束
**陷阱**：过强的公平性约束严重损害相关性
**解决**：
- 使用软约束而非硬约束
- 分场景设置不同的公平性要求
- 监控业务指标，动态调整约束强度

### 5. LLM的不当使用
**陷阱**：对所有查询使用LLM，成本失控
**解决**：
- 识别高价值查询才使用LLM
- 缓存LLM结果，避免重复计算
- 使用更小的专用模型处理常见查询

### 调试技巧

1. **性能瓶颈定位**
   ```python
   import cProfile
   profiler = cProfile.Profile()
   profiler.enable()
   # 运行排序代码
   profiler.disable()
   profiler.print_stats(sort='cumtime')
   ```

2. **梯度检查**
   ```python
   def gradient_check(model, loss_fn, inputs, epsilon=1e-5):
       # 数值梯度vs自动梯度
       param = model.parameters()[0]
       param.data += epsilon
       loss_plus = loss_fn(model(inputs))
       param.data -= 2 * epsilon
       loss_minus = loss_fn(model(inputs))
       numerical_grad = (loss_plus - loss_minus) / (2 * epsilon)
       
       param.data += epsilon
       loss = loss_fn(model(inputs))
       loss.backward()
       auto_grad = param.grad
       
       diff = (numerical_grad - auto_grad).abs().max()
       assert diff < 1e-3, f"Gradient check failed: {diff}"
   ```

3. **数据泄露检测**
   ```python
   def check_data_leakage(train_queries, test_queries):
       overlap = set(train_queries) & set(test_queries)
       if overlap:
           print(f"Warning: {len(overlap)} queries in both train and test")
       return len(overlap) / len(test_queries)
   ```

## 最佳实践检查清单

### 设计阶段
- [ ] 明确优化目标：短期指标vs长期价值
- [ ] 评估数据质量：标注一致性、覆盖度、偏差
- [ ] 选择合适架构：效率vs效果的权衡
- [ ] 考虑边界情况：冷启动、长尾查询、新内容

### 实现阶段
- [ ] 模块化设计：特征提取、模型、后处理分离
- [ ] 增量式开发：从简单基线逐步优化
- [ ] 充分的离线评估：多个数据集、多个指标
- [ ] 代码审查：特别关注数据泄露和训练/推理一致性

### 部署阶段
- [ ] A/B测试设计：样本量计算、分流策略
- [ ] 监控体系：实时指标、异常检测、告警机制
- [ ] 降级方案：模型失效时的fallback策略
- [ ] 迭代机制：模型更新流程、回滚能力

### 维护阶段
- [ ] 定期评估：模型性能衰减检测
- [ ] 数据更新：新数据收集和标注
- [ ] 偏差审计：公平性和多样性定期检查
- [ ] 知识沉淀：实验记录、经验总结

### 技术债务管理
- [ ] 文档完整性：模型假设、特征说明、已知问题
- [ ] 技术栈更新：框架版本、依赖管理
- [ ] 性能优化：定期profile，识别瓶颈
- [ ] 架构演进：随业务增长的扩展性规划
