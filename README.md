# PathRAG Dynamic Evidence Compression

本项目聚焦 **PathRAG 检索链路中的请求内 Context 降冗问题**。  
在不修改底层图索引、检索流程与生成模型的前提下，我们在 **PathRAG 原始结构化 Context 进入生成模型之前**，加入一个 **动态证据感知（dynamic evidence-aware）上下文压缩模块**，用于减少重复实体、同质关系、弱相关来源文本和冗长路径展开，从而降低 Prompt 长度与推理时延，并尽量保持答案质量稳定。

上游项目：  
[BUPT-GAMMA/PathRAG](https://github.com/bupt-gamma/pathrag)

---

## 1. 项目背景

图驱动检索增强生成（graph-based RAG）能够把实体、关系、路径和来源文本组织为可检索的结构化知识，因此相比传统文本块检索，更适合支持：

- 多跳关系推理；
- 跨文档证据关联；
- 答案来源追溯；
- 全局主题分析。

但图结构提升了知识关联能力，也显著拉长了在线链路。一次请求通常要经历：

1. 查询分析；
2. 节点检索；
3. 路径搜索与剪枝；
4. 来源文本回取；
5. Context 组装；
6. 大模型生成。

在这个过程中，**请求内 Context 冗余** 是非常实际的工程问题：

- 为保证召回率，原始检索结果往往包含大量重复实体；
- 同一语义关系可能以不同方向、不同路径或不同来源反复出现；
- 很多来源文本虽相关，但信息密度低、内容重复，或与当前问题关联较弱；
- 最终导致 Prompt 过长，抬高 Prefill、TTFT、Latency 和整体生成成本。

因此，本项目关注的问题不是“重写 PathRAG 的检索算法”，而是：

> **如何在 PathRAG 已完成检索并构造出原始结构化 Context 之后，进一步选择和重组证据，使最终输入模型的 Context 更短、更聚焦，同时尽量保持答案质量不变。**

---

## 2. PathRAG 原始检索与上下文构造流程

下图展示了 PathRAG 的核心工作流：先从问题中抽取关键词，在索引图中进行节点检索，再围绕候选节点对进行路径搜索、路径剪枝与证据回取，最后把保留路径及对应文本证据组织为面向答案生成的 Prompt。

![PathRAG workflow](assets/pathrag_workflow.png)

这个流程的特点是：

- **Node Retrieval** 负责把问题映射到相关节点；
- **Path Retrieval** 负责在节点对之间寻找候选路径，并依据流值、相关性等信号进行剪枝；
- **Path-based prompting** 会把保留路径及证据文本拼接成最终 Context。

也正因为如此，原始 Context 往往天然带有图结构信息，但同时也容易累积：

- 重复实体摘要；
- 重复或反向重复关系；
- 多条路径共享的重复来源片段；
- 低信息密度的长文本扩展。

本项目的方法并不替代上述 PathRAG 检索流程，而是**在其输出结果基础上继续做请求内降冗**。

---

## 3. 方法定位

本项目的方法插入位置如下：

```text
Question
   |
   v
PathRAG Hybrid Retrieval
   |
   v
Original Structured Context
   |
   +-----------------------------+
   |                             |
   | Baseline                    | Compression
   | 直接送入生成模型             | 动态证据筛选与重组后送入生成模型
   v                             v
Baseline Answer            Compression Answer
   |                             |
   +-------------+---------------+
                 v
     Reference-first Quality Judge
```

也就是说：

- **Baseline**：直接使用 PathRAG 原始结构化 Context；
- **Compression**：对同一份原始 Context 进行动态证据感知降冗后，再生成答案。

因此两组实验的唯一差别就是 **Context 处理方式**，最终 Prompt、TTFT、Latency 和 Quality 的变化可以归因于上下文压缩本身。

---

## 4. 核心思路

动态证据降冗不是简单截断，也不是把原始长文本当作普通段落压缩。它利用 PathRAG 检索结果已经具备的结构边界，将原始 Context 拆解为不同类型的证据单元，再围绕当前问题进行筛选与重组。

### 4.1 证据单元解析

原始 Context 会被解析为若干结构化候选，包括但不限于：

- `Source`：来源文本片段；
- `Relation`：实体关系说明；
- `Entity`：实体及其描述；
- `Path / Context Block`：路径说明或上下文片段。

### 4.2 问题画像（Query Profile）

系统从当前问题中识别：

- 关键实体；
- 关键短语；
- 数字事实线索；
- 问题类型；
- 可能需要覆盖的答案侧面（answer aspects）。

### 4.3 动态预算分配

根据：

- 原始 Context 长度；
- 问题复杂度；
- 证据覆盖情况；

动态确定目标保留长度，而不是固定裁剪到某个统一 Token 数。

### 4.4 候选证据评分

候选证据会结合多个信号进行排序，包括：

- 与问题的语义相关性；
- 实体、短语和数字事实命中情况；
- 图检索产生的 `rank / weight / position` 等辅助信号；
- 新增证据对答案侧面的补充价值。

其中，图结构信号只是辅助，不是唯一依据。方法并不依赖“节点越多越重要”或“图分数越高越保留”的静态假设。

### 4.5 去重与重组

候选排序后，系统进一步执行：

- 实体去重；
- 正反方向重复关系合并；
- 低相关分支删除；
- 冗长来源片段压缩；
- MMR 风格的近重复抑制。

最后将保留内容重组为更适合生成模型使用的三层结构：

1. **Supporting Evidence**（核心证据）
2. **Relevant Relations**（关键关系）
3. **Supporting Entities**（辅助实体）

并在证据不足时，**安全回退到原始 Context**，避免过度压缩导致答案质量显著下降。

---

## 5. 典型样例：降冗前后 Context 对比

下面这张图展示了本方法如何对 PathRAG 的原始结构化 Context 做二次加工。

![典型样例：降冗前后 Context 对比](assets/context_compression_case.png)

### 图示说明

该例中，原始 Context 存在以下典型冗余：

- **重复实体**：同一实体在多条路径、多个来源和多个上下文块中反复出现；
- **重复关系**：相同或语义相近的关系以不同方向或不同描述方式多次出现；
- **冗长来源文本**：长段来源文本中只有少量内容与当前问题直接相关；
- **路径展开冗余**：路径检索为了保留召回而引入了大量低信息密度分支。

压缩过程主要做了这些事情：

1. 按实体、关系、来源片段和路径结构切分候选证据；
2. 根据当前问题筛选高价值证据；
3. 合并重复实体与反向重复关系；
4. 删除低相关分支与低信息密度片段；
5. 将最终保留内容重组为“核心实体—关键关系—精炼来源证据”三层结构。

这个例子强调的是：

> **本方法对图结构的利用，不是机械依赖某个分数裁剪，而是把 PathRAG 检索结果中的实体—关系—路径—来源边界保留下来，并据此进行问题相关的证据重组。**

---

## 6. 实验设置

本项目的 demo 实验只保留两组：

- **Baseline**：原始 PathRAG Context
- **Compression**：动态证据感知降冗后的 Context

### 6.1 数据与配置

- Dataset: **UltraDomain Biology QA**
- Samples: **前 60 条问题**
- Retrieval mode: **hybrid**
- Top-k: **60**
- Generation model: **Qwen3-8B** (served by vLLM)
- Embedding: **local Jina embedding**
- Concurrency: **4**
- Phases: **Baseline / Compression**
- Quality Judge: **reference-first LLM-as-Judge**

### 6.2 评测口径

主要关注以下指标：

- **Final Prompt Tokens**
- **E2E TTFT**
- **E2E Latency**
- **Model-serving TTFT**
- **Mean Quality**
- **Reference Coverage**

其中端到端 TTFT 定义为：

```text
E2E TTFT
= Query Analysis
+ Retrieval & Context Construction
+ Context Processing
+ Model-Serving TTFT
```

Compression 复用了对应 Baseline 的：

- Query-analysis 时间；
- Retrieval & Context-construction 时间。

这样做的目的是把对比重点聚焦到 **上下文处理与生成阶段**，从而更清楚地观察压缩模块本身带来的变化。

### 6.3 Win Rate

除平均 Quality 外，还保留一个辅助指标：

- 基于 Quality 分差的 Win Rate；
- 平局阈值固定为 `0.15`；
- 平局时两组各记 `0.5` 个胜场。

需要说明的是，本项目的主结论来自**平均质量与时延变化**；Win Rate 只作为辅助参考。

---

## 7. 实验结果

### 7.1 核心结果表

| Metric | Baseline | Compression | Change |
|---|---:|---:|---:|
| Final prompt tokens | 24,837.6 | 6,874.5 | **-72.32%** |
| E2E TTFT | 13.588 s | 9.143 s | **-32.71%** |
| E2E latency | 30.411 s | 18.074 s | **-40.57%** |
| Model-serving TTFT | 5.704 s | 0.823 s | **-85.57%** |
| Context processing | 0.000 s | 0.436 s | +0.436 s |
| Mean Quality | 8.5043 | 8.5018 | -0.0025 |
| Reference coverage | 8.3000 | 8.2500 | -0.0500 |

### 7.2 结果解读

这组结果表明：

1. **Prompt 显著缩短**  
   最终 Prompt 长度从约 24.8K tokens 降至约 6.9K tokens，缩减 **72.32%**。

2. **端到端时延显著下降**  
   即使引入了额外的 Context Processing（平均约 0.436 秒），Compression 仍然将：
   - E2E TTFT 降低 **32.71%**
   - E2E Latency 降低 **40.57%**

3. **生成阶段收益最明显**  
   Model-serving TTFT 从 5.704 秒降至 0.823 秒，下降 **85.57%**。  
   这说明 Prompt 缩短后，Prefill 和生成初始化阶段的开销显著减少。

4. **答案质量基本保持稳定**  
   Mean Quality 从 8.5043 变为 8.5018，几乎不变；Reference Coverage 仅轻微下降。  
   说明压缩主要削减的是冗余输入，而不是问题真正需要的高价值证据。

### 7.3 安全回退

- 全部样本：**60 / 60** 完成生成与质量评测；
- 实际执行压缩：**56 / 60**；
- 安全回退到原始 Context：**4 / 60**。

这 4 条样本说明安全回退机制正常工作：当系统判断直接证据不足、继续压缩可能损害答案质量时，会保守保留原始 Context。

### 7.4 Win Rate

辅助性的基于 Quality 分差的 Win Rate 结果为：

- Baseline：**55.0%**
- Compression：**45.0%**
- Ties：**26**

因此，本项目不宣称 Compression 在逐样本胜负上优于 Baseline。更准确的结论是：

> **Compression 的主要价值在于显著减少 Prompt 与推理时延，同时让平均答案质量基本保持不变。**

---

## 8. 可视化结果

### Quality

![Quality boxplot](results/biology_n60/figures/boxplot_quality.png)

### Prompt length

![Prompt length boxplot](results/biology_n60/figures/boxplot_prompt_tokens.png)

### End-to-end TTFT

![End-to-end TTFT boxplot](results/biology_n60/figures/boxplot_e2e_ttft.png)

### TTFT decomposition

![End-to-end TTFT breakdown](results/biology_n60/figures/e2e_ttft_breakdown_mean.png)

详细数值结果可见：[`results/biology_n60`](results/biology_n60)

---

## 9. Repository Layout

```text
pathrag-dynamic-evidence-demo/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── biology_n60.json
├── scripts/
│   ├── start_qwen3_8b_vllm.sh
│   └── run_biology_demo.sh
├── src/
│   ├── evidence_compressor.py
│   ├── run_pathrag_demo.py
│   └── plot_results.py
├── assets/
│   ├── pathrag_workflow.png
│   └── context_compression_case.png
└── results/
    └── biology_n60/
        ├── README.md
        ├── summary.csv
        ├── samples.csv
        ├── win_rate.json
        ├── experiment_manifest.json
        ├── selected_samples.jsonl
        ├── errors.jsonl
        └── figures/
```

---

## 10. Environment

建议将本项目放在现有 PathRAG 根目录下：

```text
/home/ubuntu/llm/zh/PathRAG/pathrag-dynamic-evidence-demo
```


脚本默认使用现有虚拟环境：

```bash
source /home/ubuntu/llm/zh/PathRAG/.venv/bin/activate
```

默认问题文件为：

```text
/home/ubuntu/llm/zh/PathRAG/processed_dataset/biology/biology_qa_test.jsonl
```

---

## 11. Run

### 11.1 启动 Qwen3-8B vLLM 服务

```bash
cd /home/ubuntu/llm/zh/PathRAG/pathrag-dynamic-evidence-demo
SERVING_GPU=6 bash scripts/start_qwen3_8b_vllm.sh
```

### 11.2 运行 Benchmark

```bash
cd /home/ubuntu/llm/zh/PathRAG/pathrag-dynamic-evidence-demo
CUDA_VISIBLE_DEVICES=5 bash scripts/run_biology_demo.sh
```

默认输出目录：

```text
results/biology_n60
```

如果已经生成 Baseline checkpoint，也可以用：

```bash
RESUME_BASELINE=1 bash scripts/run_biology_demo.sh
```

---

## 12. Result Files

- `summary.csv`：Baseline 与 Compression 的汇总指标；
- `samples.csv`：逐样本 Prompt、时延、质量与回退信息；
- `win_rate.json`：基于 Quality 分差的 Win Rate；
- `experiment_manifest.json`：实验配置与数据集信息；
- `selected_samples.jsonl`：本次实验使用的 60 条样本；
- `errors.jsonl`：运行或 Judge 错误；
- `results/biology_n60/README.md`：结果摘要；
- `figures/`：四张核心结果图。

---

## 13. 项目结论

本项目说明：

> 在 PathRAG 已完成图检索和原始结构化 Context 构造之后，进一步执行动态证据感知降冗，可以在几乎不影响平均答案质量的前提下，显著减少最终 Prompt 长度，并带来明确的端到端推理加速收益。

从工程角度看，这种方法的特点是：

- 不修改底层图索引；
- 不替代原有检索逻辑；
- 不依赖额外训练压缩模型；
- 作为外接模块即可接入现有图驱动 RAG 系统；
- 既保留证据可追溯性，又显著降低生成侧开销。

这使其非常适合作为 PathRAG / graph-based RAG 系统中的轻量级生成侧优化模块。
