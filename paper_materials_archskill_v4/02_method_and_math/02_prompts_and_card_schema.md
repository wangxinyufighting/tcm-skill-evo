# 技能卡 Schema、中/英双语归纳与合成 Prompt 全集（可直接放入论文附录）

> 本文件全部 Prompt 均逐字核对自核心源码（`src/rskill/s4/archskill_v4_llm.py`, `src/rskill/s4/general_rsme.py`, `src/rskill/s4/general_baselines.py`, `src/rskill/methods/archskill_llm.py`），确保论文附录与实际运行代码零偏差。

---

## 一、中文中医临床（`Gancao-EMR` / `PTM-Unique`）技能卡与单次合成 Prompt

### 1.1 中医 Markdown 技能卡渲染模板（`render_card_markdown_v4`）
每张技能卡包含以下人类可读字段（无任何患者原始病历，完全为聚合临床规律）：
- **标题头**：`### [card_id] {title}（主技能卡 / 互补副技能卡，组合权重 {weight_pct:.0%}）`
- **辨识要点**（`routing_summary`，纯四诊可观测表现，严禁泄漏药名）
- **适用表现**（`indications`）
- **鉴别边界**（`differential_boundaries`，显式对比相邻易混竞争卡）
- **反推证候**（`abduced_syndrome`）与 **治法**（`abduced_treatment`）*(注：训练期零证候/治法金标监督，完全由 LLM 从病历与处方反推归纳)*
- **方义配伍**（`formula_rationale`）
- **三层实证药味优先级**：
  1. `高置信核心骨干（≥70%，契合主证优先排入前5位）`（附君臣佐使角色与功能）
  2. `次高频常配佐药（40%–69%，按主副权重与兼证配伍）`
  3. `低频随症候选（<40%，见对应兼证时加用）`
- **随症加减**（`conditional_modifications`：`{trigger}时加/避/替换{herbs}；{reason}`）
- **避药及理由**（`textbook_traps`）
- **技能成长档案**（前序因果 Shapley 统计，调用 $\ge 5$ 次时附带：`历史前序调用 u 次（正向 pos / 负向 neg，EB 贡献 ±x.x pp）；历史失配警戒特征：...`）

### 1.2 中医 `ArchSkill v4` 分层锚定单次读卡 Prompt（`build_v4_reader_prompt`）
```text
请结合患者完整四诊病历与检索到的技能卡进行辨证论治并开具处方，严格遵守以下三点：
1. 辨证定方：先核对主卡及互补副卡的辨识要点、鉴别边界与技能成长警戒，独立概括证候（syndrome）、治法（treatment）和方名/方义（formula）。
2. 排序锚定：herbs 输出按临床主次与确信度由高到低严格排序的 15 味规范中药（纯字符串数组，无重复）；将确认保留的高置信核心骨干药（主卡≥70%及高权重双卡共有高频核心药）优先排入前 5 位，再结合主副权重与患者兼证，从次高频常配佐药和命中的随症加减规则补齐其余药位，并避开避药条目。
3. 忠实边界：以两张技能卡的用药体系为主，仅当患者存在两张卡均未覆盖的突出症状时，方可酌情补充不超过 1–2 味卡外对症规范药。
只输出一个严格合法 JSON 对象，不要输出 Markdown 代码块或任何额外解释。
输出字段：{"syndrome":["证候"],"treatment":["治法"],"formula":"方名或方义","herbs":["规范中药名"],"reasoning":"简短理由"}
材料：{"patient_text": "...", "composition_guidance": "<主卡主导模式 / 主副互补合方模式>", "selected_cards_markdown": "..."}
```
其中 `composition_guidance` 由 `OSP + 2-Card NNLS` 自动二选一：
- **主卡主导模式（$\rho_1 \ge 0.72$）**：`主卡主导模式（主卡权重 w0%，副卡权重 w1%）：以主卡为核心底方确定主证与主方骨干，副卡仅在患者出现其独有兼证时酌情补充 1–3 味对症药。`
- **主副互补合方模式（$\rho_1 < 0.72$）**：`主副互补合方模式（主卡权重 w0%，互补副卡权重 w1%）：主卡定主证底方，互补副卡用于补足主卡未覆盖的兼证加减，按主副权重综合取舍骨干与佐药。`

---

## 二、英文跨领域通用（`FiNER-139` / `EUR-LEX` / `DDXPlus`）Prompt 全集

### 2.1 难负例对比技能卡归纳 Prompt（`build_general_card_induction_prompt`）
```text
You are inducing a concise, human-interpretable {domain_name} Skill Card from aggregated training cluster statistics and representative training examples.
Strict rules:
1. `routing_summary` must describe observable text patterns/context ONLY (never copy exact label names).
2. `differential_boundaries` must clearly contrast when to pick this skill vs the confusable rivals.
3. Every label mentioned in `conditional_rules` must come directly from `core_labels` or `frequent_adjuncts`.
4. Output ONLY a single valid JSON object matching the schema (no markdown fences).
Schema: {"title":"Concise human-readable skill title (<=10 words)","routing_summary":"Observable textual cues that trigger this skill (NO label names)","indications":["2-4 concrete observable patterns or criteria"],"differential_boundaries":["2-3 rules distinguishing this skill from confusable rivals"],"decision_rationale":"1-2 sentences explaining the underlying domain principle","conditional_rules":[{"trigger":"observable textual cue","action":"ADD or AVOID","labels":["exact label"],"reason":"brief reason"}],"common_pitfalls":[{"label":"confusable wrong label","reason":"when NOT to apply it"}]}
Evidence: {skill_id, domain, task_type, cluster_size, core_labels (>=40%), frequent_adjuncts (12%-40%), discriminative_inclusion_cues (top-8 from w_c), discriminative_exclusion_cues (top-6 from w_c), confusable_rivals (top-2 from excess manifold M), training_examples (3 snippets)}
```

### 2.2 英文 Markdown 技能卡渲染格式（`render_general_card_markdown`）
```markdown
### [S0042] <Concise Skill Title> (Primary Skill Card, weight 78%)
- **Trigger Cues**: <routing_summary — observable patterns only>
- **Indications**: <indications[0..3]>
- **Differential Boundaries**: <differential_boundaries[0..2]>
- **Domain Principle**: <decision_rationale>
- **High-Confidence Core (>=70%, prioritize top slots)**: `label_A` (92%), `label_B` (76%)
- **Frequent Adjuncts (35%-69%, select by text & card weights)**: `label_C` (54%)
- **Conditional Tail Labels (12%-34%, add only if cue matches)**: `label_D` (22%)
- **Rule**: When <trigger> -> ADD/AVOID [`label`] (<reason>)
- **Common Pitfalls to Avoid**: `wrong_label` (<when NOT to apply it>)
```

### 2.3 英文 `ArchSkill v4` 读卡合成 Prompt（`build_general_v4_reader_prompt`）

- **单标签高基数任务（如 `FiNER-139`）**：
```text
You are an expert {domain_name} analyst. Determine the single most accurate exact canonical label for the marked target span `[...]` in the query below.
Instructions:
1. First audit the target span `[...]` and surrounding context against the Indications, Differential Boundaries, and Common Pitfalls of the two Retrieved Skill Cards.
2. If one of the Retrieved Skill Cards clearly matches, output its exact canonical label FIRST (strong prior evidence from historical cases); if BOTH cards clearly fail their Differential Boundaries (e.g., wrong financial concept or pitfall), choose the exact best label from the Valid Label Catalog instead.
3. Output `labels` as a ranked array of 1 to 2 exact canonical labels (most confident FIRST; index 0 is your final answer).
Output ONLY a single valid JSON object: {"labels": ["ExactTop1Label", "OptionalRunnerUp"], "reasoning": "1-sentence justification"}.

=== Valid Label Catalog ({V} labels) ===
<symmetric valid label vocabulary shared identically across ALL 7 arms>

Composition Guidance: <DOMINANT PRIMARY MODE or COMPLEMENTARY DUAL MODE>

=== Retrieved Skill Cards ===
<Rendered Primary + Complementary Secondary Markdown Cards>

=== Input Query ===
<query_text[:2800]>
```

- **多标签集合任务（如 `EUR-LEX`、`DDXPlus`）**：
```text
You are an expert {domain_name} analyst. Assign the exact set of applicable canonical labels (ranked from highest to lowest confidence, typically 3 to {target_k + 2} labels; place highest-confidence core labels first).
Instructions:
1. Verify each card's Trigger Cues, Differential Boundaries, and Pitfalls against the input text.
2. Anchor confirmed High-Confidence Core labels (>=70%) into the top slots, then add supported Adjunct/Conditional labels matching the text; you may also add any clearly applicable label from the Valid Label Catalog missed by both cards.
3. Use exact canonical label names from the Valid Label Catalog (no duplicates).
Output ONLY a single valid JSON object: {"labels": ["label_1", "label_2", ...], "reasoning": "1-sentence justification"}.
```

---

## 三、跨领域 6 个对比基线的公平对称 Prompt 设计（`general_baselines.py`）

为保证 7 臂对照 100% 公平，**所有 7 臂共享完全相同的任务指令、JSON 输出 Schema、合法标签词表（Valid Label Catalog）、确定性标签规范化函数（`canonicalize_predicted_labels`）与截断长度（2,800 字符）**，唯一区别在于注入的外部记忆载体：

| 对比臂 | 注入上下文结构 | 训练期演化机制 |
|---|---|---|
| `zero_shot` | 仅任务指令 + 合法词表 + 查询 | 0 次训练调用 |
| `faithful_ace` (ICLR 2026) | `=== Evolved ACE Playbook ===`（最多 80 条带 `+helpful/-harmful` 计数的增量规则） | Mini-batch (`B=16`, `160` 训练例): `Generator → Reflector → Curator` (`ADD/UPDATE/HELPFUL/HARMFUL` + TF-IDF $\ge 0.62$ 语义去重 + 效用剪枝) |
| `expel` (AAAI 2024) | `=== Learned Domain Insights ===`（最多 25 条）+ `=== Retrieved Similar Training Examples ===`（全 12K 池 Top-5 原例） | 对比反思 (`160` 训练例, `ADD/EDIT/UPVOTE/DOWNVOTE`) + 保留全量 12,000 原例池 |
| `reasoning_bank` (2025) | `=== Retrieved ReasoningBank Memory ===`（从成功/失败双分支记忆库中按 TF-IDF 检索 Top-5 结构化 `{title, description, content}` 条目） | 对 `160` 训练例执行 `Predict → 判对错 → 蒸馏 Success Strategy 或 Failure Lesson`（320 次调用） |
| `case_rag_5` | `=== Retrieved Similar Training Examples ===`（从全 12K 池中按 TF-IDF 检索 Top-5 相似原例及金标） | 0 次训练调用，推理期驻留 12,000 原始训练样本 |
| `archskill_v2` | 与 `v4` 完全相同的 Markdown 技能卡，但由 `v2 EB-DAMR-4` 路由选卡，使用扁平无分层渲染（`tiered=False`）与朴素权重提示 | 同一套 `LOO-OSL` 技能卡（严格控制变量，隔离 `v4` 路由+分层合成增益） |
| **`archskill_v4`** | `CDM-SP + OSP + Exact NNLS` 选出的主卡 + 互补副卡、显式模式/配比指引 + 三层实证优先级渲染 | 同套 `LOO-OSL` 技能卡，0 原始训练样本 |
