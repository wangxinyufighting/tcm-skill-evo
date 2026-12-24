# ArchSkill v4 (RSME) — 2024–2026 Top-Venue Novelty & Collision Audit

> **Audit Date**: 2026-12-24
> **Target Venues**: NeurIPS / ICLR / ICML
> **Method Audited**: `ArchSkill v4` — **Residual Skill-Manifold Evolution (RSME)** (`LOO-OSL v2A` + `CDM-SP` + `OSP` + Exact 2-Card NNLS + Grounded Tiered Markdown Skill Cards + Prefix-Causal Shapley Growth Ledger)

---

## 1. Executive Verdict: Zero Core Collision, With One Crucial Positioning Guardrail

A comprehensive audit across 2024–2026 top-venue & arXiv self-evolving memory / skill-library literature confirms **ZERO collision** on our unified core mathematical engine (**RSME: `LOO-OSL` + `CDM-SP` + `OSP` + Exact 2-Card NNLS + Case-Free Grounded Tiered Markdown Skill Cards**).

**One Critical Guardrail Discovered (`DG-Mem`, Aug 2026, `arXiv:2608.23268`)**:
- `DG-Mem` (Wang et al., 2026) already applies **Shapley-based context attribution to re-weight retrieved memory rules at test time** on top of an instance-grounded exemplar memory (`O(N)` raw exemplars).
- **Why this validates our `v3 → v4` scientific pruning**: In our own `S3.0` / `S3.1` ablations, we *empirically falsified* global Shapley rule re-weighting/demotion (degraded 4/5–5/5 streams) and online Shapley-triggered full-card rewriting (`+0.008pp, p_holm=1.0`).
- **Paper Positioning Rule**:
  1. **NEVER** frame "using Shapley values to re-weight or prune memory rules" as our headline contribution.
  2. Frame **Residual Skill-Manifold Evolution (`RSME`)** as our unique, zero-collision primary contribution, and present our **Prefix-Causal 2-Player Shapley Growth Ledger** strictly as an **auditable domain-expert interpretability & failure-warning diagnostic**—explicitly citing `DG-Mem` and showing empirically why **geometric orthogonal residual pursuit (`CDM-SP + OSP`)** resolves multi-skill redundancy/conflict cleanly without heuristic Shapley re-weighting or raw exemplar retention!

---

## 2. Systematic Side-by-Side Comparison Against Nearest 2024–2026 Works

| Work (Year / Venue) | Frozen Black-Box LLM? | Zero Raw Cases at Inference ($O(C)$)? | Online Lossless Skill Discovery ($N \sim 10^4$)? | Decoupled Excess-Manifold Routing (`CDM-SP + OSP + NNLS`)? | Human-Auditable Cross-Family Transferable Skill Cards? | Core Mechanism & Clear Distinction from `RSME` |
|---|---|---|---|---|---|---|
| **ExpeL** (AAAI 2024) | Yes | No ($O(N)$ demos) | No (flat 25 rules) | No | Partial (flat bullets) | Retains raw training demos + flat `ADD/EDIT/UPVOTE` rules; saturates without structural partitioning. |
| **AWM** (2024) | Yes | Partial | No (static/small) | No | Partial (action traces) | Abstracts linear web-action workflows; no label-manifold geometry or multi-skill orthogonal composition. |
| **Dynamic Cheatsheet** (2025) | Yes | Yes | No (single prompt) | No | Partial (1 growing sheet) | Rewrites/appends a single global cheatsheet; hits context saturation on $10^4$-case streams. |
| **ReasoningBank** (Google 2025) | Yes | Yes | No (unclustered items) | No | Partial (per-case notes) | Distills per-case success/failure notes retrieved by surface similarity; degrades/plateaus on large streams. |
| **Training-Free GRPO** (2025) | Yes | Yes | No (small experience list) | No | Partial (token prior) | Semantic group advantage over rollout trajectories into a flat experience prompt; no manifold routing. |
| **A-MEM** (NeurIPS 2025, `2502.12110`) | Yes | No (episodic graph) | Partial (Zettelkasten) | No | Partial (linked notes) | Links individual episodic notes rather than compressing $18\text{K}$ episodes into $O(C)$ prototype skill cards. |
| **ACE** (ICLR 2026, `2510.04618`) | Yes | Yes | No (flat bullet playbook) | No | Yes (playbook bullets) | Generator/Reflector/Curator delta bullets; lacks online taxonomy splitting & dual-manifold routing. Beaten head-to-head on its own `FiNER-139` (`+3.67pp`), `EUR-LEX` (`+14.73pp`), and `Gancao-EMR`. |
| **Evo-Memory / ReMem** (2025/2026) | Yes | No (episodic store) | No | No | Partial | Action-think-memory refine benchmark & pipeline over episodic trajectories. |
| **SkillRL** (`2602.08234`) & **MemSkill** (`2602.02474`) & **Skill-Pro** (`2602.01869`) | **No (RL updates)** | Partial | Partial | No | Partial | Requires RL weight updates (policy or neural controller training); not zero-weight transferable across closed-source API families. |
| **ERSkill** (2026) | **No (learnable router)** | No (memory store) | Partial (retrieval ops) | No | No (retrieval primitives) | Evolves *executable retrieval primitives* + learnable neural router over an experience trie; does not compress streams into domain skill cards or solve centered label-manifold projection. |
| **DG-Mem** (`2608.23268`, 2026) | Yes | **No** (keeps exemplars) | Partial (offline schemas) | **No** (Shapley rule rank) | Partial (IF-THEN rules) | Offline dual-grained memory (exemplars + IF-THEN rules) using Shapley values to re-weight rules at test time. **RSME** drops raw exemplars ($O(C)$, 34×–86× compression) and replaces heuristic Shapley re-weighting with closed-form `CDM-SP + OSP + NNLS`. |
| **CompactSkills** (Dec 2026) & **The Router Within** (`2609.15982`) | **No (white-box)** | Yes | No (static library) | No (hidden-state probes) | **No** (opaque vectors) | Requires white-box hidden-state probing or cross-attention activation steering inside model weights; incompatible with closed-source APIs and unreadable by domain experts. |
| **SkillWeaver** (`2606.18051`) & **SkillComposer** (`2606.32025`) & **SkillFusion** (2026) | Partial | Yes | **No** (pre-authored tools) | No (DAG / seq decoder) | Yes (MCP tool specs) | Routes/composes *pre-authored static* tool/MCP libraries rather than discovering & evolving domain skill cards online from raw $10^4$-case streams. |
| **ArchSkill v4 / RSME (Ours)** | **Yes (100% black-box)** | **Yes (0 raw cases, 34×–86×)** | **Yes (`LOO-OSL`, $O(\Delta C)$)** | **Yes (`CDM-SP + OSP + NNLS`, `<0.2 ms`)** | **Yes (Markdown Cards + Growth Ledger)** | **Unified geometric decoupling of shared prior $\bar{z}_t$ from excess skill manifold $\Delta \mathcal{Z}_t$ + orthogonal residual pursuit + closed-form NNLS composition + grounded tiered single-call frozen-LLM synthesis.** |

---

## 3. Our Four Non-Colliding, Defensible Contributions for the Paper Introduction

1. **Structural Failure Diagnosis (Shared-Prior Collapse)**: We prove empirically and mathematically why existing verbal memory (`ACE`, `ReasoningBank`, `ExpeL`) and uncentered prototype routing fail to scale monotonically on high-cardinality expert streams ($N \sim 10^4$): ubiquitous core patterns ($\bar{z}_t$) overwhelm personalized/tail cues and collapse multi-skill combination weights to uninformative ~50/50 averages.
2. **Residual Skill-Manifold Evolution (`RSME`)**: A clean, unified, 2-hyperparameter ($\lambda=1.0, \alpha=0.8$) black-box architecture coupling (i) lossless online prototype discovery (`LOO-OSL`) with $O(\Delta C)$ card induction, (ii) closed-form **Centered Dual-Manifold Skill Projection (`CDM-SP`)** compiled strictly case-free (`<0.2 ms`), and (iii) **Orthogonal Residual Skill Pursuit (`OSP`) + Exact 2-Card NNLS** to select complementary skills and calibrate Dominant vs. Complementary synthesis in a single frozen-LLM call.
3. **Human-Auditable Skill Cards + Prefix-Causal Shapley Growth Ledgers (and Honest Falsification of Heuristic Rewriting)**: Induced Markdown skill cards transfer zero-weight across completely heterogeneous frozen LLM families (`DeepSeek → Kimi / GLM`, gaining `+12.5pp` even with **0 numerical router** and `+21–31pp` full), and recover unseen domain rationales (Syndrome & Treatment) with zero rationale supervision. We further show via strict paired ablations why geometric `CDM-SP + OSP` supersedes global Shapley re-weighting and online full-card rewriting, preserving Shapley ledgers cleanly as auditable expert diagnostics.
4. **Cross-Domain, Cross-Lingual, Cross-Regime Generalization (5 Benchmarks, 4 Domains, 2 Languages)**: Without modifying a single equation or hyperparameter, `RSME` achieves monotonic scaling and strong/SOTA frozen-LLM performance across Chinese TCM clinical prescribing (`Gancao-EMR` blind test & `PTM-Unique`), US-GAAP financial accounting (`FiNER-139`, `ACE`'s own benchmark), EU statutory law (`LexGLUE: EUR-LEX`), and Western clinical differential diagnosis (`DDXPlus`, NeurIPS 2022).
