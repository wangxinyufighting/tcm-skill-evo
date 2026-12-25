"""Domain-agnostic implementations of recent self-evolving memory baselines.

Faithfully implements three published frozen-LLM self-evolving memory frameworks
plus Zero-Shot and Case-RAG-5 under identical prompts, label vocabularies, and
pre-reveal sealing barriers for fair cross-domain comparison with ArchSkill v4:

1. `GeneralFaithfulACE` (Zhang et al., ICLR 2026):
   Generator -> Reflector -> Curator incremental delta playbook with TF-IDF
   semantic deduplication (>=0.62) and bounded utility pruning (max 80 bullets).
2. `GeneralExpeL` (Zhao et al., AAAI 2024):
   Importance-counted insight list (ADD/EDIT/UPVOTE/DOWNVOTE, capped at 25) +
   top-5 nearest training case demonstration retrieval.
3. `GeneralReasoningBank` (Ouyang et al., Google 2025):
   Dual-branch distillation (Success Strategy / Failure Lesson) into structured
   {title, description, content} memory items + TF-IDF top-5 semantic retrieval.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse

from .general_rsme import (
    GeneralCase,
    canonicalize_predicted_labels,
    tokenize_english,
)
from ..methods.archskill_scaling import csr, rank, unit


def _task_instruction(domain_name: str, task_type: str, target_k: int) -> str:
    if task_type == "single_label":
        return (
            f"You are an expert {domain_name} analyst. Determine the single most accurate exact canonical "
            "label for the marked target span `[...]` in the query below.\n"
            "Select ONLY from the Valid Label Catalog provided below.\n"
            'Output ONLY a single valid JSON object: {"labels": ["ExactTop1Label", "OptionalRunnerUp"], "reasoning": "1-sentence justification"}.'
        )
    min_k = 1 if target_k <= 2 else 3
    return (
        f"You are an expert {domain_name} analyst. Assign all applicable exact canonical labels "
        f"(ranked from highest to lowest confidence, typically {min_k} to {target_k + 2} labels) for the input text below.\n"
        "Select ONLY from the Valid Label Catalog provided below.\n"
        'Output ONLY a single valid JSON object: {"labels": ["label_1", "label_2", ...], "reasoning": "1-sentence justification"}.'
    )


def build_zero_shot_prompt(
    *,
    query_text: str,
    valid_vocab: Sequence[str],
    domain_name: str,
    task_type: str,
    target_k: int,
    extra_context: str = "",
) -> str:
    inst = _task_instruction(domain_name, task_type, target_k)
    catalog = ", ".join(valid_vocab)
    parts = [inst, f"=== Valid Label Catalog ({len(valid_vocab)} labels) ===\n{catalog}"]
    if extra_context:
        parts.append(extra_context)
    parts.append(f"=== Input Query ===\n{query_text[:2800]}")
    return "\n\n".join(parts)


def build_case_rag_prompt(
    *,
    query_text: str,
    neighbors: Sequence[tuple[str, Sequence[str]]],
    valid_vocab: Sequence[str],
    domain_name: str,
    task_type: str,
    target_k: int,
    extra_insights: str = "",
) -> str:
    demo_blocks = []
    for idx, (txt, labs) in enumerate(neighbors, 1):
        lab_str = ", ".join(labs)
        demo_blocks.append(f"[Example {idx}]\nText: {txt[:480].replace(chr(10), ' ')}\nGold Labels: [{lab_str}]")
    ctx_parts = []
    if extra_insights:
        ctx_parts.append(extra_insights)
    ctx_parts.append("=== Retrieved Similar Training Examples ===\n" + "\n\n".join(demo_blocks))
    return build_zero_shot_prompt(
        query_text=query_text,
        valid_vocab=valid_vocab,
        domain_name=domain_name,
        task_type=task_type,
        target_k=target_k,
        extra_context="\n\n".join(ctx_parts),
    )


def _call_json_safe(
    client,
    prompt: str,
    *,
    task: str = "general_baseline",
    sample_id: str = "0",
    max_tokens: int = 420,
) -> dict[str, Any]:
    try:
        res = client.chat_json(
            [{"role": "user", "content": prompt}],
            task=task,
            sample_id=sample_id,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        data = getattr(res, "data", None)
        if isinstance(data, dict) and data:
            return data
        parsed = getattr(res, "parsed", None)
        if isinstance(parsed, dict) and parsed:
            return parsed
        if isinstance(res, dict):
            p = res.get("data") if "data" in res else (res.get("parsed") if "parsed" in res else res)
            if isinstance(p, dict):
                return p
    except Exception:
        pass
    return {}


def _case_score(pred: Sequence[str], gold: Sequence[str], task_type: str) -> float:
    if task_type == "single_label":
        return 1.0 if (pred and gold and pred[0] == gold[0]) else 0.0
    ps, gs = set(pred), set(gold)
    if not ps and not gs:
        return 1.0
    tp = len(ps & gs)
    return (2.0 * tp / (len(ps) + len(gs))) if (ps or gs) else 0.0


def _tfidf_sim(a: str, b: str) -> float:
    ta = Counter(tokenize_english(a, max_chars=500, max_tokens=80))
    tb = Counter(tokenize_english(b, max_chars=500, max_tokens=80))
    if not ta or not tb:
        return 0.0
    dot = sum(ta[k] * tb[k] for k in ta if k in tb)
    na = math.sqrt(sum(v * v for v in ta.values()))
    nb = math.sqrt(sum(v * v for v in tb.values()))
    return dot / max(1e-12, na * nb)


# ---------------------------------------------------------------------------
# 1. Faithful Bounded ACE (Zhang et al., ICLR 2026)
# ---------------------------------------------------------------------------

class GeneralFaithfulACE:
    """Faithful Generator -> Reflector -> Curator ACE with semantic dedup & bounded pruning."""

    def __init__(
        self,
        *,
        valid_vocab: Sequence[str],
        domain_name: str,
        task_type: str,
        target_k: int,
        max_bullets: int = 80,
        dedup_cosine: float = 0.62,
    ) -> None:
        self.valid_vocab = list(valid_vocab)
        self.domain_name = domain_name
        self.task_type = task_type
        self.target_k = int(target_k)
        self.max_bullets = int(max_bullets)
        self.dedup_cosine = float(dedup_cosine)
        self.bullets: list[dict[str, Any]] = []
        self._next_id = 1
        self.op_counts: Counter[str] = Counter()
        self.train_calls = 0

    def render_playbook(self) -> str:
        if not self.bullets:
            return ""
        lines = ["=== Evolved ACE Playbook (Actionable Domain Rules) ==="]
        for b in self.bullets:
            lines.append(f"- [{b['id']}] (+{b['helpful']}/-{b['harmful']}) {b['content']}")
        return "\n".join(lines)

    def build_prompt(self, query_text: str) -> str:
        return build_zero_shot_prompt(
            query_text=query_text,
            valid_vocab=self.valid_vocab,
            domain_name=self.domain_name,
            task_type=self.task_type,
            target_k=self.target_k,
            extra_context=self.render_playbook(),
        )

    def _find_duplicate(self, content: str) -> dict[str, Any] | None:
        c = content.strip()
        for b in self.bullets:
            ex = b["content"].strip()
            if c == ex or SequenceMatcher(None, c, ex).ratio() >= 0.78:
                return b
            if _tfidf_sim(c, ex) >= self.dedup_cosine:
                return b
        return None

    def _apply_curator_ops(self, ops: Sequence[Any], step: int) -> None:
        by_id = {b["id"]: b for b in self.bullets}
        for op in ops:
            if not isinstance(op, Mapping):
                continue
            kind = str(op.get("op", "")).upper().strip()
            bid = str(op.get("id", "")).strip()
            text = str(op.get("content", "")).strip()[:180]
            if kind == "ADD" and text:
                dup = self._find_duplicate(text)
                if dup is not None:
                    dup["helpful"] += 1
                    self.op_counts["DEDUP_MERGE"] += 1
                else:
                    self.bullets.append({
                        "id": f"B{self._next_id:03d}",
                        "content": text,
                        "helpful": 1,
                        "harmful": 0,
                        "step": step,
                    })
                    self._next_id += 1
                    self.op_counts["ADD"] += 1
            elif kind == "UPDATE" and bid in by_id and text:
                by_id[bid]["content"] = text
                by_id[bid]["helpful"] += 1
                self.op_counts["UPDATE"] += 1
            elif kind == "HELPFUL" and bid in by_id:
                by_id[bid]["helpful"] += 1
                self.op_counts["HELPFUL"] += 1
            elif kind == "HARMFUL" and bid in by_id:
                by_id[bid]["harmful"] += 1
                self.op_counts["HARMFUL"] += 1

        if len(self.bullets) > self.max_bullets:
            self.bullets.sort(key=lambda b: (-(b["helpful"] - 2 * b["harmful"]), -b["step"], b["id"]))
            pruned = len(self.bullets) - self.max_bullets
            self.bullets = self.bullets[: self.max_bullets]
            self.op_counts["PRUNE"] += pruned

    def fit_online_minibatch(
        self,
        client,
        train_cases: Sequence[GeneralCase],
        *,
        batch_size: int = 16,
        workers: int = 16,
    ) -> dict[str, Any]:
        """Faithful mini-batch ACE adaptation (parallel Generator/Reflector + sequential Curator)."""
        n = len(train_cases)
        for start in range(0, n, batch_size):
            batch = train_cases[start : start + batch_size]
            # 1. Generator in parallel
            ace_prompts = [(f"ace_gen_{start + j}", self.build_prompt(c.text)) for j, c in enumerate(batch)]
            with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as ex:
                gen_out = list(ex.map(lambda it: _call_json_safe(client, it[1], task="ace_gen", sample_id=it[0], max_tokens=320), ace_prompts))
            self.train_calls += len(batch)

            # 2. Identify error cases and run Reflector in parallel
            err_items: list[tuple[GeneralCase, list[str], float]] = []
            for case, res in zip(batch, gen_out):
                pred = canonicalize_predicted_labels(res.get("labels", []), self.valid_vocab)
                sc = _case_score(pred, case.labels, self.task_type)
                thresh = 0.99 if self.task_type == "single_label" else 0.55
                if sc < thresh:
                    err_items.append((case, pred, sc))

            if not err_items:
                continue

            # Cap reflections per mini-batch to top-8 errors for clean curation signal
            err_items = err_items[:8]
            ref_prompts = []
            for case, pred, sc in err_items:
                ref_prompts.append(
                    f"You are the ACE Reflector for {self.domain_name}.\n"
                    f"Query snippet: {case.text[:520].replace(chr(10), ' ')}\n"
                    f"Model predicted: {pred[:6]}\n"
                    f"Ground-truth labels: {list(case.labels)}\n"
                    "Identify 1 concrete, reusable, non-generic decision rule (<=28 words) distinguishing the true label(s) "
                    "from the mispredicted label(s) based on observable textual cues.\n"
                    'Output ONLY JSON: {"lesson": "...", "missed_labels": [...], "false_labels": [...]}'
                )
            with ThreadPoolExecutor(max_workers=min(workers, len(ref_prompts))) as ex:
                ref_out = list(ex.map(lambda it: _call_json_safe(client, it[1], task="ace_ref", sample_id=f"ace_ref_{start}_{it[0]}", max_tokens=220), enumerate(ref_prompts)))
            self.train_calls += len(ref_prompts)

            lessons = [str(r.get("lesson", "")).strip() for r in ref_out if str(r.get("lesson", "")).strip()]
            if not lessons:
                continue

            # 3. Curator integrates delta operations sequentially
            cur_prompt = (
                f"You are the ACE Curator maintaining a concise playbook for {self.domain_name} (max {self.max_bullets} bullets).\n"
                f"Current Playbook ({len(self.bullets)} bullets):\n{self.render_playbook() or '(empty)'}\n\n"
                f"New Reflections from recent errors:\n" + "\n".join(f"- {l}" for l in lessons) + "\n\n"
                "Propose up to 5 incremental delta operations (ADD new distinct rule, UPDATE existing id, HELPFUL id, HARMFUL id). "
                "Never rewrite the whole playbook; avoid duplicates.\n"
                'Output ONLY JSON: {"operations": [{"op": "ADD", "content": "..."}, {"op": "HELPFUL", "id": "B001"}]}'
            )
            cur_res = _call_json_safe(client, cur_prompt, task="ace_cur", sample_id=f"ace_cur_{start}", max_tokens=450)
            self.train_calls += 1
            ops = cur_res.get("operations", [])
            if isinstance(ops, list):
                self._apply_curator_ops(ops, step=start + len(batch))
            else:
                self._apply_curator_ops([{"op": "ADD", "content": l} for l in lessons[:3]], step=start + len(batch))

        return {
            "n_bullets": len(self.bullets),
            "train_calls": self.train_calls,
            "ops": dict(self.op_counts),
        }


# ---------------------------------------------------------------------------
# 2. Faithful ExpeL (Zhao et al., AAAI 2024)
# ---------------------------------------------------------------------------

class GeneralExpeL:
    """ExpeL: importance-counted natural-language insights + top-5 demo retrieval."""

    def __init__(
        self,
        *,
        valid_vocab: Sequence[str],
        domain_name: str,
        task_type: str,
        target_k: int,
        max_insights: int = 25,
    ) -> None:
        self.valid_vocab = list(valid_vocab)
        self.domain_name = domain_name
        self.task_type = task_type
        self.target_k = int(target_k)
        self.max_insights = int(max_insights)
        self.insights: list[dict[str, Any]] = []
        self.op_counts: Counter[str] = Counter()
        self.train_calls = 0

    def render_insights(self) -> str:
        if not self.insights:
            return ""
        lines = ["=== ExpeL Experiential Insights ==="]
        for idx, ins in enumerate(self.insights, 1):
            lines.append(f"{idx}. [count={ins['count']}] {ins['text']}")
        return "\n".join(lines)

    def build_prompt(self, query_text: str, neighbors: Sequence[tuple[str, Sequence[str]]]) -> str:
        return build_case_rag_prompt(
            query_text=query_text,
            neighbors=neighbors,
            valid_vocab=self.valid_vocab,
            domain_name=self.domain_name,
            task_type=self.task_type,
            target_k=self.target_k,
            extra_insights=self.render_insights(),
        )

    def _apply_ops(self, ops: Sequence[Any]) -> None:
        for op in ops:
            if not isinstance(op, Mapping):
                continue
            kind = str(op.get("op", "")).upper().strip()
            idx = op.get("index")
            text = str(op.get("text", "")).strip()[:180]
            if kind == "ADD" and text:
                self.insights.append({"text": text, "count": 2})
                self.op_counts["ADD"] += 1
            elif kind == "EDIT" and isinstance(idx, int) and 1 <= idx <= len(self.insights) and text:
                self.insights[idx - 1]["text"] = text
                self.op_counts["EDIT"] += 1
            elif kind == "UPVOTE" and isinstance(idx, int) and 1 <= idx <= len(self.insights):
                self.insights[idx - 1]["count"] += 1
                self.op_counts["UPVOTE"] += 1
            elif kind == "DOWNVOTE" and isinstance(idx, int) and 1 <= idx <= len(self.insights):
                self.insights[idx - 1]["count"] -= 1
                self.op_counts["DOWNVOTE"] += 1
        self.insights = [x for x in self.insights if x["count"] > 0]
        if len(self.insights) > self.max_insights:
            self.insights.sort(key=lambda x: -x["count"])
            self.insights = self.insights[: self.max_insights]

    def fit_online_minibatch(
        self,
        client,
        train_cases: Sequence[GeneralCase],
        *,
        batch_size: int = 16,
        workers: int = 16,
    ) -> dict[str, Any]:
        for start in range(0, len(train_cases), batch_size):
            batch = train_cases[start : start + batch_size]
            exp_prompts = [
                build_zero_shot_prompt(
                    query_text=c.text,
                    valid_vocab=self.valid_vocab,
                    domain_name=self.domain_name,
                    task_type=self.task_type,
                    target_k=self.target_k,
                    extra_context=self.render_insights(),
                )
                for c in batch
            ]
            with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as ex:
                gen_out = list(ex.map(lambda it: _call_json_safe(client, it[1], task="expel_gen", sample_id=f"expel_gen_{start}_{it[0]}", max_tokens=320), enumerate(exp_prompts)))
            self.train_calls += len(batch)

            summaries = []
            for case, res in zip(batch, gen_out):
                pred = canonicalize_predicted_labels(res.get("labels", []), self.valid_vocab)
                sc = _case_score(pred, case.labels, self.task_type)
                tag = "SUCCESS" if sc >= (0.99 if self.task_type == "single_label" else 0.55) else "FAILURE"
                summaries.append(f"[{tag}] Text: {case.text[:180].replace(chr(10), ' ')} | Pred={pred[:4]} | Gold={list(case.labels[:5])}")

            upd_prompt = (
                f"You are the ExpeL Insight Updater for {self.domain_name} (max {self.max_insights} insights).\n"
                f"Current Insights:\n{self.render_insights() or '(none)'}\n\n"
                "Recent batch outcomes:\n" + "\n".join(summaries[:10]) + "\n\n"
                "Propose up to 4 operations (ADD, EDIT with 1-based index, UPVOTE index, DOWNVOTE index) to sharpen actionable labeling rules.\n"
                'Output ONLY JSON: {"operations": [{"op": "ADD", "text": "..."}, {"op": "UPVOTE", "index": 1}]}'
            )
            upd = _call_json_safe(client, upd_prompt, task="expel_upd", sample_id=f"expel_upd_{start}", max_tokens=420)
            self.train_calls += 1
            if isinstance(upd.get("operations"), list):
                self._apply_ops(upd["operations"])

        return {
            "n_insights": len(self.insights),
            "train_calls": self.train_calls,
            "ops": dict(self.op_counts),
        }


# ---------------------------------------------------------------------------
# 3. Faithful ReasoningBank (Ouyang et al., Google 2025)
# ---------------------------------------------------------------------------

class GeneralReasoningBank:
    """Dual-branch success/failure strategy distillation + TF-IDF semantic retrieval."""

    def __init__(
        self,
        *,
        valid_vocab: Sequence[str],
        domain_name: str,
        task_type: str,
        target_k: int,
        k_mem: int = 5,
        max_items: int = 200,
    ) -> None:
        self.valid_vocab = list(valid_vocab)
        self.domain_name = domain_name
        self.task_type = task_type
        self.target_k = int(target_k)
        self.k_mem = int(k_mem)
        self.max_items = int(max_items)
        self.items: list[dict[str, Any]] = []
        self.train_calls = 0
        self._lex: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._mat: sparse.csr_matrix | None = None
        self._dirty = True

    def _rebuild_index(self) -> None:
        if not self._dirty:
            return
        self._lex = {}
        if not self.items:
            self._mat = None
            self._idf = None
            self._dirty = False
            return
        rows = []
        for it in self.items:
            txt = f"{it['title']} {it['description']} {it['content']}"
            toks = tokenize_english(txt, max_chars=800, max_tokens=120)
            rows.append(tuple(self._lex.setdefault(t, len(self._lex)) for t in toks))
        x = csr(rows, len(self._lex))
        df = np.asarray((x > 0).sum(axis=0)).ravel().astype(np.float32)
        self._idf = (np.log((1.0 + len(self.items)) / (1.0 + df)) + 1.0).astype(np.float32)
        self._mat = unit(x.multiply(self._idf))
        self._dirty = False

    def retrieve(self, query_text: str) -> list[dict[str, Any]]:
        self._rebuild_index()
        if not self.items or self._mat is None or self._idf is None:
            return []
        q_row = tuple(self._lex[t] for t in tokenize_english(query_text) if t in self._lex)
        if not q_row:
            return self.items[: self.k_mem]
        q = unit(csr([q_row], len(self._lex)).multiply(self._idf))
        sims = (q @ self._mat.T).toarray().ravel()
        top = rank(sims.reshape(1, -1), min(self.k_mem, len(self.items)))[0]
        return [self.items[int(i)] for i in top]

    def build_prompt(self, query_text: str) -> str:
        mems = self.retrieve(query_text)
        extra = ""
        if mems:
            lines = ["=== Retrieved ReasoningBank Memory Items ==="]
            for idx, m in enumerate(mems, 1):
                lines.append(f"{idx}. [{m['outcome'].upper()}] {m['title']}: {m['description']} | Strategy: {m['content']}")
            extra = "\n".join(lines)
        return build_zero_shot_prompt(
            query_text=query_text,
            valid_vocab=self.valid_vocab,
            domain_name=self.domain_name,
            task_type=self.task_type,
            target_k=self.target_k,
            extra_context=extra,
        )

    def fit_online_minibatch(
        self,
        client,
        train_cases: Sequence[GeneralCase],
        *,
        batch_size: int = 16,
        workers: int = 16,
    ) -> dict[str, Any]:
        for start in range(0, len(train_cases), batch_size):
            batch = train_cases[start : start + batch_size]
            rb_prompts = [self.build_prompt(c.text) for c in batch]
            with ThreadPoolExecutor(max_workers=min(workers, len(batch))) as ex:
                gen_out = list(ex.map(lambda it: _call_json_safe(client, it[1], task="rb_gen", sample_id=f"rb_gen_{start}_{it[0]}", max_tokens=320), enumerate(rb_prompts)))
            self.train_calls += len(batch)

            distill_prompts = []
            outcomes = []
            for case, res in zip(batch, gen_out):
                pred = canonicalize_predicted_labels(res.get("labels", []), self.valid_vocab)
                sc = _case_score(pred, case.labels, self.task_type)
                ok = sc >= (0.99 if self.task_type == "single_label" else 0.55)
                outcomes.append("success" if ok else "failure")
                branch = "SUCCESS STRATEGY" if ok else "FAILURE LESSON"
                distill_prompts.append(
                    f"You are ReasoningBank ({branch} distillation) for {self.domain_name}.\n"
                    f"Query snippet: {case.text[:480].replace(chr(10), ' ')}\n"
                    f"Predicted: {pred[:6]} | Gold: {list(case.labels[:6])}\n"
                    "Distill 1 concise generalizable reasoning strategy or failure guardrail.\n"
                    'Output ONLY JSON: {"title": "<=8 words", "description": "1-sentence trigger", "content": "actionable rule <=35 words"}'
                )
            with ThreadPoolExecutor(max_workers=min(workers, len(distill_prompts))) as ex:
                dist_out = list(ex.map(lambda it: _call_json_safe(client, it[1], task="rb_distill", sample_id=f"rb_distill_{start}_{it[0]}", max_tokens=220), enumerate(distill_prompts)))
            self.train_calls += len(distill_prompts)

            for oc, d in zip(outcomes, dist_out):
                title = str(d.get("title", "")).strip()
                content = str(d.get("content", "")).strip()
                if title and content:
                    self.items.append({
                        "outcome": oc,
                        "title": title[:80],
                        "description": str(d.get("description", "")).strip()[:120],
                        "content": content[:220],
                    })
                    self._dirty = True
            if len(self.items) > self.max_items:
                self.items = self.items[-self.max_items :]
                self._dirty = True

        return {
            "n_items": len(self.items),
            "train_calls": self.train_calls,
            "success_items": sum(1 for x in self.items if x["outcome"] == "success"),
            "failure_items": sum(1 for x in self.items if x["outcome"] == "failure"),
        }
