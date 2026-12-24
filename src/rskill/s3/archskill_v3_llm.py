"""Strict train-prefix skill revision and real paired reader gates for S3.1."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from ..data import HerbNormalizer
from ..llm import LLMTransportError
from ..s2 import engine
from ..s2.archskill_v2 import _build_card_evidence_v2, _CARD_SYSTEM_PROMPT, _READER_SYSTEM_PROMPT
from ..methods.archskill_llm import (
    TrainingCase, build_stage_b_prompt, build_stage_c_prompt, deidentify_text,
    filter_card_response, normalize_prediction, render_card_markdown,
)
from ..methods.archskill_v3 import (
    ArchSkillV3Stream, ExactSubprototypeCache, IncrementalPrefixNodeCache, PolicyV2,
    V3Config, _build_eb_damr_4_operator, exact_two_player_shapley, route_and_predict_v3,
)

ARM = "G1_B_norm_D"
WORK_MODEL = "workbuddy-ai/deepseek-v4.1-flash"
JUDGE_MODEL = "gpt-5.6-luna"
STEPS = {"tier1": (100, 250, 500, 1000, 1800), "tier2": (500, 2000, 6000, 18000)}
TRIGGERS = {"tier1": (500, 1000), "tier2": (2000, 6000)}
CAP = {"tier1": 4, "tier2": 10}
REVISION_PROTOCOL = {
    "version": "s3.1-v1", "triggers": TRIGGERS, "per_trigger_cap": CAP,
    "budget": "min(per_trigger_cap,ceil(active_cards/10)), at most one alert per UID",
    "eligibility": "usage >=8, >=3 negative Shapley or directional failures, "
                   "and EB Shapley <= -0.02 or EB secondary <= -0.015 or "
                   "directed secondary conflict with >=3 pairs, >=2 negatives, EB <= -0.015",
    "gate": "first 8 post-trigger routed train cases, same top-2 context, "
            "only target Markdown changes, promote mean NC gain >= 0.002 and > 0",
    "split": "retired UIDs with insufficient evidence stay pending, never inherit into children",
    "reader": "1024/2048", "induction_revision": "3072/4096", "reasoning_effort": "none",
}


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_lock(root: Path) -> tuple[V3Config, dict, dict]:
    # The immutable pre-release snapshot has complete training parameters and no validation.
    lock = read(root / "training_lock_s3_0b.json")
    snapshot = read(root / "progress_s3_0b.json")
    if (lock.get("selected_arm") != ARM or lock.get("validation_used_for_lock") is not False
            or not lock["by_arm"][ARM]["qualified"] or lock != snapshot["training_lock"]
            or snapshot["validation"] or snapshot["phase"] != "training_locked_validation_not_started"):
        raise ValueError("Invalid training lock")
    cfg = V3Config(**snapshot["ablation_parameters"][ARM])
    if cfg != V3Config(residual_mode="g1", b_norm_secondary=True, eta_neg_boundary=0.35):
        raise ValueError("Unexpected training parameters")
    return cfg, lock["by_arm"][ARM]["per_flow"], {
        "run": snapshot["run_id"], "arm": ARM, "config": asdict(cfg),
        "file_sha256": engine.sha256_file(root / "training_lock_s3_0b.json"),
        "policy": asdict(PolicyV2()),
    }


def clean(text: str) -> str:
    value = deidentify_text(text)
    value = re.sub(r"[\w.+-]+@[\w.-]+\.\w+|https?://\S+|\d{7,}", "[已脱敏]", value)
    return re.sub(r"(?:门诊号|病案号|住院号|就诊卡号|微信号|工作单位|联系电话|医生姓名|医师姓名)"
                  r"\s*[:：]?\s*[^，。；,;\n]{1,45}", "[已脱敏]", value)


def check_rows(rows: list[dict], ids: list[str]) -> None:
    if (len(ids) != len(set(ids)) or [r["case_id"] for r in rows] != ids
            or not all(r.get("ok") is True for r in rows)):
        raise ValueError("Prediction identity, order or coverage mismatch")


def seal(path: Path, rows: list[dict], ids: list[str]) -> dict:
    """Write, fsync, reread and verify before any reveal. Never silently replace a different plan."""
    check_rows(rows, ids)
    if not path.exists():
        engine.atomic_write_jsonl(path, rows)
    disk = engine.read_jsonl(path)
    check_rows(disk, ids)
    if digest(rows) != digest(disk):
        raise ValueError("Sealed predictions differ from in-memory decisions")
    return {"count": len(ids), "ids_sha256": digest(ids), "sha256": engine.sha256_file(path)}


class RequestPool:
    """One bounded pool per endpoint. Deduplicate logical calls and fingerprint every retry."""
    def __init__(self, client, traffic, workers: int, protocol: str, journal: Path):
        self.client, self.traffic = client, traffic
        self.workers, self.protocol, self.journal = workers, protocol, journal
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.inflight: dict[str, Future] = {}
        self.guard = threading.RLock()
        self.stats = defaultdict(Counter)
        self.client._allow_legacy_cache_fallback = False
        self.started = time.monotonic()

    def snapshot(self) -> dict:
        with self.guard:
            return {"model": self.client.model, "workers": self.workers, "traffic": self.traffic.snapshot(),
                    "by_stage": {k: dict(v) for k, v in self.stats.items()},
                    "ledger": self.client.ledger.summary(), "seconds": round(time.monotonic()-self.started, 2)}

    def close(self):
        self.executor.shutdown(wait=True)
        self.client.close()

    def submit(self, stage: str, identity: Any, messages: list[dict], check: Callable,
               tokens: tuple[int, int], retry_prompt: str = "") -> Future:
        request = digest([self.protocol, stage, identity, self.client.endpoint_id,
                          self.client.model, "none", 0, tokens, messages, retry_prompt])
        with self.guard:
            if request in self.inflight:
                self.stats[stage]["deduplicated"] += 1
                return self.inflight[request]
            future = self.executor.submit(self._run, stage, request, messages, check, tokens, retry_prompt)
            self.inflight[request] = future

            def release(_):
                with self.guard:
                    self.inflight.pop(request, None)

            future.add_done_callback(release)
            return future

    def _run(self, stage, request, messages, check, tokens, retry_prompt):
        # RSkillLLMClient commits each response (including malformed ones) to SQLite immediately.
        # A bad response never becomes a valid result and its deterministic repair has a separate key.
        for attempt in range(8):
            mt = tokens[bool(attempt)]
            prompt = messages
            if attempt:
                prompt = [messages[0], {"role": "user", "content": (retry_prompt or messages[-1]["content"])
                          + "\n请补全所有必需字段与非空列表，只输出完整合法 JSON，精简说明，避免截断。"}]
            sid = digest([request, prompt, mt, attempt])
            try:
                res = self.client.chat_json(prompt, task=stage, sample_id=sid, temperature=0,
                                            max_tokens=mt, extra_body={"reasoning_effort": "none"})
            except LLMTransportError as exc:
                with self.guard:
                    self.stats[stage]["transport_failures"] += 1
                if "Non-retriable HTTP" in str(exc) or attempt == 7:
                    raise RuntimeError(f"{stage}: transport interrupted, resume from cache") from None
                time.sleep(min(60, 5 * (2 ** attempt)))
                continue
            out = None
            if res.ok and isinstance(res.data, dict) and res.finish_reason not in ("length", "content_filter"):
                try:
                    out = check(res.data)
                except (KeyError, TypeError, ValueError, AttributeError, IndexError):
                    out = None
            with self.guard:
                counts = self.stats[stage]
                counts["cached" if res.cached else "live"] += 1
                counts["retry"] += int(attempt > 0)
                counts["ok" if out else "invalid"] += 1
                status = self.traffic.snapshot()
                event = {"stage": stage, "key": sid, "request": request, "cached": res.cached,
                         "attempt": attempt, "tokens": mt, "ok": bool(out), "retries": res.retries,
                         "peak": status["peak"], "time": time.time(), "model": self.client.model,
                         "usage": {k: int(res.usage.get(k, 0) or 0) for k in
                                   ("prompt_tokens", "completion_tokens", "total_tokens")}}
                with self.journal.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event, separators=(",", ":")) + "\n")
                if counts["ok"] in (1, 5) or (out and counts["ok"] % 25 == 0):
                    print(stage, dict(counts), status, flush=True)
            if out:
                return out
        raise RuntimeError(f"{stage}: validation exhausted, no score recorded")


def score(herbs, gold, core):
    p = list(dict.fromkeys(herbs))[:15]
    g = set(gold)
    a, b = set(p) - core, g - core
    return (2 * len(a & b) / (len(a) + len(b)) if a or b else 1.0,
            2 * len(set(p) & g) / (15 + len(g)), len(set(p[:5]) & g) / 5)


@dataclass
class Revision:
    uid: int
    trigger_n: int
    champion: dict
    challenger: dict
    alarm: dict
    reflection: str
    proposed_revision: list[str]
    history: list[dict] = field(default_factory=list)
    status: str = "pending"
    decision_n: int | None = None

    def deployed(self):
        return self.challenger if self.status == "accepted" else self.champion

    def observe(self, split, index, prefix, gold, core, pair, cfg):
        if (split != "train" or self.status != "pending" or prefix < self.trigger_n or index < prefix
                or (self.history and index <= self.history[-1]["index"])):
            raise ValueError("Gate requires a fresh post-trigger train pair")
        values = [score(y["herbs"], gold, core) for y in pair]
        self.history.append({"index": index, "prefix": prefix, "champion": values[0],
                             "challenger": values[1], "delta_nc": values[1][0] - values[0][0]})
        if len(self.history) == cfg.gate_window:
            gain = sum(x["delta_nc"] for x in self.history) / len(self.history)
            self.status = "accepted" if gain > 0 and gain >= cfg.gate_min_gain else "rejected"
            self.decision_n = index + 1


def alarm_candidates(stream, failures, used, tier):
    cfg, ledger = stream.cfg, stream.ledger
    active = {c.uid for c in stream.state.cards}
    worst = defaultdict(float)
    for (a, b), stat in ledger.pair_stats.items():
        if a in active and stat.count >= 3 and stat.neg_count >= 2:
            worst[b] = min(worst[b], stat.eb_delta(cfg.eb_m_pair))
    candidates = []
    for uid in sorted(active - set(used)):
        rec = ledger.peek(uid)
        if rec.usage_count < cfg.gate_window or len(failures.get(uid, ())) < cfg.min_neg_cases:
            continue
        quality = rec.eb_shapley(cfg.eb_m_card)
        secondary = rec.eb_secondary_delta(cfg.eb_m_card)
        if (quality <= cfg.demote_shapley_thr or secondary <= cfg.secondary_abstain_thr
                or worst[uid] <= cfg.conflict_abstain_thr):
            candidates.append((min(quality, secondary, worst[uid]), uid, {
                "usage": rec.usage_count, "negative": rec.negative_contribution,
                "eb_quality": quality, "eb_secondary": secondary, "worst_pair": worst[uid],
            }))
    cap = min(CAP[tier], (len(active) + 9) // 10)
    return sorted(candidates)[:cap], len(candidates), cap


def card_from_response(ev, data, revision=False):
    if not data.get("title") or not data.get("formula_rationale"):
        return None
    fields, _ = filter_card_response(ev, data, contrast=True)
    if not all(fields.get(k) for k in ("abduced_syndrome", "abduced_treatment", "formula_rationale")):
        return None
    card = {k: ev[k] for k in ("uid", "version", "core_backbone_stats", "frequent_adjuncts_stats")}
    card.update(fields)
    card["edit"] = int(revision)
    card["_markdown"] = render_card_markdown(card)
    return card


def revise_response(ev, old, obj):
    notes = obj.get("proposed_revision")
    if (not isinstance(obj.get("reflection"), str) or not obj["reflection"].strip()
            or not isinstance(notes, list) or not notes
            or not all(isinstance(x, str) and x.strip() for x in notes)):
        return None
    new = card_from_response(ev, obj["challenger"], revision=True)
    if not new or new["_markdown"].splitlines()[1:] == old["_markdown"].splitlines()[1:]:
        return None
    return obj["reflection"], notes, new


def normalize_reader(obj, normalizer):
    if not all(isinstance(obj.get(k), list) and obj[k] and
               all(isinstance(x, str) and x.strip() for x in obj[k])
               for k in ("syndrome", "treatment", "herbs")):
        return None
    pred = normalize_prediction(obj, normalizer)
    if not all(pred[k] for k in ("syndrome", "treatment", "herbs", "formula", "ok")):
        return None
    return {k: pred[k] for k in ("syndrome", "treatment", "herbs", "formula", "ok")}


def messages(system, prompt):
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def member_evidence(*, card_idx, train_cases, node, cards_members, g_x, s_y, **kwargs):
    """Project S2 evidence onto the only two groups used by its enrichment counts.

    S2 builds a list of token sets for all rows, then computes the counts using
    only two index lists. Keep global IDs in the returned evidence, and keep
    the original column space, row order, IDF, and entire rival-selection matrix.
    """
    if len(cards_members) > 1:
        confusion = np.maximum(0., g_x[card_idx]) * np.maximum(0., 1. - s_y[card_idx])
        confusion[card_idx] = -1.
        rival = int(np.argmax(confusion))
    else:
        rival = card_idx
    rows = list(dict.fromkeys(int(i) for c in (card_idx, rival) for i in cards_members[c]))
    ids = {old: new for new, old in enumerate(rows)}
    groups = [[] for _ in cards_members]
    for c in (card_idx, rival):
        groups[c] = [ids[int(i)] for i in cards_members[c]]
    evidence = _build_card_evidence_v2(
        card_idx=card_idx, train_cases=[train_cases[i] for i in rows],
        node=SimpleNamespace(train=node.train[rows]), cards_members=groups,
        g_x=g_x, s_y=s_y, **kwargs,
    )
    if evidence["rival"]["cluster"] != rival:
        raise ValueError("S2 rival rule changed")
    evidence["members"] = [int(i) for i in cards_members[card_idx]]
    return evidence


class PrefixRunner:
    """A flow has its own training state. Only the transport pool is shared."""
    def __init__(self, tier, flow, cfg, pool, out):
        self.tier, self.flow, self.cfg, self.pool = tier, flow, cfg, pool
        self.out = out / tier / flow
        self.stream = ArchSkillV3Stream(n0=STEPS[tier][0], policy=PolicyV2(), v3_cfg=cfg)
        self.state = self.stream.state
        self.nodes = IncrementalPrefixNodeCache(self.state)
        self.sub = ExactSubprototypeCache()
        self.cases: list[TrainingCase] = []
        self.cards = {}
        self.revisions: dict[int, Revision] = {}
        self.failures = defaultdict(lambda: deque(maxlen=3))
        self.triggers = []
        self.norm = HerbNormalizer()
        self.blocks = []
        self.started = time.monotonic()

    def sync(self):
        self.stream._sync_lineage_events()
        for c in self.state.cards:
            rec = self.stream.ledger.get(c.uid)
            if rec.created_at is None:
                rec.created_at = len(self.cases)
                if rec.origin == "observed":
                    rec.origin = "initial" if len(self.cases) == self.stream.n0 else "add"

    def context(self, queries):
        node = self.nodes.build(queries)
        bundle = _build_eb_damr_4_operator(node, self.state.cards, gamma=self.cfg.gamma,
                                           max_k=self.cfg.max_sub_k, min_sub_size=self.cfg.min_sub_size,
                                           subprototype_cache=self.sub)
        return node, bundle

    def evidence(self, indices, node, bundle):
        if not indices:
            return {}
        mx = bundle["m_x"]
        # Compute exactly the same cosine rows as S2. Evidence is built exclusively
        # from the already revealed medoid and rival members, never a case search.
        gx = (mx @ mx.T.tocsr()).toarray().astype(np.float64)
        members = [c.ids for c in self.state.cards]
        result = {}
        for i in sorted(indices):
            c = self.state.cards[i]
            ev = member_evidence(
                stream_name="prefix", card_idx=i, card_uid=c.uid, card_version=c.refreshed,
                train_cases=self.cases, node=node, cards_members=members, m_x=mx, m_y=bundle["m_y"],
                g_x=gx, s_y=bundle["card_sy"],
            )
            rival = self.state.cards[ev["rival"]["cluster"]]
            ev["rival"]["card_id"] = f"U{rival.uid:04d}"
            result[i] = ev
        return result

    def ensure(self, indices, node, bundle):
        active = self.state.cards
        jobs = {i for i in indices if active[i].uid not in self.revisions and
                (active[i].uid, active[i].refreshed) not in self.cards}
        pending = {}
        for i, ev in self.evidence(jobs, node, bundle).items():
            key = (ev["uid"], ev["version"])
            prompt = build_stage_b_prompt(ev, contrast=True)
            compact = build_stage_b_prompt(ev, contrast=True, compact=True)
            prev = [k for k in self.cards if k[0] == key[0]]
            if prev:
                reference = "\n前版仅作对照，使用当前证据更新。\n" + self.cards[max(prev)]["_markdown"][:500]
                prompt += reference
                compact += reference
            pending[key] = self.pool.submit(
                "induce", [self.flow, len(self.cases), key], messages(_CARD_SYSTEM_PROMPT, prompt),
                lambda data, e=ev: card_from_response(e, data), (3072, 4096), compact)
        for key, future in pending.items():
            card = future.result()
            self.cards[key] = card
            engine.atomic_write_json(self.out / "cards" / f"{key[0]}_{key[1]}.json",
                                     {"prefix": len(self.cases), "digest": digest(card), "card": card})

    def deployed(self, index):
        card = self.state.cards[index]
        if card.uid in self.revisions:
            return self.revisions[card.uid].deployed()
        return self.cards[card.uid, card.refreshed]

    def trigger(self, node, bundle):
        n = len(self.cases)
        chosen, eligible, cap = alarm_candidates(self.stream, self.failures, self.revisions, self.tier)
        self.triggers.append({"prefix": n, "eligible": eligible, "cap": cap, "active": len(self.state.cards),
                              "selected": [uid for _, uid, _ in chosen]})
        engine.atomic_write_json(self.out / "alerts.json", self.triggers)
        if not chosen:
            return
        self.ensure(range(len(self.state.cards)), node, bundle)
        by_uid = {c.uid: i for i, c in enumerate(self.state.cards)}
        evidence = self.evidence({by_uid[uid] for _, uid, _ in chosen}, node, bundle)
        inv = {idx: token for token, idx in self.state.lex.items()}
        jobs = []
        for _, uid, alarm in chosen:
            rec = self.stream.ledger.get(uid)
            i = by_uid[uid]
            ev, old = evidence[i], self.deployed(i)
            examples = list(self.failures[uid])
            if any(ex["index"] >= n for ex in examples):
                raise ValueError("Future failure in revision")
            alarm.update({
                "failure_cues": rec.failure_symptom_cues(inv),
                "conflicts": self.stream.ledger.summarize_pair_relations(uid)[0],
                "fp": rec.oos_false_positive_herbs(self.state.hvocab),
                "missed": rec.oos_missed_herbs(self.state.hvocab),
                "failure_indices": [ex["index"] for ex in examples],
            })
            packet = {k: v for k, v in alarm.items() if k != "failure_indices"}
            packet["examples"] = [{k: v for k, v in ex.items() if k != "index"} for ex in examples]
            packet["original"] = old["_markdown"]
            instruction = (
                "\n现在执行错误反思和局部修订。失败来自同卡历史样本外负贡献或副卡冲突，"
                "不是原卡病例的拟合误差。结合原文、误漏药、失败症状和冲突，保留有效骨干，"
                "具体修订适用范围、鉴别边界与随症加减。不要抄录病历。"
                "最外层只输出 JSON 对象，reflection 为非空反思字符串，proposed_revision 为非空修订字符串数组，"
                "challenger 为完整可直接部署的新版技能卡，严格采用上面的卡片字段结构。"
                "abduced_treatment 至少两项。不得仅改标题。反思证据\n"
                + json.dumps(packet, ensure_ascii=False, separators=(",", ":")))
            prompt = build_stage_b_prompt(ev, contrast=True, compact=True) + instruction
            job = self.pool.submit("reflect", [self.flow, n, uid, digest(old)],
                                   messages(_CARD_SYSTEM_PROMPT, prompt),
                                   lambda d, e=ev, o=old: revise_response(e, o, d), (3072, 4096))
            jobs.append((uid, alarm, old, job))
        for uid, alarm, old, job in jobs:
            reflection, notes, new = job.result()
            self.revisions[uid] = Revision(uid, n, old, new, alarm, reflection, notes)
            rec = self.stream.ledger.get(uid)
            rec.validation_status = "pending"
            rec.reflection, rec.proposed_revision = [reflection], notes
        self.save_revisions()

    def save_revisions(self):
        active = {c.uid for c in self.state.cards}
        rows = []
        for uid, rev in self.revisions.items():
            r = asdict(rev)
            r.update({"active": uid in active, "deployed_sha256": digest(rev.deployed()),
                      "deployed_version": [rev.deployed()["version"], rev.deployed()["edit"]],
                      "gate_history": r.pop("history")})
            rows.append(r)
        engine.atomic_write_json(self.out / "revisions.json", rows)

    def reader(self, row, selected, weights, stage, prefix):
        normalized = [round(float(w / sum(weights)), 4) for w in weights]
        prompt = build_stage_c_prompt("archskill_centroid_purellm", clean(row["text"]),
                                      selected, [0, 1], normalized)
        identity = [self.flow, prefix, digest(row["case_id"]), [digest(c) for c in selected]]
        return self.pool.submit(stage, identity, messages(_READER_SYSTEM_PROMPT, prompt),
                                lambda data: normalize_reader(data, self.norm), (1024, 2048))

    def plan_block(self, rows, t0, prepared):
        """Prepare every arm for the entire block, then seal ordered herb lists together."""
        if any(x["split"] != "train" or "herbs" in x for x in rows) or t0 != len(self.cases):
            raise ValueError("Train-only blinded block required")
        node, route = prepared["node"], prepared["r_out"]
        remaining = {u: self.cfg.gate_window - len(r.history) for u, r in self.revisions.items()
                     if r.status == "pending"}
        targets, needed, plans = [], set(), []
        for j, row in enumerate(rows):
            ids, weights = route["indices"][j], route["weights"][j]
            uids = [self.state.cards[i].uid for i in ids]
            if len(set(uids)) != 2:
                raise ValueError("Two distinct cards required")
            candidates = [prepared["empty_node_codes"], *(prepared["card_top15_node"][i] for i in ids),
                          route["pred"][j]]
            plans.append({"case_id": row["case_id"], "ok": True, "prefix": t0, "uids": uids,
                          "weights": weights, "states": [[node.vocab[c] for c in codes] for codes in candidates],
                          "pairs": []})
            for k, uid in enumerate(uids):
                if remaining.get(uid, 0):
                    if self.revisions[uid].trigger_n > t0:
                        raise ValueError("Gate before trigger")
                    remaining[uid] -= 1
                    needed.update(ids)
                    targets.append((j, k, uid))
        self.ensure(needed, node, prepared["bundle"])
        jobs = []
        for j, k, uid in targets:
            cards = [self.deployed(i) for i in route["indices"][j]]
            rival = cards.copy()
            rival[k] = self.revisions[uid].challenger
            if cards[k] != self.revisions[uid].champion or rival[k] == cards[k]:
                raise ValueError("Unpaired challenger")
            pair = [self.reader(rows[j], x, plans[j]["weights"], "paired_gate", t0)
                    for x in (cards, rival)]
            jobs.append((j, uid, pair, [[digest(c) for c in x] for x in (cards, rival)]))
        for j, uid, pair, hashes in jobs:
            plans[j]["pairs"].append({"uid": uid, "cards": hashes, "predictions": [f.result() for f in pair]})
        return plans

    def reveal(self, rows, prepared, plans, t0):
        if any(row["split"] != "train" for row in rows):
            raise ValueError("Only train may update skills")
        node = prepared["node"]
        core = {node.vocab[i] for i in prepared["core_node_codes"]}
        for j, (row, plan) in enumerate(zip(rows, plans, strict=True)):
            if plan["case_id"] != row["case_id"] or plan["prefix"] != t0:
                raise ValueError("Stale block")
            gold = row["herbs"]
            u = [score(h, gold, core)[0] for h in plan["states"]]
            credit = exact_two_player_shapley(*u)
            for k, uid in enumerate(plan["uids"]):
                phi = credit["phi_b" if k else "phi_a"]
                delta = credit["delta_b_given_a"]
                if phi < -self.cfg.deadband_eps or (k and delta < -self.cfg.deadband_eps):
                    herbs = plan["states"][1+k]
                    self.failures[uid].append({
                        "index": t0+j, "symptoms": clean(row["text"])[:260], "phi": round(phi, 5),
                        "secondary_delta": round(delta, 5), "role": "secondary" if k else "primary",
                        "false_positive": sorted(set(herbs)-set(gold))[:10],
                        "missed": sorted(set(gold)-set(herbs))[:10],
                    })
            for pair in plan["pairs"]:
                uid = pair["uid"]
                rev = self.revisions[uid]
                rev.observe(row["split"], t0+j, t0, gold, core, pair["predictions"], self.cfg)
                rec = self.stream.ledger.get(uid)
                rec.validation_status = rev.status
                rec.gate_history.append({**rev.history[-1], "trigger_n": rev.trigger_n, "status": rev.status})
                if rev.status == "accepted":
                    rec.version += 1
        self.stream._replay_unseen_block(rows, prepared=prepared)
        self.observe(rows)
        if self.revisions:
            self.save_revisions()

    def observe(self, rows):
        for row in rows:
            if row["split"] != "train":
                raise ValueError("Unexpected split")
            self.state.observe(row["text"], row["herbs"], "train")
            self.cases.append(TrainingCase(row["case_id"], row["text_key"], clean(row["text"]),
                                           tuple(row["herbs"]), ()))
        self.sync()

    def train(self, inputs, reveal_labels, expected):
        if any(r["split"] != "train" or "herbs" in r for r in inputs):
            raise ValueError("Blinded train only")
        steps = STEPS[self.tier]
        cur = steps[0]
        self.observe(reveal_labels(inputs[:cur], "train"))
        for nominal in steps:
            target = min(nominal, len(inputs))
            while cur < target:
                end = min(target, cur + self.cfg.replay_block)
                batch = inputs[cur:end]
                node, bundle = self.context([x["text"] for x in batch])
                prepared = self.stream.prepare_unseen_block(batch, node=node, bundle=bundle)
                if cur in TRIGGERS[self.tier]:
                    self.trigger(node, bundle)
                plans = self.plan_block(batch, cur, prepared)
                ids = [x["case_id"] for x in batch]
                path = self.out / "pre_reveal" / f"{cur}_{end}.jsonl"
                receipt = seal(path, plans, ids)
                receipt.update({"t0": cur, "t1": end, "pairs": sum(len(x["pairs"]) for x in plans),
                                "core": digest(sorted(prepared["core_node_codes"]))})
                self.blocks.append(receipt)
                engine.atomic_write_json(self.out / "barriers.json", self.blocks)
                self.reveal(reveal_labels(batch, "train"), prepared, plans, cur)
                cur = end
            self.state.flush_pool()
            self.sync()
            print(self.flow, "train", cur, "cards", len(self.state.cards),
                  "gates", dict(Counter(r.status for r in self.revisions.values())), flush=True)
        sums = self.stream.prequential_sums
        metrics = {"n_oos": int(sums["n"]), **{k: sums[j] / sums["n"] * 100 for k, j in
                    (("nc_f1@15", "nc_f1"), ("f1@15", "f1"), ("p@5", "p5"))}}
        if expected != metrics:
            raise ValueError(f"{self.flow}: training replay differs from immutable lock: {metrics}")
        self.save_revisions()
        active = {c.uid for c in self.state.cards}
        counts = Counter(r.status for r in self.revisions.values())
        return {"stream": self.flow, "n": cur, "n0": steps[0], "blocks": len(self.blocks),
                "oos_identical_to_lock": True, "oos": metrics, "alerts": self.triggers,
                "alert_count": sum(len(t["selected"]) for t in self.triggers),
                "total_eligible_events": sum(t["eligible"] for t in self.triggers),
                "proposals": len(self.revisions), "gates": {k: counts[k] for k in ("accepted", "rejected", "pending")},
                "pairs": sum(len(r.history) for r in self.revisions.values()),
                "accepted_active": sum(r.status == "accepted" and u in active for u, r in self.revisions.items()),
                "cards": len(active), "cache": self.sub.audit_summary(),
                "train_seconds": round(time.monotonic()-self.started, 2)}

    def predict(self, inputs, summary):
        if any(row["split"] != "val" or "herbs" in row or "syndrome" in row or "treatment" in row
               for row in inputs):
            raise ValueError("Only blinded validation inputs")
        node, bundle = self.context([x["text"] for x in inputs])
        self.ensure(range(len(self.state.cards)), node, bundle)
        active = [self.deployed(i) for i in range(len(self.state.cards))]
        engine.atomic_write_json(self.out / "deployed.json", active)
        summary["induced"] = len(self.cards)
        summary["cards_ok"] = len(active)
        route = route_and_predict_v3(node, self.state.cards, self.stream.ledger, self.cfg,
                                     bundle=bundle, residual_adapter=self.stream.residual_adapter)
        jobs = []
        for j, row in enumerate(inputs):
            selected = [active[i] for i in route["indices"][j]]
            job = self.reader(row, selected, route["weights"][j], f"{self.tier}_reader", len(self.cases))
            jobs.append((row, selected, job))
        rows = []
        for row, selected, job in jobs:
            rows.append({"case_id": row["case_id"], "method": ARM, **job.result(),
                         "card_uids": [c["uid"] for c in selected],
                         "card_hashes": [digest(c) for c in selected],
                         "versions": [[c["version"], c["edit"]] for c in selected]})
        summary["predictions"] = seal(self.out / "predictions.jsonl", rows, [x["case_id"] for x in inputs])
        summary["seconds"] = round(time.monotonic()-self.started, 2)
        engine.atomic_write_json(self.out / "summary.json", summary)
        return summary



