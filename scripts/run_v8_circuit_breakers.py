from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
import numpy as np
from sklearn.metrics import f1_score

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

from tcmskill.evo_v7.medcalc import grade_medcalc_prediction, safe_exec_python
from tcmskill.evo_v8 import (
    SameNCaseRAG,
    StreamCase,
    decode_tcmsd_factors,
    format_tcmsd_emr_untruncated,
    load_ledgar_benchmark,
    load_medcalc_benchmark,
    load_tcmsd_benchmark,
)
from tcmskill.evo_v8.benchmarks import (
    ZHU_WENFENG_LOC_RULES,
    ZHU_WENFENG_NAT_RULES,
    tcm_factor_skill_id,
)


class TransportError(RuntimeError):
    """Raised when an HTTP/network error persists after retries (MUST NEVER be scored as 0.0)."""


class DashScopeCachedClient:
    """Thread-safe SQLite-cached OpenAI-compatible JSON client (supports enable_thinking=False)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        cache_path: Path,
        enable_thinking: bool = False,
        timeout_s: int = 60,
        max_retries: int = 10,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.enable_thinking = bool(enable_thinking)
        self.timeout_s = int(timeout_s)
        self.max_retries = int(max_retries)
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.cache_path), check_same_thread=False, timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, content TEXT, usage_json TEXT, finish_reason TEXT)"
        )
        self._conn.commit()
        self._http = (
            httpx.Client(
                limits=httpx.Limits(max_connections=96, max_keepalive_connections=96),
                timeout=float(self.timeout_s),
            )
            if httpx is not None
            else None
        )
        self.stats = {"hits": 0, "misses": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def _cache_key(self, system: str, user_text: str, max_tokens: int, temperature: float, tag: str) -> str:
        blob = json.dumps(
            {
                "v": "v8_cb_1",
                "base_url": self.base_url,
                "model": self.model,
                "enable_thinking": self.enable_thinking,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "user": user_text,
                "tag": tag,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        raw = text.strip()
        if not raw:
            return None
        # Strip markdown fences if present
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
        if m:
            raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            # Try outermost brace span
            s = raw.find("{")
            e = raw.rfind("}")
            if s != -1 and e > s:
                try:
                    obj = json.loads(raw[s : e + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    return None
            return None

    def chat_json(
        self,
        system: str,
        payload: dict[str, Any],
        *,
        tag: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        user_text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        key = self._cache_key(system, user_text, max_tokens, temperature, tag)
        with self._lock:
            row = self._conn.execute("SELECT content, usage_json, finish_reason FROM cache WHERE k=?", (key,)).fetchone()
            if row is not None:
                self.stats["hits"] += 1
                parsed = self._extract_json(row[0] or "")
                return {"ok": parsed is not None, "data": parsed, "raw": row[0], "finish_reason": row[2], "cached": True}

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "enable_thinking": self.enable_thinking,
        }
        req_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        url = f"{self.base_url}/chat/completions"
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if self._http is not None:
                    hresp = self._http.post(url, content=req_bytes, headers=headers)
                    if hresp.status_code >= 400:
                        err_txt = hresp.text[:240]
                        last_err = TransportError(f"HTTP {hresp.status_code}: {err_txt}")
                        if hresp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                            ra = hresp.headers.get("retry-after")
                            base_s = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(25.0, (1.7**attempt) + 0.5)
                            time.sleep(base_s + (hash((key, attempt)) % 100) / 100.0)
                            continue
                        raise last_err
                    resp_obj = hresp.json()
                else:
                    req = urllib.request.Request(url, data=req_bytes, headers=headers)
                    with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                        resp_obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                choice = resp_obj["choices"][0]
                content = str(choice["message"].get("content") or "")
                finish_reason = str(choice.get("finish_reason") or "")
                usage = resp_obj.get("usage") or {}
                if finish_reason == "length" and attempt < self.max_retries:
                    # Retry once with doubled max_tokens to avoid silent output truncation
                    max_tokens = min(4096, max_tokens * 2)
                    body["max_tokens"] = max_tokens
                    req_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
                    continue
                with self._lock:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO cache (k, content, usage_json, finish_reason) VALUES (?, ?, ?, ?)",
                        (key, content, json.dumps(usage), finish_reason),
                    )
                    self._conn.commit()
                    self.stats["misses"] += 1
                    self.stats["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
                    self.stats["completion_tokens"] += int(usage.get("completion_tokens", 0))
                parsed = self._extract_json(content)
                return {"ok": parsed is not None, "data": parsed, "raw": content, "finish_reason": finish_reason, "cached": False}
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")[:240]
                last_err = TransportError(f"HTTP {exc.code}: {err_txt}")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(20.0, (2.0**attempt) + 0.5))
                    continue
                raise last_err from exc
            except TransportError:
                raise
            except Exception as exc:
                last_err = TransportError(str(exc))
                if attempt < self.max_retries:
                    time.sleep(min(15.0, (1.8**attempt) + 0.3))
                    continue
                raise last_err from exc
        raise last_err or TransportError("Unknown transport failure")


# =============================================================================
# CB1: MedCalc-55 Untruncated Full-Note Headroom Audit (N=220: 4/calc across 55 calcs)
# =============================================================================

MEDCALC_POT_SYS = (
    "You are a clinical calculation assistant. Read the ENTIRE patient_note (untruncated), "
    "the question, and the official_reference_doc carefully. "
    "Write clean, self-contained Python code using ONLY standard library `math` and `datetime` that assigns "
    "the exact final numeric (or date string if date asked) answer to a variable named `answer`. "
    "Do NOT import external packages. Output strictly JSON: "
    '{"extracted_values": {"var": "val_and_unit"}, "code": "answer = ..."}'
)

MEDCALC_ORACLE_POT_SYS = (
    "You are a clinical calculation assistant. You are given exact gold relevant_entities already extracted "
    "from the patient note, along with the question and official_reference_doc. "
    "Write clean Python code using ONLY `math` and `datetime` that assigns the final answer to `answer`. "
    'Output strictly JSON: {"code": "answer = ..."}'
)


def run_cb1_medcalc(client: DashScopeCachedClient, out_dir: Path, *, workers: int = 8) -> dict[str, Any]:
    print("\n================ CB1: MedCalc-55 UNTRUNCATED HEADROOM GATE ================", flush=True)
    bm = load_medcalc_benchmark(seed=42)
    docs_path = Path("runs/p1_medcalc_55calc_audit/official_docs_55.json")
    official_docs: dict[str, str] = json.loads(docs_path.read_text(encoding="utf-8"))

    # Sample 4 Note-ID-disjoint cases per calculator across ALL 55 calculators (N=220)
    by_calc: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bm["rows"]:
        by_calc[r["Calculator Name"]].append(r)

    rng = np.random.default_rng(42)
    eval_rows: list[dict[str, Any]] = []
    for cn in sorted(by_calc.keys()):
        rs = by_calc[cn]
        by_nid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in rs:
            by_nid[str(r["Note ID"])].append(r)
        nids = sorted(by_nid.keys())
        perm = rng.permutation(len(nids))
        picked = [by_nid[nids[int(i)]][0] for i in perm[: min(4, len(nids))]]
        eval_rows.extend(picked)

    max_len = max(len(str(r["Patient Note"])) for r in eval_rows)
    gt2600 = sum(len(str(r["Patient Note"])) > 2600 for r in eval_rows)
    print(f"Sampled N={len(eval_rows)} across 55 calcs | max_note_chars={max_len} (ZERO truncation!) | >2600={gt2600}", flush=True)

    def _eval_one(r: dict[str, Any]) -> dict[str, Any]:
        cn = r["Calculator Name"]
        full_note = str(r["Patient Note"])
        doc = official_docs.get(cn, "")

        # Arm 1: Official Doc + PoT (100% FULL untruncated Patient Note!)
        p1 = {"calculator_name": cn, "question": r["Question"], "official_reference_doc": doc, "patient_note": full_note}
        resp1 = client.chat_json(MEDCALC_POT_SYS, p1, tag=f"cb1_docpot:{r['Row Number']}", max_tokens=1024)
        code1 = str((resp1["data"] or {}).get("code") or "") if resp1["ok"] else ""
        pred1, st1 = safe_exec_python(code1)
        ok1 = grade_medcalc_prediction(pred1, r)

        # Arm 2: Oracle Entities + Official Doc + PoT
        p2 = {
            "calculator_name": cn,
            "question": r["Question"],
            "official_reference_doc": doc,
            "relevant_entities": r["Relevant Entities"],
        }
        resp2 = client.chat_json(MEDCALC_ORACLE_POT_SYS, p2, tag=f"cb1_oracle:{r['Row Number']}", max_tokens=1024)
        code2 = str((resp2["data"] or {}).get("code") or "") if resp2["ok"] else ""
        pred2, st2 = safe_exec_python(code2)
        ok2 = grade_medcalc_prediction(pred2, r)

        return {
            "row_id": str(r["Row Number"]),
            "calc": cn,
            "note_type": r["Note Type"],
            "note_len": len(full_note),
            "gt": r["Ground Truth Answer"],
            "doc_pot_ok": int(ok1),
            "doc_pot_pred": pred1,
            "doc_pot_status": st1,
            "oracle_ok": int(ok2),
            "oracle_pred": pred2,
            "oracle_status": st2,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_eval_one, eval_rows))

    summary: dict[str, Any] = {"n_total": len(results), "max_note_chars": max_len, "by_note_type": {}}
    for grp, sub in [
        ("ALL", results),
        ("Extracted_RealPMC", [x for x in results if x["note_type"] == "Extracted"]),
        ("Synthetic", [x for x in results if x["note_type"] == "Synthetic"]),
        ("Template", [x for x in results if x["note_type"] == "Template"]),
        ("Long_gt2600", [x for x in results if x["note_len"] > 2600]),
        ("Short_le2600", [x for x in results if x["note_len"] <= 2600]),
    ]:
        if not sub:
            continue
        doc_acc = float(np.mean([x["doc_pot_ok"] for x in sub]))
        ora_acc = float(np.mean([x["oracle_ok"] for x in sub]))
        summary["by_note_type"][grp] = {
            "n": len(sub),
            "official_doc_pot": round(doc_acc * 100, 2),
            "oracle_entities_pot": round(ora_acc * 100, 2),
            "headroom_pp": round((ora_acc - doc_acc) * 100, 2),
        }
        print(
            f"  [{grp:18s} n={len(sub):3d}] OffDoc+PoT={doc_acc*100:5.1f}% | Oracle+PoT={ora_acc*100:5.1f}% | Gap={(ora_acc-doc_acc)*100:+5.1f}pp",
            flush=True,
        )

    pmc = summary["by_note_type"]["Extracted_RealPMC"]
    keep_medcalc = (pmc["official_doc_pot"] < 85.0) and (pmc["headroom_pp"] >= 10.0)
    summary["decision"] = "KEEP_MEDCALC_MAIN" if keep_medcalc else "DEMOTE_MEDCALC_SWITCH_TO_TREC_CT"
    print(f"  >>> CB1 PRE-REGISTERED VERDICT: {summary['decision']} (RealPMC OffDoc+PoT={pmc['official_doc_pot']}%, Gap={pmc['headroom_pp']}pp)", flush=True)
    (out_dir / "cb1_medcalc_untruncated.json").write_text(
        json.dumps({"summary": summary, "rows": results}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


# =============================================================================
# CB2: TCM-SD Untruncated Full-EMR Factorized_NoEvo vs All-148 vs Case-RAG (N=200)
# =============================================================================

TCM_ALL148_SYS = (
    "你是一名资深的现代中医内科住院医师。请完整阅读现代中医住院病历（未截断），对照给定的全部 148 个标准证候权威定义，"
    "给出最准确的 1 个主证候和前 3 个候选证候（必须严格从给定的 148 个标准证候名中逐字选取）。"
    '严格输出 JSON：{"primary_syndrome": "...", "top3_syndromes": ["...", "...", "..."]}'
)

TCM_FACTOR_EXTRACT_SYS = (
    "你是一名精通国标 GB/T 16751.2 与朱文锋《证素辨证学》的资深中医医师。"
    "请完整阅读住院病历（未截断），逐条核对给定原子证素技能规范（Skill SOP），"
    "只选出病历中有明确临床依据支持的核心活跃证素（切忌过度发散，通常病位 0-2 个、病性 1-3 个）。"
    '严格输出 JSON：{"active_factors": [{"factor": "证素名", "evidence": "病历原文依据"}]}'
)

TCM_CASERAG_SYS = (
    "你是一名资深中医住院医师。请完整阅读当前病历（未截断），参考检索到的历史相似住院病例与全部 148 个标准证候名列表，"
    "给出最准确的 1 个主证候和前 3 个候选证候（必须从 148 个标准证候名中逐字选取）。"
    '严格输出 JSON：{"primary_syndrome": "...", "top3_syndromes": ["...", "...", "..."]}'
)


def _norm_syn_match(pred: str, vocab: list[str]) -> str:
    p = pred.strip().replace(" ", "")
    if p in vocab:
        return p
    if not p.endswith("证") and (p + "证") in vocab:
        return p + "证"
    for v in vocab:
        if v == p or v.rstrip("证") == p.rstrip("证"):
            return v
    return p


def run_cb2_tcmsd(client: DashScopeCachedClient, out_dir: Path, *, workers: int = 8) -> dict[str, Any]:
    print("\n================ CB2: TCM-SD UNTRUNCATED FACTORIZED vs ALL-148 GATE ================", flush=True)
    bm = load_tcmsd_benchmark(seed=42)
    vocab: list[str] = bm["vocab"]
    kb = bm["kb_by_name"]
    syn_factors: dict[str, set[str]] = bm["syn_factors"]
    train_seen_set = set(bm["train_seen_syns"])
    dev_unseen_list = bm["dev_unseen_syns"]  # 25 strictly disjoint dev_unseen syndromes!
    dev_unseen_set = set(dev_unseen_list)

    # Eval set: 100 Seen (random from train_seen in dev) + 100 Unseen (4/syn across all 25 dev_unseen!)
    rng = np.random.default_rng(42)
    dv_seen_pool = [r for r in bm["dev_all"] if r["norm_syndrome"] in train_seen_set]
    by_us: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in bm["dev_all"]:
        if r["norm_syndrome"] in dev_unseen_set:
            by_us[r["norm_syndrome"]].append(r)

    eval_unseen = [r for s in dev_unseen_list for r in by_us[s][:4]]
    s_idx = rng.choice(len(dv_seen_pool), size=100, replace=False)
    eval_seen = [dv_seen_pool[int(i)] for i in s_idx]
    eval_cases = [(True, r) for r in eval_seen] + [(False, r) for r in eval_unseen]

    # Build ZERO-TRUNCATION full 148-definition block
    all148_full = "\n".join(
        f"{s}：{str(kb[s].get('Definition') or '').strip()}｜典型表现：{str(kb[s].get('Typical_performance') or '').strip()}"
        for s in vocab
    )
    # Modular seed Skill SOP groups (15 Location + 22 Nature — ZERO evolved rules!)
    lib = bm["spec"].seed_library
    loc_sops = [lib.skills[tcm_factor_skill_id(k)].render_prompt_dict() for k, _ in ZHU_WENFENG_LOC_RULES]
    nat_sops = [lib.skills[tcm_factor_skill_id(k)].render_prompt_dict() for k, _ in ZHU_WENFENG_NAT_RULES]
    loc_valid = {k for k, _ in ZHU_WENFENG_LOC_RULES}
    nat_valid = {k for k, _ in ZHU_WENFENG_NAT_RULES}

    # Build Same-N Case-RAG (N=500 from train_seen ONLY!)
    tr_seen_all = [r for r in bm["train_all"] if r["norm_syndrome"] in train_seen_set]
    tr_perm = rng.permutation(len(tr_seen_all))[:500]
    rag = SameNCaseRAG(analyzer="char", ngram_range=(1, 2), max_features=30000)
    for pos, idx in enumerate(tr_perm):
        rec = tr_seen_all[int(idx)]
        rag.add_revealed(
            StreamCase(
                case_id=f"tr_{pos}_{rec['user_id']}",
                cluster_id=str(rec["user_id"]),
                text=format_tcmsd_emr_untruncated(rec),
                gold_output=rec["norm_syndrome"],
                gold_atoms={},
            )
        )

    print(
        f"TCM-SD CB2: N={len(eval_cases)} (100 Seen + {len(eval_unseen)} Unseen across 25 dev_unseen syns) | "
        f"All-148 full block={len(all148_full)} chars (ZERO truncation!)",
        flush=True,
    )

    def _eval_one(indexed_item: tuple[int, tuple[bool, dict[str, Any]]]) -> dict[str, Any]:
        eval_i, (is_seen, rec) = indexed_item
        uid = str(rec["user_id"])
        cid = f"dv_{eval_i:03d}_{uid}"
        gold = rec["norm_syndrome"]
        gold_f = syn_factors[gold]
        emr = format_tcmsd_emr_untruncated(rec)

        # Arm 1: All-148 Full Context (ZERO truncation!)
        r1 = client.chat_json(
            TCM_ALL148_SYS,
            {"emr": emr, "all_148_official_definitions": all148_full},
            tag=f"cb2_all148:{cid}",
            max_tokens=256,
        )
        d1 = r1["data"] or {}
        p1 = _norm_syn_match(str(d1.get("primary_syndrome") or ""), vocab)
        t3_1 = [_norm_syn_match(str(x), vocab) for x in (d1.get("top3_syndromes") or [])[:3]]
        if p1 and p1 not in t3_1:
            t3_1 = [p1, *t3_1[:2]]

        # Arm 2: Factorized_NoEvo (Modular 15 Loc SOPs + 22 Nat SOPs -> Symbolic GZSL 148-class Decoder!)
        rloc = client.chat_json(
            TCM_FACTOR_EXTRACT_SYS,
            {"emr": emr, "factor_group": "病位证素(Location)", "skill_sops": loc_sops},
            tag=f"cb2_fac_loc:{cid}",
            max_tokens=512,
        )
        rnat = client.chat_json(
            TCM_FACTOR_EXTRACT_SYS,
            {"emr": emr, "factor_group": "病性证素(Nature)", "skill_sops": nat_sops},
            tag=f"cb2_fac_nat:{cid}",
            max_tokens=512,
        )
        pred_loc = {
            str(x.get("factor") or "").strip()
            for x in ((rloc["data"] or {}).get("active_factors") or [])
            if isinstance(x, dict) and str(x.get("factor") or "").strip() in loc_valid
        }
        pred_nat = {
            str(x.get("factor") or "").strip()
            for x in ((rnat["data"] or {}).get("active_factors") or [])
            if isinstance(x, dict) and str(x.get("factor") or "").strip() in nat_valid
        }
        pred_f = pred_loc | pred_nat
        ranked = decode_tcmsd_factors(pred_f, syn_factors)
        p2 = ranked[0][0] if ranked else ""
        t3_2 = [s for s, _ in ranked[:3]]
        inter = len(pred_f & gold_f)
        fac_f1 = (2.0 * inter / (len(pred_f) + len(gold_f))) if (pred_f or gold_f) else 0.0

        # Arm 3: Same-N Case-RAG (N=500 train_seen, untruncated, patient-cluster isolated!)
        nbrs = rag.retrieve(emr, k=5, exclude_case_id=cid, exclude_cluster_id=uid)
        r3 = client.chat_json(
            TCM_CASERAG_SYS,
            {
                "emr": emr,
                "similar_cases": [{"sim": round(sc, 3), "syndrome": c.gold_output, "emr": c.text} for c, sc in nbrs],
                "valid_148_syndromes": vocab,
            },
            tag=f"cb2_rag500:{cid}",
            max_tokens=256,
        )
        d3 = r3["data"] or {}
        p3 = _norm_syn_match(str(d3.get("primary_syndrome") or ""), vocab)
        t3_3 = [_norm_syn_match(str(x), vocab) for x in (d3.get("top3_syndromes") or [])[:3]]
        if p3 and p3 not in t3_3:
            t3_3 = [p3, *t3_3[:2]]

        return {
            "cid": cid,
            "uid": uid,
            "is_seen": is_seen,
            "gold": gold,
            "gold_factors": sorted(gold_f),
            "pred_factors": sorted(pred_f),
            "fac_f1": fac_f1,
            "all148_h1": int(p1 == gold),
            "all148_h3": int(gold in t3_1),
            "fac_h1": int(p2 == gold),
            "fac_h3": int(gold in t3_2),
            "rag500_h1": int(p3 == gold),
            "rag500_h3": int(gold in t3_3),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_eval_one, list(enumerate(eval_cases))))

    def _agg(arm_prefix: str) -> dict[str, float]:
        s_sub = [x for x in rows if x["is_seen"]]
        u_sub = [x for x in rows if not x["is_seen"]]
        s1 = float(np.mean([x[f"{arm_prefix}_h1"] for x in s_sub]))
        u1 = float(np.mean([x[f"{arm_prefix}_h1"] for x in u_sub]))
        s3 = float(np.mean([x[f"{arm_prefix}_h3"] for x in s_sub]))
        u3 = float(np.mean([x[f"{arm_prefix}_h3"] for x in u_sub]))
        h = (2.0 * s1 * u1 / (s1 + u1)) if (s1 + u1) > 0 else 0.0
        return {
            "seen_at1": round(s1 * 100, 2),
            "unseen_at1": round(u1 * 100, 2),
            "gzsl_H": round(h * 100, 2),
            "seen_at3": round(s3 * 100, 2),
            "unseen_at3": round(u3 * 100, 2),
        }

    res = {
        "n_seen": sum(x["is_seen"] for x in rows),
        "n_unseen": sum(not x["is_seen"] for x in rows),
        "all148_untruncated": _agg("all148"),
        "factorized_noevo_seed": {
            **_agg("fac"),
            "seen_factor_f1": round(float(np.mean([x["fac_f1"] for x in rows if x["is_seen"]])) * 100, 2),
            "unseen_factor_f1": round(float(np.mean([x["fac_f1"] for x in rows if not x["is_seen"]])) * 100, 2),
        },
        "case_rag_n500": _agg("rag500"),
    }
    diff_u = round(res["factorized_noevo_seed"]["unseen_at1"] - res["all148_untruncated"]["unseen_at1"], 2)
    res["delta_unseen_fac_minus_all148_pp"] = diff_u
    res["decision"] = "PASS_5PP_GATE" if diff_u >= 5.0 else "AUDIT_FACTOR_EXTRACTION_BEFORE_EVO"
    for k in ("all148_untruncated", "factorized_noevo_seed", "case_rag_n500"):
        m = res[k]
        print(
            f"  [{k:22s}] Seen@1={m['seen_at1']:5.1f}% (@3={m['seen_at3']:5.1f}%) | "
            f"Unseen@1={m['unseen_at1']:5.1f}% (@3={m['unseen_at3']:5.1f}%) | GZSL H={m['gzsl_H']:5.1f}%",
            flush=True,
        )
    print(
        f"  Factorized_NoEvo Atomic Factor F1: Seen={res['factorized_noevo_seed']['seen_factor_f1']}% | "
        f"Unseen={res['factorized_noevo_seed']['unseen_factor_f1']}%",
        flush=True,
    )
    print(f"  >>> CB2 PRE-REGISTERED VERDICT: {res['decision']} (Unseen Δ = {diff_u:+.2f}pp)", flush=True)
    (out_dir / "cb2_tcmsd_untruncated.json").write_text(
        json.dumps({"summary": res, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return res


# =============================================================================
# CB3: LEDGAR (100 SEC Classes) Low-N Seed-only vs Case-RAG (Full & Hard No-Label-Cue)
# =============================================================================

LEDGAR_ROUTER_SYS = (
    "You are a corporate contract law specialist. Read the ENTIRE contract clause (untruncated) and select "
    "the top 10 most plausible SEC provision categories from the exact 100-category list provided. "
    'Output strictly JSON: {"top10_categories": ["...", ...]}'
)

LEDGAR_SKILL_EVAL_SYS = (
    "You are a corporate contract law specialist. Read the ENTIRE contract clause (untruncated) and evaluate "
    "ONLY the routed Skill SOP cards provided below to choose the single exact primary SEC provision category. "
    'Output strictly JSON: {"predicted_category": "...", "reason": "1 concise sentence"}'
)

LEDGAR_RAG_SYS = (
    "You are a corporate contract law specialist. Read the ENTIRE contract clause (untruncated), review the "
    "retrieved similar labeled clauses, and pick the single exact SEC provision category from valid_100_categories. "
    'Output strictly JSON: {"predicted_category": "..."}'
)


def _match_ledgar_label(pred: str, names: list[str]) -> str:
    p = pred.strip()
    if p in names:
        return p
    pl = p.lower()
    for n in names:
        if n.lower() == pl:
            return n
    return p


def run_cb3_ledgar(client: DashScopeCachedClient, out_dir: Path, *, workers: int = 8) -> dict[str, Any]:
    print("\n================ CB3: LEDGAR (100 CLASSES) FULL vs HARD NO-LABEL-CUE GATE ================", flush=True)
    bm = load_ledgar_benchmark()
    names: list[str] = bm["label_names"]
    name_to_sid = {sop.routing_key.canonical_name: sid for sid, sop in bm["spec"].seed_library.skills.items()}
    lib = bm["spec"].seed_library

    rng = np.random.default_rng(42)
    val_rows = bm["val_rows"]
    hard_idxs = bm["hard_val_indices"]
    full_sample_idx = rng.choice(len(val_rows), size=100, replace=False).tolist()
    hard_sample_idx = rng.choice(hard_idxs, size=100, replace=False).tolist()

    # Deduplicate while tracking both strata memberships
    eval_map: dict[int, dict[str, Any]] = {}
    for idx in full_sample_idx:
        eval_map[int(idx)] = {"val_idx": int(idx), "in_full": True, "in_hard": False, "row": val_rows[int(idx)]}
    for idx in hard_sample_idx:
        if int(idx) in eval_map:
            eval_map[int(idx)]["in_hard"] = True
        else:
            eval_map[int(idx)] = {"val_idx": int(idx), "in_full": False, "in_hard": True, "row": val_rows[int(idx)]}
    eval_items = [eval_map[k] for k in sorted(eval_map.keys())]

    # Build Same-N Case-RAG indices at N=200 and N=500 (same stream prefix seed=42!)
    tr_rows = bm["train_rows"]
    tr_perm = rng.permutation(len(tr_rows))
    rag200 = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
    rag500 = SameNCaseRAG(analyzer="word", ngram_range=(1, 2), max_features=30000)
    for pos, idx in enumerate(tr_perm[:500]):
        r = tr_rows[int(idx)]
        sc = StreamCase(
            case_id=f"tr_{idx}",
            cluster_id=f"tr_{idx}",
            text=str(r["text"]),
            gold_output=names[int(r["label"])],
            gold_atoms={},
        )
        if pos < 200:
            rag200.add_revealed(sc)
        rag500.add_revealed(sc)

    print(
        f"LEDGAR CB3: unique eval clauses={len(eval_items)} (100 Full + 100 Hard No-Label-Cue, ZERO truncation!)",
        flush=True,
    )

    def _eval_one(item: dict[str, Any]) -> dict[str, Any]:
        vid = item["val_idx"]
        r = item["row"]
        clause = str(r["text"])
        gold = r["label_name"]

        # Arm 1: Seed-only Modular Routed Skills (Step 1 Frozen-Key Router -> Step 2 Top-10 SOP Evaluator)
        rr = client.chat_json(
            LEDGAR_ROUTER_SYS,
            {"clause": clause, "all_100_categories": names},
            tag=f"cb3_route:{vid}",
            max_tokens=256,
        )
        raw_cands = ((rr["data"] or {}).get("top10_categories") or [])[:10]
        routed_names = [_match_ledgar_label(str(x), names) for x in raw_cands]
        routed_sids = [name_to_sid[n] for n in routed_names if n in name_to_sid]
        if not routed_sids:
            routed_sids = sorted(lib.skills.keys())[:10]
        router_hit10 = int(gold in [lib.skills[sid].routing_key.canonical_name for sid in routed_sids])

        sops_ctx = lib.render_routed_context(routed_sids, include_evolved=False, include_overrides=False)
        rs = client.chat_json(
            LEDGAR_SKILL_EVAL_SYS,
            {"clause": clause, "routed_skill_sops": sops_ctx},
            tag=f"cb3_seed:{vid}",
            max_tokens=256,
        )
        p_seed = _match_ledgar_label(str((rs["data"] or {}).get("predicted_category") or ""), names)

        # Arm 2: Case-RAG N=200
        n200 = rag200.retrieve(clause, k=5)
        r2 = client.chat_json(
            LEDGAR_RAG_SYS,
            {
                "clause": clause,
                "similar_clauses": [{"sim": round(sc, 3), "category": c.gold_output, "clause": c.text} for c, sc in n200],
                "valid_100_categories": names,
            },
            tag=f"cb3_rag200:{vid}",
            max_tokens=192,
        )
        p_r200 = _match_ledgar_label(str((r2["data"] or {}).get("predicted_category") or ""), names)

        # Arm 3: Case-RAG N=500
        n500 = rag500.retrieve(clause, k=5)
        r5 = client.chat_json(
            LEDGAR_RAG_SYS,
            {
                "clause": clause,
                "similar_clauses": [{"sim": round(sc, 3), "category": c.gold_output, "clause": c.text} for c, sc in n500],
                "valid_100_categories": names,
            },
            tag=f"cb3_rag500:{vid}",
            max_tokens=192,
        )
        p_r500 = _match_ledgar_label(str((r5["data"] or {}).get("predicted_category") or ""), names)

        return {
            "val_idx": vid,
            "in_full": item["in_full"],
            "in_hard": item["in_hard"],
            "is_hard_no_label_cue": bool(r["is_hard_no_label_cue"]),
            "gold": gold,
            "router_hit10": router_hit10,
            "pred_seed": p_seed,
            "pred_rag200": p_r200,
            "pred_rag500": p_r500,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_eval_one, eval_items))

    def _score_subset(sub: list[dict[str, Any]], key: str) -> dict[str, float]:
        golds = [x["gold"] for x in sub]
        preds = [x[key] for x in sub]
        acc = float(np.mean([p == g for p, g in zip(preds, golds)]))
        # Macro-F1 over gold classes present in this evaluation stratum
        active_labels = sorted(set(golds))
        mf1 = float(f1_score(golds, preds, labels=active_labels, average="macro", zero_division=0))
        return {"acc": round(acc * 100, 2), "macro_f1": round(mf1 * 100, 2)}

    full_sub = [x for x in rows if x["in_full"]]
    hard_sub = [x for x in rows if x["in_hard"]]
    res = {
        "n_full": len(full_sub),
        "n_hard": len(hard_sub),
        "router_recall10_full": round(float(np.mean([x["router_hit10"] for x in full_sub])) * 100, 2),
        "router_recall10_hard": round(float(np.mean([x["router_hit10"] for x in hard_sub])) * 100, 2),
        "full": {
            "seed_only_modular": _score_subset(full_sub, "pred_seed"),
            "case_rag_n200": _score_subset(full_sub, "pred_rag200"),
            "case_rag_n500": _score_subset(full_sub, "pred_rag500"),
        },
        "hard_no_label_cue": {
            "seed_only_modular": _score_subset(hard_sub, "pred_seed"),
            "case_rag_n200": _score_subset(hard_sub, "pred_rag200"),
            "case_rag_n500": _score_subset(hard_sub, "pred_rag500"),
        },
    }
    for stratum in ("full", "hard_no_label_cue"):
        print(f"  [{stratum}]", flush=True)
        for arm in ("seed_only_modular", "case_rag_n200", "case_rag_n500"):
            m = res[stratum][arm]
            print(f"    {arm:20s}: Acc={m['acc']:5.1f}% | Macro-F1={m['macro_f1']:5.1f}%", flush=True)
    print(
        f"  Frozen-Key Router Recall@10: Full={res['router_recall10_full']}% | Hard={res['router_recall10_hard']}%",
        flush=True,
    )
    (out_dir / "cb3_ledgar_gate.json").write_text(
        json.dumps({"summary": res, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v8 pre-registered low-budget circuit-breaker validations.")
    ap.add_argument("--only", choices=["all", "cb1", "cb2", "cb3"], default="all")
    ap.add_argument("--base_url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash")
    ap.add_argument("--api_key_env", default="BAILIAN_API_KEY")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("runs/v8_circuit_breakers"))
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key in env var {args.api_key_env}")

    args.out.mkdir(parents=True, exist_ok=True)
    client = DashScopeCachedClient(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        cache_path=args.out / f"llm_cache_{args.model}.sqlite",
        enable_thinking=False,
    )

    out_summary: dict[str, Any] = {"model": args.model, "enable_thinking": False}
    if args.only in ("all", "cb1"):
        out_summary["cb1_medcalc"] = run_cb1_medcalc(client, args.out, workers=args.workers)
    if args.only in ("all", "cb2"):
        out_summary["cb2_tcmsd"] = run_cb2_tcmsd(client, args.out, workers=args.workers)
    if args.only in ("all", "cb3"):
        out_summary["cb3_ledgar"] = run_cb3_ledgar(client, args.out, workers=args.workers)
    out_summary["client_stats"] = dict(client.stats)
    (args.out / f"summary_{args.only}.json").write_text(
        json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== DONE | Client Usage Stats ===", client.stats, flush=True)


if __name__ == "__main__":
    main()
