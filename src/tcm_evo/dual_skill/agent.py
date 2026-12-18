from __future__ import annotations

import copy
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..data.dataset import _check_ids, text_key
from ..eval.metrics import category_f1, f1, f1_at_k, ndcg, precision_at_k, recall_at_k
from . import prompts
from .io_utils import digest, dir_lock as _dir_lock, read_json, save_json
from .memory import DualSkillMemory
from .schema import DeliberativeOutput, SkillAuditTrace


def install_mock_handlers(llm) -> None:
    """Attach deterministic offline handlers onto MockLLM at runtime (never modifies mock.py)."""
    if not hasattr(llm, "calls"):
        return

    def _h_deliberate(data, key):
        avail = data.get("vocabulary") or ["甘草", "杏仁", "茯苓", "半夏", "陈皮", "人参", "桔梗", "麻黄", "黄芩", "桑白皮", "麦冬", "五味子"]
        seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
        roles = ["君", "君", "臣", "臣", "臣", "佐", "佐", "佐", "使", "使"]
        prim = []
        used = set()
        for i in range(min(10, len(avail))):
            h = avail[(seed + i * 7) % len(avail)]
            if h not in used:
                used.add(h)
                prim.append({"herb": h, "role": roles[len(prim) % len(roles)]})
        alt = [h for h in avail if h not in used][:4]
        txt = data.get("case_text", "")
        reg = "现代药典" if ("用于" in txt or "支气管炎" in txt) else "历代古方"
        return {
            "register": reg,
            "population": "小儿" if "小儿" in txt else "通用",
            "pathogenesis_tags": ["痰热", "肺失宣降"] if "热" in txt else ["风寒", "肺气不宣"],
            "syndrome": "痰热壅肺证" if "热" in txt else "风寒袭肺证",
            "principle": "清肺化痰" if "热" in txt else "宣肺散寒",
            "formula": "麻杏石甘汤" if "热" in txt else "三拗汤",
            "primary_herbs": prim,
            "alt_syndrome": "肺气虚证",
            "alt_herbs": alt,
            "reasoning": "离线确定性模拟辨证输出。",
        }

    def _h_reflect_evolve(data, key):
        hard = data.get("hard_cases") or []
        ev = [h["cid"] for h in hard[:2] if h.get("cid")]
        subs = data.get("chronic_false_positive_substitutions") or []
        ops = []
        if subs:
            s0 = subs[0]
            rep = s0["better_alternatives"][0]["herb"]
            ops.append({
                "op": "add",
                "category": "substitution",
                "text": f"在{s0['register']}病案中审慎核对{s0['low_precision_herb']}，若证候相符优先考虑{rep}。",
                "evidence_cids": ev,
            })
        else:
            ops.append({
                "op": "add",
                "category": "differentiation",
                "text": "辨清古方与现代药典文风及寒热虚实，君臣核心药居前，佐使调和药亦勿遗漏。",
                "evidence_cids": ev,
            })
        return {"playbook_ops": ops, "new_syndrome_skills": [], "new_cues": []}

    def _h_baseline_prescribe(data, key):
        avail = data.get("vocabulary") or ["甘草", "杏仁", "茯苓", "半夏", "陈皮", "人参", "桔梗", "麻黄"]
        seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
        herbs = [avail[(seed + i * 5) % len(avail)] for i in range(min(8, len(avail)))]
        return {
            "syndrome": "模拟证候",
            "principle": "辨证施治",
            "formula": "模拟底方",
            "herbs": list(dict.fromkeys(herbs)),
            "reasoning": "离线模拟基线处方。",
        }

    def _h_dc_update(data, key):
        prev = data.get("current_cheatsheet", "")
        return {"cheatsheet": (prev + "\n- 辨寒热虚实，精炼前五君臣骨干药。").strip()[:1600]}

    def _h_ace_curate(data, key):
        return {"ops": [{"op": "add", "id": "", "text": "辨别古今文风，优先切合主症核心君臣药。"}]}

    def _h_rb_extract(data, key):
        return {
            "title": "辨证排位策略",
            "description": "咳喘兼症复杂时",
            "strategy": "先定寒热虚实主证，再按君臣佐使排布前五骨干药。",
        }

    def _h_reflexion(data, key):
        return {"reflection": "遇到古方咳喘应先辨虚实寒热，优先保留经典核心君臣药。"}

    def _h_expel_insight(data, key):
        return {"ops": [{"op": "ADD", "idx": 0, "text": "优先对齐主症寒热虚实与古今文风，精选前五核心药。"}]}

    def _h_deliberate_dual_lffy(data, key):
        base = _h_deliberate(data, key)
        consult = data.get("lffy_consultation")
        if isinstance(consult, dict):
            cards = consult.get("matched_formula_cards") or []
            adopted = [c["fid"] for c in cards[:2] if isinstance(c, dict) and c.get("fid")]
            cons_h = []
            for c in cards[:2]:
                if isinstance(c, dict):
                    cons_h.extend(c.get("jun_chen") or [])
            for h in (consult.get("empirical_jiajian") or []):
                if h not in cons_h:
                    cons_h.append(h)
            for item in base.get("primary_herbs", []):
                h = item.get("herb", "") if isinstance(item, dict) else str(item)
                if h and h not in cons_h:
                    cons_h.append(h)
            base["consultation_fit"] = "high" if adopted else "partial"
            base["adopted_cards"] = adopted
            base["consulted_herbs"] = cons_h[:8]
        else:
            base["consultation_fit"] = "mismatch"
            base["adopted_cards"] = []
            base["consulted_herbs"] = [x["herb"] for x in base.get("primary_herbs", [])[:6]]
        return base

    llm._h_deliberate = _h_deliberate
    llm._h_deliberate_dual_lffy = _h_deliberate_dual_lffy
    llm._h_reflect_evolve = _h_reflect_evolve
    llm._h_baseline_prescribe = _h_baseline_prescribe
    llm._h_dc_update = _h_dc_update
    llm._h_ace_curate = _h_ace_curate
    llm._h_rb_extract = _h_rb_extract
    llm._h_reflexion = _h_reflexion
    llm._h_expel_insight = _h_expel_insight


def parse_deliberative_output(response, kb, max_herbs: int = 16) -> DeliberativeOutput:
    if not response.ok or not isinstance(response.data, dict):
        return DeliberativeOutput(ok=False, error=response.error or "invalid_json")
    d = response.data
    raw_prim = d.get("primary_herbs")
    if raw_prim is None and isinstance(d.get("herbs"), list):
        raw_prim = [{"herb": h, "role": ""} for h in d["herbs"] if isinstance(h, str)]
    if not isinstance(raw_prim, list):
        return DeliberativeOutput(ok=False, error="invalid_primary_herbs")

    norm_prim: list[dict] = []
    seen: set[str] = set()
    oov: list[str] = []
    for item in raw_prim:
        if isinstance(item, dict):
            raw_h = str(item.get("herb", "")).strip()
            role = str(item.get("role", "")).strip()
        elif isinstance(item, str):
            raw_h, role = item.strip(), ""
        else:
            continue
        if not raw_h:
            continue
        mapped = kb.lexicon.normalize(raw_h)
        if not mapped:
            oov.append(raw_h)
            continue
        for mh in mapped:
            if mh not in seen:
                seen.add(mh)
                norm_prim.append({"herb": mh, "role": role[:2]})
                if len(norm_prim) >= max_herbs:
                    break
        if len(norm_prim) >= max_herbs:
            break

    if not norm_prim:
        return DeliberativeOutput(ok=False, error="empty_prescription", oov=oov)

    raw_alt = d.get("alt_herbs") if isinstance(d.get("alt_herbs"), list) else []
    norm_alt_all, _ = kb.lexicon.normalize_list([str(x) for x in raw_alt if isinstance(x, str)])
    norm_alt = [h for h in norm_alt_all if h not in seen][:8]

    reg = str(d.get("register", "")).strip()
    if reg not in {"历代古方", "现代药典"}:
        reg = "历代古方"
    pop = str(d.get("population", "通用")).strip()[:8] or "通用"
    tags = [str(t).strip()[:12] for t in (d.get("pathogenesis_tags") or []) if isinstance(t, str) and t.strip()][:6]

    return DeliberativeOutput(
        register=reg,
        population=pop,
        pathogenesis_tags=tags,
        syndrome=str(d.get("syndrome", "")).strip()[:60],
        principle=str(d.get("principle", "")).strip()[:60],
        formula=str(d.get("formula", "")).strip()[:60],
        primary_herbs=norm_prim,
        alt_syndrome=str(d.get("alt_syndrome", "")).strip()[:60],
        alt_herbs=norm_alt,
        reasoning=str(d.get("reasoning", "")).strip()[:300],
        ok=True,
        error="",
        oov=oov,
    )


def score_prediction(pred: list[str], gold: list[str], kb, *, top20: set[str] | None = None) -> dict:
    if not pred:
        return {
            "p@5": 0.0, "r@5": 0.0, "f1@5": 0.0, "p@10": 0.0, "r@10": 0.0,
            "f1@1": 0.0, "ndcg@5": 0.0, "cat_f1": 0.0, "safety": 1.0,
            "head_p@5": 0.0, "tail_p@5": 0.0, "len_pred": 0.0, "invalid": 1.0,
        }
    gset = set(gold)
    top5_hits = set(pred[:5]) & gset
    head_p5 = (len(top5_hits & top20) / 5.0) if top20 is not None else 0.0
    tail_p5 = (len(top5_hits - top20) / 5.0) if top20 is not None else 0.0
    return {
        "p@5": precision_at_k(pred, gold, 5),
        "r@5": recall_at_k(pred, gold, 5),
        "f1@5": f1_at_k(pred, gold, 5),
        "p@10": precision_at_k(pred, gold, 10),
        "r@10": recall_at_k(pred, gold, 10),
        "f1@1": f1(pred, gold),
        "ndcg@5": ndcg(pred, gold, 5),
        "cat_f1": category_f1(pred, gold, kb.categories),
        "safety": 0.0 if kb.safety.violations(pred) else 1.0,
        "head_p@5": head_p5,
        "tail_p@5": tail_p5,
        "len_pred": float(len(pred)),
        "invalid": 0.0,
    }


def summarize_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    keys = ["p@5", "r@5", "f1@5", "p@10", "r@10", "f1@1", "ndcg@5", "cat_f1", "safety", "head_p@5", "tail_p@5", "len_pred", "invalid"]
    out = {"n": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        out[k] = round(sum(vals) / len(vals), 4) if vals else 0.0
    return out


class DualSkillAgent:
    """Dual-Process Autonomous Skill-Evolving Clinical Agent (DP-ASE)."""

    def __init__(
        self,
        kb,
        llm,
        memory: DualSkillMemory,
        *,
        use_system2_skills: bool = True,
        use_system1_exec: bool = True,
        max_playbook: int = 6,
        max_syndrome: int = 2,
        top_k: int = 10,
    ):
        self.kb = kb
        self.llm = llm
        self.memory = memory
        self.use_system2_skills = bool(use_system2_skills)
        self.use_system1_exec = bool(use_system1_exec)
        self.max_playbook = int(max_playbook)
        self.max_syndrome = int(max_syndrome)
        self.top_k = int(top_k)
        self._vocab_text = "、".join(kb.lexicon.labels)
        self._is_mock = hasattr(llm, "calls")
        if self._is_mock:
            install_mock_handlers(llm)

    def predict(self, case, *, memory_snapshot: DualSkillMemory | None = None) -> dict:
        """Strictly label-blind prediction (NEVER accesses case.herbs!)."""
        mem = memory_snapshot or self.memory
        pb_cards, syn_cards = (
            mem.retrieve_cognitive_skills(case.text, self.kb, max_playbook=self.max_playbook, max_syndrome=self.max_syndrome)
            if self.use_system2_skills
            else ([], [])
        )
        # Note: NO `cid` in prompt payload so identical texts hit deterministic cache cleanly!
        payload: dict = {"case_text": case.text}
        if self._is_mock:
            payload["vocabulary"] = self.kb.lexicon.labels
        if pb_cards:
            payload["playbook"] = [b.prompt_view() for b in pb_cards]
        if syn_cards:
            payload["syndrome_skills"] = [s.prompt_view() for s in syn_cards]

        req = prompts.build_deliberate_messages(payload, None if self._is_mock else self._vocab_text)
        tkey = getattr(case, "text_key", "") or text_key(case.text)
        cog_sig = digest({"pb": [b.to_dict() for b in pb_cards], "syn": [s.to_dict() for s in syn_cards]})[:12]
        sample_key = f"{tkey[:16]}:dp_delib:{cog_sig}"

        resp = self.llm.chat_json(req, temperature=0.0, sample_key=sample_key, task="deliberate")
        delib = parse_deliberative_output(resp, self.kb)

        pb_ids = [b.bid for b in pb_cards]
        syn_ids = [s.sid for s in syn_cards]

        if self.use_system1_exec:
            final_herbs, trace = mem.predict_with_trace(
                case.text,
                delib,
                self.kb,
                top_k=self.top_k,
                playbook_ids=pb_ids,
                syndrome_skill_ids=syn_ids,
                exclude_cid=case.cid,
            )
        else:
            raw_h = delib.herbs if delib.ok else []
            final_herbs = []
            blocked = []
            for h in raw_h:
                if self.kb.safety.violations(final_herbs + [h]):
                    blocked.append(h)
                    continue
                final_herbs.append(h)
                if len(final_herbs) >= self.top_k:
                    break
            trace = SkillAuditTrace(
                playbook_ids=pb_ids,
                syndrome_skill_ids=syn_ids,
                safety_blocked=blocked,
            )

        return {
            "case": case.public(),
            "text_key": tkey,
            "deliberative": delib.to_dict(),
            "raw_herbs": delib.herbs if delib.ok else [],
            "final_herbs": final_herbs,
            "trace": trace.to_dict(),
            "fired_playbook_ids": pb_ids,
            "fired_syndrome_ids": syn_ids,
        }

    def reflect_and_evolve(self, step: int, *, recent_window: int = 50) -> dict:
        """Slow System-2 Reflection: LLM inspects empirical residuals & hard cases to evolve cognitive skills."""
        audit = self.memory.reflection_audit_summary(recent_window=recent_window, max_hard=8)
        req = prompts.build_reflect_messages(audit)
        resp = self.llm.chat_json(req, temperature=0.0, sample_key=f"dp_reflect:step_{step:06d}", task="reflect_evolve")
        if not resp.ok or not isinstance(resp.data, dict):
            return {"status": "reflect_failed", "error": resp.error}
        events = self.memory.apply_reflection_updates(resp.data, self.kb.lexicon, step=step, max_playbook=self.max_playbook)
        if events.get("cues"):
            self.memory.refresh_episode_concepts(self.kb)
        return {"status": "reflected", "events": events}


class DualSkillStreamRunner:
    """Strictly causal, pre-reveal-persisted prequential evolution runner with crash-safe resume."""

    def __init__(
        self,
        kb,
        llm,
        train_cases: list,
        run_dir: str | Path,
        *,
        memory_kwargs: dict | None = None,
        batch_size: int = 25,
        consolidate_every: int = 25,
        reflect_every: int = 50,
        workers: int = 4,
        use_system2_skills: bool = True,
        use_system1_exec: bool = True,
        snapshots: tuple[int, ...] = (50, 100, 150, 250, 500, 1000, 2000, 3556),
        hook=None,
    ):
        _check_ids(train_cases)
        if any(c.split != "train" for c in train_cases):
            raise ValueError("DualSkillStreamRunner accepts ONLY train cases")
        self.kb = kb
        self.llm = llm
        self.cases = list(train_cases)
        self.root = Path(run_dir)
        self.batch_size = max(1, int(batch_size))
        self.consolidate_every = max(1, int(consolidate_every))
        self.reflect_every = int(reflect_every)
        self.workers = 1 if hasattr(llm, "calls") else max(1, int(workers))
        self.use_system2_skills = bool(use_system2_skills)
        self.use_system1_exec = bool(use_system1_exec)
        self.snapshots = set(snapshots)
        self.hook = hook
        self._mem_kwargs = dict(memory_kwargs or {})

        with _dir_lock(self.root):
            state_path = self.root / "state.json"
            if not state_path.exists():
                mem = DualSkillMemory(kb.lexicon.labels, **self._mem_kwargs)
                save_json(state_path, {
                    "next_index": 0,
                    "memory": mem.to_dict(),
                    "results": [],
                    "reflections": [],
                })
            self._restore()

    def _restore(self) -> None:
        self.state = read_json(self.root / "state.json")
        self.memory = DualSkillMemory.from_dict(self.state["memory"])
        self.agent = DualSkillAgent(
            self.kb,
            self.llm,
            self.memory,
            use_system2_skills=self.use_system2_skills,
            use_system1_exec=self.use_system1_exec,
        )

    def _event(self, name: str, case=None) -> None:
        if self.hook is not None:
            self.hook(name, case, self)

    def run(self, *, stop_after: int | None = None, verbose: bool = True) -> dict:
        stop = len(self.cases) if stop_after is None else min(stop_after, len(self.cases))
        t0 = time.monotonic()
        with _dir_lock(self.root):
            self._restore()
            cursor = int(self.state["next_index"])
            if verbose:
                print(f"[dp_ase] start run={self.root} cursor={cursor}->{stop} workers={self.workers}", flush=True)

            while cursor < stop:
                next_end = min(stop, cursor + self.batch_size)
                # Align batch boundaries cleanly with consolidate/reflect/snapshot steps
                for boundary in (self.consolidate_every, self.reflect_every):
                    if boundary and boundary > 0:
                        b_step = ((cursor // boundary) + 1) * boundary
                        if b_step < next_end:
                            next_end = b_step
                for snap in sorted(self.snapshots):
                    if cursor < snap < next_end:
                        next_end = snap

                batch = self.cases[cursor:next_end]
                try:
                    snap_mem = copy.deepcopy(self.memory)
                    snap_sig = digest({"cursor": cursor, "n_cases": snap_mem.n_cases, "pb": len(snap_mem.playbook), "c": len(snap_mem.w_concept)})[:16]

                    def run_one(case):
                        rpath = self.root / "rollouts" / f"{case.cid}.json"
                        if rpath.exists():
                            saved = read_json(rpath)
                            if saved.get("snap_sig") == snap_sig and saved.get("case") == case.public():
                                return saved
                        ro = self.agent.predict(case, memory_snapshot=snap_mem)
                        ro["snap_sig"] = snap_sig
                        save_json(rpath, ro)
                        return ro

                    if self.workers > 1 and len(batch) > 1:
                        with ThreadPoolExecutor(max_workers=self.workers) as pool:
                            rollouts = list(pool.map(run_one, batch))
                    else:
                        rollouts = [run_one(c) for c in batch]

                    for case in batch:
                        self._event("after_rollout", case)

                    # ONLY AFTER ALL ROLLOUTS IN THE BATCH ARE PERSISTED TO DISK may we access case.herbs!
                    batch_rows = []
                    reflections = list(self.state.get("reflections", []))
                    for offset, (case, ro) in enumerate(zip(batch, rollouts)):
                        gold = list(case.herbs)
                        delib = DeliberativeOutput.from_dict(ro["deliberative"])
                        raw_m = score_prediction(ro["raw_herbs"], gold, self.kb)
                        fin_m = score_prediction(ro["final_herbs"], gold, self.kb)
                        self.memory.update_online(
                            case,
                            delib,
                            gold,
                            ro["final_herbs"],
                            self.kb,
                            fired_playbook_ids=ro.get("fired_playbook_ids", ()),
                            fired_syndrome_ids=ro.get("fired_syndrome_ids", ()),
                        )
                        abs_step = cursor + offset + 1
                        if abs_step % self.consolidate_every == 0:
                            self.memory.consolidate_replay()
                        if self.use_system2_skills and self.reflect_every > 0 and abs_step % self.reflect_every == 0:
                            ref_ev = self.agent.reflect_and_evolve(abs_step, recent_window=self.reflect_every)
                            reflections.append({"step": abs_step, **ref_ev})
                            if ref_ev.get("events", {}).get("cues"):
                                self.memory.consolidate_replay()

                        batch_rows.append({
                            "step": abs_step,
                            "cid": case.cid,
                            "raw_p@5": raw_m["p@5"],
                            "raw_r@5": raw_m["r@5"],
                            "final": fin_m,
                            "n_concept_skills": len(self.memory.w_concept),
                            "n_playbook": sum(b.status == "active" for b in self.memory.playbook.values()),
                        })

                    committed = {
                        "next_index": next_end,
                        "memory": self.memory.to_dict(),
                        "results": self.state["results"] + batch_rows,
                        "reflections": reflections,
                    }
                    self._event("before_commit", batch[-1])
                    save_json(self.root / "state.json", committed)
                    self.state = committed
                    self._event("after_commit", batch[-1])
                    save_json(self.root / "skills_readable.json", self.memory.export_readable_skills())

                    if next_end in self.snapshots:
                        self.memory.save(self.root / "snapshots" / f"memory_{next_end:06d}.json")

                    cursor = next_end
                    if verbose:
                        rec_raw = sum(r["raw_p@5"] for r in batch_rows) / len(batch_rows)
                        rec_fin = sum(r["final"]["p@5"] for r in batch_rows) / len(batch_rows)
                        rec_r5 = sum(r["final"]["r@5"] for r in batch_rows) / len(batch_rows)
                        cum_fin = sum(r["final"]["p@5"] for r in self.state["results"]) / len(self.state["results"])
                        print(
                            f"[dp_ase] {cursor}/{stop} | batch raw_P@5={rec_raw*100:.2f}% -> final_P@5={rec_fin*100:.2f}% "
                            f"(R@5={rec_r5*100:.2f}%) | cum_P@5={cum_fin*100:.2f}% | "
                            f"pb={batch_rows[-1]['n_playbook']} c_skills={batch_rows[-1]['n_concept_skills']} | {time.monotonic()-t0:.1f}s",
                            flush=True,
                        )
                except BaseException:
                    self._restore()
                    raise

            summary = {
                "completed": self.state["next_index"],
                "raw_p@5": round(sum(r["raw_p@5"] for r in self.state["results"]) / max(1, len(self.state["results"])), 4),
                "final": summarize_metrics([r["final"] for r in self.state["results"]]),
                "usage": self.llm.usage_snapshot(),
            }
            save_json(self.root / "metrics.json", summary)
            return summary


def evaluate_dual_skill_frozen(
    kb,
    llm,
    memory: DualSkillMemory,
    eval_cases: list,
    out_dir: str | Path,
    *,
    workers: int = 4,
    use_system2_skills: bool = True,
    use_system1_exec: bool = True,
    top20: set[str] | None = None,
    verbose: bool = True,
) -> dict:
    """Strictly frozen, zero-leakage evaluation of a DualSkillMemory checkpoint."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ro_dir = out / "rollouts"
    ro_dir.mkdir(parents=True, exist_ok=True)

    # Leakage assertion: no eval CID may exist in memory's revealed training episodes
    eval_cids = {c.cid for c in eval_cases}
    leaked = eval_cids & memory._revealed_cids
    if leaked:
        raise ValueError(f"eval CIDs overlap revealed training memory: {sorted(leaked)[:5]}")

    agent = DualSkillAgent(
        kb,
        llm,
        copy.deepcopy(memory),
        use_system2_skills=use_system2_skills,
        use_system1_exec=use_system1_exec,
    )
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(workers))
    t0 = time.monotonic()

    # Pre-reveal: persist all predictions to disk BEFORE accessing case.herbs
    def run_case(case):
        rpath = ro_dir / f"{case.cid}.json"
        if rpath.exists():
            saved = read_json(rpath)
            if saved.get("case") == case.public():
                return saved
        ro = agent.predict(case)
        save_json(rpath, ro)
        return ro

    if eff_w > 1 and len(eval_cases) > 1:
        with ThreadPoolExecutor(max_workers=eff_w) as pool:
            rollouts = []
            for idx, ro in enumerate(pool.map(run_case, eval_cases), 1):
                rollouts.append(ro)
                if verbose and (idx % 50 == 0 or idx == len(eval_cases)):
                    print(f"[dp_ase:eval] {idx}/{len(eval_cases)} ({time.monotonic()-t0:.1f}s)", flush=True)
    else:
        rollouts = [run_case(c) for c in eval_cases]

    # Post-reveal scoring ONLY after all rollouts are persisted
    raw_by_cid: dict[str, dict] = {}
    fin_by_cid: dict[str, dict] = {}
    for case, ro in zip(eval_cases, rollouts):
        gold = list(case.herbs)
        raw_by_cid[case.cid] = score_prediction(ro["raw_herbs"], gold, kb, top20=top20)
        fin_by_cid[case.cid] = score_prediction(ro["final_herbs"], gold, kb, top20=top20)

    res = {
        "n_cases": len(eval_cases),
        "n_train_cases": memory.n_cases,
        "use_system2_skills": use_system2_skills,
        "use_system1_exec": use_system1_exec,
        "raw_summary": summarize_metrics(list(raw_by_cid.values())),
        "final_summary": summarize_metrics(list(fin_by_cid.values())),
        "raw_per_case": raw_by_cid,
        "final_per_case": fin_by_cid,
        "usage": llm.usage_snapshot(),
    }
    save_json(out / "results.json", res)
    return res
