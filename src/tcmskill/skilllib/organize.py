"""定期复习（第 3 版 5、15.6），只针对学到的卡：改写 / 存疑 / 保持；文本相近的卡组交 agent 判断归纳或不归纳。"""
from __future__ import annotations

import numpy as np

from . import prompts as PR
from .card import R_DIFF, R_F1, fields_from_json
from .reader import check_transport
from .review import validate

FIX_TASK, MERGE_TASK = "skill_organize_fix", "skill_organize_merge"


def fix_candidates(lib, min_uses: int, cap: int) -> list[str]:
    """只挑当前版本使用满 min_uses 次且当前版本比 S0 平均差值 < 0 的卡，避免改写升级后仍因旧版本负战绩被重复改写。"""
    c = [(lib.cards[s].mean_delta(current_version_only=True), s) for s in lib.cards
         if not lib.cards[s].is_seed and lib.cards[s].status == "正常" and lib.cards[s].version_uses() >= min_uses
         and lib.cards[s].mean_delta(current_version_only=True) is not None
         and lib.cards[s].mean_delta(current_version_only=True) < 0]
    return [s for _, s in sorted(c, key=lambda x: (x[0], int(x[1][1:])))[:cap]]


def merge_groups(lib, min_size: int, thr: float, cap: int) -> list[list[str]]:
    ids = [s for s, c in lib.cards.items() if c.kind == "学到" and c.status == "正常"]
    if len(ids) < min_size:
        return []
    M = lib._matrix(ids)
    S = (M @ M.T).tocsr()
    taken, groups = set(), []
    order = sorted(range(len(ids)), key=lambda i: int(ids[i][1:]))
    for i in order:
        if ids[i] in taken:
            continue
        row = S.getrow(i).toarray().ravel()
        members = [ids[j] for j in order if ids[j] not in taken and row[j] >= thr]
        if len(members) >= min_size:
            groups.append(members)
            taken.update(members)
        if len(groups) >= cap:
            break
    return groups


def failure_cids(lib, sid) -> list[str]:
    return [r[0] for r in lib.cards[sid].recent_records() if r[R_DIFF] is not None and r[R_DIFF] < 0]


def failures_text(lib, sid, res, case_log) -> str:
    rows = []
    for r in lib.cards[sid].recent_records():
        if r[R_DIFF] is None or r[R_DIFF] >= 0:
            continue
        case = res.cases[r[0]]
        rx = case_log(r[0], sid)
        rows.append(f"- {r[0]}（F1 {r[R_F1]:.2f}，比 S0 {r[R_DIFF]:+.2f}）描述：{res.text(case)}\n"
                    f"  原方：{'、'.join(case.herbs)}\n  它当时开的方：{'、'.join(rx) or '（未找到）'}")
    return "\n".join(rows[:8]) or "（无）"

class Organizer:
    def __init__(self, res, o: dict):
        self.res, self.o = res, o

    def _validated(self, llm, task, build, meta, sources, max_chars, extra_quote_cids=()):
        errors, previous, data, attempts = None, None, None, []
        for attempt in range(2):
            result = llm.chat_json(build(errors, previous), task=task, meta={**meta, "attempt": attempt})
            check_transport(result, task)
            data = result.data if result.ok and isinstance(result.data, dict) else None
            if data is None:
                errors, previous = ["输出不是合法 JSON"], result.text[:2000]
                attempts.append(errors)
                continue
            raw = data.get("技能卡")
            if not isinstance(raw, dict):
                return data, None, [], attempts
            fields = fields_from_json(raw, self.res.lexicon)
            errors = validate(fields, sources, None, self.res, max_chars, new_card=False,
                              extra_quote_cids=extra_quote_cids)
            attempts.append(errors)
            if not errors:
                return data, fields, [], attempts
            previous = data
        if data is None or not isinstance(data.get("技能卡"), dict):
            return data, None, errors or [], attempts
        return data, fields_from_json(data["技能卡"], self.res.lexicon), errors, attempts

    def run(self, llm, lib, step: int, case_log) -> list[dict]:
        oc, events = self.o["organize"], []
        max_chars = int(self.o["card"]["max_chars"])
        for sid in fix_candidates(lib, int(oc["min_uses"]), int(oc["max_fix"])):
            card = lib.cards[sid]
            fails = failures_text(lib, sid, self.res, case_log)
            fail_ids = failure_cids(lib, sid)
            prev_delta = card.mean_delta(current_version_only=True)
            prev_uses = card.version_uses()

            def build(errors, previous, sid=sid, fails=fails):
                return PR.organize_fix(lib.render(sid), lib.record_text(sid), fails, errors, previous)

            data, fields, errs, attempts = self._validated(
                llm, FIX_TASK, build, {"card": sid, "raw": card.raw, "step": step},
                card.sources, max_chars, extra_quote_cids=fail_ids,
            )
            decision = (data or {}).get("决定")
            reason = str((data or {}).get("理由") or "")
            if decision == "改写" and fields is not None:
                lib.rewrite(sid, {**fields, "needs_fix": bool(errs), "fix_errors": list(errs)}, step, reason=f"复习改写：{reason}")
            elif decision == "存疑":
                lib.set_status(sid, "存疑", step)
            events.append({"kind": "fix", "card": sid, "decision": decision if decision in ("改写", "存疑", "保持") else "无效输出",
                           "reason": reason, "errors": errs, "attempts": attempts, "mean_delta": prev_delta, "uses": prev_uses})
        for members in merge_groups(lib, int(oc["merge_min"]), float(oc["merge_sim"]), int(oc["max_merge"])):
            sources = list(dict.fromkeys(s for m in members for s in lib.cards[m].sources))
            text = "\n\n".join(lib.render(m) for m in members)

            def build(errors, previous, text=text):
                return PR.organize_merge(text, errors, previous)

            meta = {"members": members, "raws": [lib.cards[m].raw for m in members],
                    "cores": [lib.cards[m].core_herbs for m in members], "step": step}
            data, fields, errs, attempts = self._validated(llm, MERGE_TASK, build, meta, sources, max_chars)
            decision = (data or {}).get("决定")
            reason = str((data or {}).get("理由") or "")
            if decision != "归纳" or fields is None:
                events.append({"kind": "merge", "members": members, "outline": None,
                               "decision": "不归纳" if decision == "不归纳" else "无效输出", "reason": reason,
                               "errors": errs, "attempts": attempts})
                continue
            oid = lib.add(fields, sources, step, kind="总纲", needs_fix=bool(errs), fix_errors=list(errs))
            how = {str(b.get("技能")).upper(): str(b.get("区分办法") or "") for b in (data.get("分支") or []) if isinstance(b, dict)}
            for m in members:
                lib.link(oid, m, "分支", how.get(m, ""))
                lib.set_status(m, "已并入总纲", step)
            events.append({"kind": "merge", "members": members, "outline": oid, "decision": "归纳", "reason": reason,
                           "errors": errs, "attempts": attempts})
        return events


def summarize(events) -> dict:
    fix = [e for e in events if e["kind"] == "fix"]
    merge = [e for e in events if e["kind"] == "merge"]
    return {"fix_calls": len(fix), "改写": sum(e["decision"] == "改写" for e in fix), "存疑": sum(e["decision"] == "存疑" for e in fix),
            "保持": sum(e["decision"] == "保持" for e in fix), "merge_calls": len(merge),
            "总纲": sum(e["outline"] is not None for e in merge), "不归纳": sum(e.get("decision") == "不归纳" for e in merge),
            "merged_members": int(np.sum([len(e["members"]) for e in merge if e["outline"]])) if merge else 0}
