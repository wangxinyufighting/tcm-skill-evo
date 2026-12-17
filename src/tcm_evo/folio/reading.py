"""Open-ended historical prescription exercise. The model supplies a formula, never a ranked candidate table."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ..apprentice import cases, consult
from ..data.dataset import text_key
from ..io import digest, directory_lock, read_json

PROMPT = """你在做方书文献复原，非诊疗。仅据主治逐步辨证、立法、组方、遣药。先逐字引用主治中的关键线索，再写一个最能支持的病机和易混证的关键分歧。材料不足可待辨，没写不等于没有，不能补造舌脉。注意并列主治不要一概视作同一人。可给你从先前医案学到的札记或其他方书条目作为参考；先审适用条件，拒绝不符者，切忌照搬。经验影响只记录实际改变的判断或取舍，没有则写无。
自行复原一张最可能的原方。按中医组方主次自然书写，先写体现主法的药，再写配合与兼顾，每味须说明在此方中的分工。用单味通用中文名，不写炮制、数量、服法，不重复，最多18味，宁缺毋滥。不要输出面向患者的用药指示。仅输出一个JSON对象，各项言简意赅。
{"引文":"主治内一个连续短语","辨证":"暂拟证候","病机":"关键兼症如何共同支持，何处存疑","鉴别":"另一个解释与分歧","立法":"治法与主次","组方":"方义与配合","遣药":[["药名","分工短语"]],"经验影响":"若实际采用请填材料编号及如何改变判断，否则填无"}"""
PROTOCOL = "folio-1"
BATCH = 12


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def bundle(paths):
    return {p.name: digest(p.read_text(encoding="utf8")) for p in paths}


def version():
    return bundle([Path(__file__), Path(consult.__file__), Path(cases.__file__)])


def projection(source, split="valid"):
    if split not in ("train", "valid", "test"):
        raise ValueError("unknown split")
    path = source / "exp/inputs"
    audit = read_json(path / "audit.json")[split]
    excluded = set(audit["ambiguous"]+audit["seen_text"])
    data = read_json(path / (split+".json"))
    seen = set()
    out = []
    for cid, q in sorted(data.items(), key=lambda kv: int(kv[0].split("_")[1])):
        text = q["text"]
        if (cid in excluded or not 6 <= len(text) <= 100 or not re.search("咳|嗽", text)
                or re.search(r"某|岁|验案|医院|姓名|电话|地址|\d|【|】", text)):
            continue
        if not cid.startswith(split+"_") or set(q) != {"text", "cues"}:
            raise ValueError("expected observation only")
        if text_key(text) in seen:
            continue
        seen.add(text_key(text))
        out.append(cases.Observation(cid, split, text))
    if not out:
        raise ValueError("empty cohort")
    cases.isolate([], out)
    return out


def accepted(d, text):
    if not all(consult.words(d.get(k)) for k in ("引文", "辨证", "病机", "鉴别", "立法", "组方", "经验影响")):
        return False
    pairs = d.get("遣药")
    return (d["引文"] in text and isinstance(pairs, list) and 1 <= len(pairs) <= 18
            and all(isinstance(v, list) and len(v) == 2 and all(consult.words(t) for t in v)
                    and re.fullmatch(r"[一-鿿]{1,10}", v[0]) for v in pairs)
            and len({v[0] for v in pairs}) == len(pairs))


def forecast(llm, obs, material):
    prompt = {"主治": obs.text, "旧材料": material}
    data = consult.ask(llm, PROMPT, prompt, "folio_read")
    return {"prompt": digest(prompt), "answer": data, "ok": accepted(data, obs.text)}


def herbs(p):
    return [v[0] for v in p["answer"]["遣药"]] if p["ok"] else []


def submit(root, rows, llm, name, materials, provenance):
    if len(materials) != len(rows) or any(r.split not in ("valid", "test") for r in rows):
        raise ValueError("wrong evaluation rows")
    cases.isolate([], rows)
    folder = root / rows[0].split / name
    with directory_lock(folder):
        plan = {"policy": PROTOCOL, "model": consult.MODEL, "code": version(), "condition": name,
                "source": provenance, "observations": digest([r.to_dict() for r in rows]),
                "materials": digest(materials)}
        cases.freeze(folder / "plan.json", plan)
        results = []
        for i in range(0, len(rows), BATCH):
            path = folder / f"part_{i:04d}.json"
            batch = list(zip(rows[i:i+BATCH], materials[i:i+BATCH], strict=True))
            if path.exists():
                chunk = read_json(path)
                if chunk["plan"] != digest(plan) or chunk["receipt"] != digest(chunk["out"]):
                    raise ValueError("changed chunk")
                outputs = chunk["out"]
            else:
                outputs = llm.map(lambda p: forecast(llm, *p), batch)
                cases.freeze(path, {"plan": digest(plan), "out": outputs, "receipt": digest(outputs)})
            for (obs, material), p in zip(batch, outputs, strict=True):
                if (p["prompt"] != digest({"主治": obs.text, "旧材料": material})
                        or p["ok"] != accepted(p["answer"], obs.text)):
                    raise ValueError("stale forecast")
            results.extend(outputs)
            print(name, len(results), len(rows), sum(p["ok"] for p in results), flush=True)
        seal = cases.seal(folder, rows, plan, {name: results})
        cases.freeze(folder / "receipt.json", {"plan": digest(plan), "seal": seal})
        return seal
