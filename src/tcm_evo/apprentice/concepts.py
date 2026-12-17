"""A small external concept quiz. Uses curated symptom terms only, never source records."""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

from ..io import digest, read_json
from . import cases, consult

NAME = "Train_TCM_Data_v1.json"
URL = "https://raw.githubusercontent.com/zhuyan166/TCMEval/main/evaluation/TCMEval-SDT/data/"+NAME
SHA = "cddcf9c7187d43462b8c80b1756527e506b2e8d9d0329171d50477f49bd679cd"
TASKS = {"病机": "Pathogenesis", "证候": "Syndrome"}
QUESTION = """这是公开中医辨证术语选择题。只据给出的症状术语独立推断病机与证候，各从相应选项中选择所有适用者。每题可能有多个答案，不需凑数。不得补造症状。札记是由其他方书归纳的假说，先判断是否适用，不适用就舍弃。不给任何治疗建议。只输出JSON。病机与证候分别填不重复的大写字母数组，举例中的字母不代表答案。仅在实际采用时填写札记编号和起作用的症状术语，最多两项，否则采用填空数组。
{"病机":["A"],"证候":["B"],"鉴别":"哪些线索支持或反对哪些病机和证候","采用":[["K01","给出的一个症状术语"]]}"""


def data(root, *, download=False):
    path = root / "public" / NAME
    if download and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("external benchmark revision changed")
        path.write_bytes(raw)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("changed source")
    return json.loads(raw)


def project(record):
    terms = {t.strip() for t in record["Clinical Information"].split(";")}
    terms = sorted(t for t in terms if re.fullmatch("[一-鿿]{1,10}", t)
                   and not re.search("男|女|岁|某|年月|患者|先生|姓名|电话|地址|医院|医师", t))
    if not any(x in t for t in terms for x in "咳嗽喘"):
        return None
    item = {"症状术语": terms}
    for key, task in TASKS.items():
        raw = record["Options of TCM "+task]
        if (not re.fullmatch(r"[A-Z:;；：一-鿿，,、（）()\s]+", raw)
                or re.findall("[A-Z](?=[:：])", raw) != list("ABCDEFGHIJ")):
            raise ValueError("invalid choice vocabulary")
        item[key+"选项"] = raw
    return item


def questions(root):
    items = [q for row in data(root) if (q := project(row)) is not None]
    if not items or len({digest(item) for item in items}) != len(items):
        raise ValueError("empty or duplicate quiz")
    return items


def answer(llm, item, cards):
    body = {**item, "辨证札记": [consult.diagnostic_face(v) for v in cards.values()]}
    ans = consult.ask(llm, QUESTION, body, "concept_quiz")
    used = ans.get("采用")
    valid = (consult.words(ans.get("鉴别")) and isinstance(used, list) and len(used) <= 2
             and all(isinstance(x, list) and len(x) == 2 and consult.words(x[0]) and x[0] in cards
                     and x[1] in item["症状术语"] for x in used))
    for key in TASKS:
        seq = ans.get(key)
        if (not isinstance(seq, list) or not seq or any(not isinstance(v, str) or len(v) != 1
                or v not in "ABCDEFGHIJ" for v in seq) or len(seq) != len(set(seq))):
            valid = False
    return {"data": ans, "ok": valid, "prompt": digest(body)}


def submit(root, llm):
    items = questions(root)
    library = read_json(root / f"lessons/{cases.BLOCKS}/after.json")["library"]["active"]
    plan = {"questions": digest(items), "code": digest(Path(__file__).read_text(encoding="utf8")),
            "source": SHA, "cards": digest(library), "n": len(items)}
    outputs = {}
    for name, cards in (("blank", {}), ("notebook", library)):
        outputs[name] = llm.map(lambda item, cards=cards: answer(llm, item, cards), items)
        print(name, len(items), sum(a["ok"] for a in outputs[name]), flush=True)
    payload = {"plan": plan, "outputs": outputs}
    cases.freeze(root / "concepts/sealed.json", payload)
    cases.freeze(root / "concepts/submission.json", {**plan, "receipt": digest(payload)})


def score(root, expected):
    items = questions(root)
    receipt = read_json(root / "concepts/sealed.json")
    if (digest(receipt) != expected["receipt"] or receipt["plan"]["questions"] != digest(items)
            or expected["code"] != digest(Path(__file__).read_text(encoding="utf8"))):
        raise ValueError("changed quiz")
    reference = []
    for row in data(root):
        if project(row) is not None:
            labels = {k: set(re.findall("[A-J]", row["Answers of TCM "+task])) for k, task in TASKS.items()}
            if not all(labels.values()):
                raise ValueError("missing reference")
            reference.append(labels)
    report = {}
    for name, values in receipt["outputs"].items():
        arm = {"valid": sum(a["ok"] for a in values),
               "use": sum(bool(a["data"]["采用"]) for a in values if a["ok"])}
        for key in TASKS:
            pairs = [(ref[key], set(v["data"][key]) if v["ok"] else set())
                     for ref, v in zip(reference, values, strict=True)]
            arm[key] = {"f1": sum(2*len(a & b)/(len(a)+len(b)) for a, b in pairs)/len(pairs),
                        "exact": sum(a == b for a, b in pairs)}
        report[name] = arm
    return report
