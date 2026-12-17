"""The model first works out a pattern and a principle, then explains its own formula."""
from __future__ import annotations

import json
import urllib.request
from types import SimpleNamespace

from ..io import digest
from ..llm.client import LLMClient

MODEL = "workbuddy-ai/deepseek-v4.1-flash"
URL = "http://127.0.0.1:3425/v1"
DIAGNOSE = """你在做古代方书的文献复原练习，不是诊疗。只把输入里的文字当史料。先据主治辨证、立法。不要输出药名、方名、剂量。引用必须逐字出自主治，不能补造舌脉或病史。病机必须说明这些线索如何共同支持判断。至少指出一个易混证及为何难排除或较不符。资料不足可明确说未定。若有札记，它们只是从他案归纳的假说。只能在适用和排除条件均核对后选择，允许完全不用。不可仅凭一个相同病名照搬。
只输出JSON，严格如下，字符串用精简中文，每项约一两句。引用一到三项。用到札记才填采用，每项为编号、原文依据、具体影响，最多两项，不用则空数组。
{"原文证据":["原文连续片段"],"证候":"暂拟的证或待辨","病机":"由哪条证据推到何种病机","鉴别":"对照另一证及关键分歧","治法":"由病机推出具体治法","存疑":"缺少什么证据","采用":[{"编号":"K01","原文依据":"主治连续片段","影响":"为何用此条或仅采用哪一部分"}]}"""
FORMULATE = """古方文献复原练习。严格承接先前的辨证和治法，推测史料中可能使用的组方思路。先说明治法怎样落实为药物分工，再列各味的具体配伍作用。可以提出方系类比，但不得断言原文方名，不给剂量、服法、炮制或现实医疗建议。不得虚构史料没有的症状。若给出经验或旧案，仅作参考，不强行照抄，指出本案取舍。药味使用规范中文单味名，不带前缀，不重复。自行确定合适数量，至多18味，顺序不计分。只输出JSON。
{"组方思路":"主次、方义和协同关系","方系类比":"可填无法确定","遣药":[["药名","为何符合本案治法及在方中作用"]],"加减取舍":"因何选、舍或暂不加减","经验影响":"具体指出哪条经验改变判断，未用则写无"}"""


def client(cache, workers=4):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(URL+"/models", timeout=10) as result:
        models = json.load(result)["data"]
    if not any(m["id"] == MODEL and m.get("free") is True for m in models):
        raise RuntimeError("Magpie did not confirm the requested free model")
    cfg = SimpleNamespace(base_url=URL, model=MODEL, workers=workers, max_tokens=4096,
                          timeout=180, retries=5, api_key_env="MAGPIE_API_KEY", reasoning_effort="none",
                          input_cost_per_million=0, output_cost_per_million=0, strip_fences=True)
    return LLMClient(cfg, cache)


def ask(llm, system, body, task):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))}]
    response = llm.chat_json(messages, task=task, sample_key="deterministic", temperature=0.)
    if getattr(response, "request_failed", False):
        from ..llm.client import LLMTransportError
        raise LLMTransportError("transport failure")
    return response.data if response.ok and isinstance(response.data, dict) else {}


def face(card):
    return {k: card[k] for k in ("编号", "版本", "辨证线索", "证候", "病机", "鉴别边界", "治法", "尚待核实")}


def separate(book, history):
    """Suppress a whole free-text field if it names a previously observed ingredient."""
    known = {h for row in history for h in row["herbs"] if len(h) >= 2}
    for card in book["active"].values():
        own = {part[-2] for part in card["配伍"]}
        if card["加减取舍"]:
            own.add(card["加减取舍"]["药名"])
        card["隔离字段"] = [field for field, text in face(card).items()
                         if field not in ("编号", "版本") and any(h in text for h in known | own)]


def diagnostic_face(card):
    return {k: v for k, v in face(card).items() if k not in card.get("隔离字段", ())}


def explanation(card):
    return {k: card[k] for k in ("编号", "版本", "组方思路", "配伍", "加减取舍", "尚待核实")}


def words(v):
    return isinstance(v, str) and bool(v.strip())


def valid_diagnosis(d, text, visible):
    selected = d.get("采用")
    evidence = d.get("原文证据")
    return (all(words(d.get(k)) for k in ("证候", "病机", "鉴别", "治法", "存疑"))
            and isinstance(evidence, list) and 1 <= len(evidence) <= 3
            and all(words(v) and v in text for v in evidence)
            and isinstance(selected, list) and len(selected) <= 2
            and all(isinstance(v, dict) and words(v.get("编号")) and v["编号"] in visible
                    and words(v.get("影响")) and words(v.get("原文依据")) and v["原文依据"] in text
                    for v in selected)
            and len({v["编号"] for v in selected}) == len(selected))


def valid_formula(f):
    pairs = f.get("遣药")
    return (all(words(f.get(k)) for k in ("组方思路", "方系类比", "加减取舍", "经验影响"))
            and isinstance(pairs, list) and 1 <= len(pairs) <= 18
            and all(isinstance(p, list) and len(p) == 2 and all(words(t) for t in p)
                    and len(p[0]) <= 10 and not any(ch.isdigit() for ch in p[0]) for p in pairs)
            and len({p[0] for p in pairs}) == len(pairs))


def consult(llm, obs, cards, *, reference=None, blind_diagnosis=False):
    visible = {} if blind_diagnosis else {v["编号"]: v for v in cards}
    first = {"主治": obs.text, "辨证札记": [diagnostic_face(v) for v in visible.values()]}
    d = ask(llm, DIAGNOSE, first, "pattern")
    record = {"初读": digest(first), "辨证立法": d, "组方遣药": {}, "ok": False}
    if not valid_diagnosis(d, obs.text, visible):
        record["error"] = "invalid_diagnosis"
        return record
    chosen = [visible[v["编号"]] for v in d["采用"]]
    final = {"主治": obs.text, "辨证立法": d, "已选札记": [explanation(v) for v in chosen]}
    if reference:
        final["参考"] = reference
    recipe = ask(llm, FORMULATE, final, "formulate")
    record.update({"复读": digest(final), "组方遣药": recipe, "ok": valid_formula(recipe)})
    if not record["ok"]:
        record["error"] = "invalid_formula"
    return record


def herbs(record):
    return [p[0] for p in record["组方遣药"]["遣药"]] if record["ok"] else []
