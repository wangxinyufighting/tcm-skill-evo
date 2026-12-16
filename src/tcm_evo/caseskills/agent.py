"""One frozen free Magpie model across all LLM arms. No cloud fallback."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from ..io import atomic_text
from ..llm.client import LLMClient

URL = "http://127.0.0.1:3425/v1"
MODEL = "workbuddy-ai/deepseek-v4.1-flash"


def magpie(cache: Path, workers=4, effort="none") -> LLMClient:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(URL + "/models", timeout=10) as response:
        models = json.load(response)["data"]
    if not any(m["id"] == MODEL and m.get("free") is True for m in models):
        raise RuntimeError(f"Magpie has not confirmed free access to {MODEL}")
    cfg = SimpleNamespace(base_url=URL, model=MODEL, workers=workers, max_tokens=8192,
                          timeout=180, retries=5, api_key_env="MAGPIE_API_KEY",
                          reasoning_effort=effort, input_cost_per_million=0,
                          output_cost_per_million=0, strip_fences=True)
    return LLMClient(cfg, cache)


def checkpoint(path: Path, state: dict):
    """Keep insertion order for future prompt JSON. Protocol digests remain canonical."""
    atomic_text(path, json.dumps(state, ensure_ascii=False, allow_nan=False, indent=2)+"\n")


def request(client, role, data, task):
    messages = [{"role": "system", "content": role},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}]
    return client.chat_json(messages, temperature=0, sample_key="deterministic", task=task)


PREDICT = """这是中药方书的离线标签排序研究。只根据给出的症状和可选的历史证据，预测原数据中最可能出现的20个不同单味中药名，按命中概率从高到低排列，前5尤其重要。考虑多种常见证型和古方用药习惯。不要输出剂量、用法、炮制、方剂名或解释。只返回JSON对象 {"rank":["药名", ...]}。"""


def forecast(client, cues, evidence=None):
    payload = {"症状": cues}
    if evidence:
        payload["历史证据"] = evidence
    result = request(client, PREDICT, payload, "rank")
    names = result.data.get("rank")
    if not result.ok or not isinstance(names, list) or not 1 <= len(names) <= 20:
        return []
    if not all(isinstance(h, str) and h.strip() for h in names):
        return []
    # OOV strings occupy their predicted rank and count as misses.
    return list(dict.fromkeys(h.strip() for h in names))
