"""Separate worked cases from aggregate feedback without modifying the frozen procedure runner."""
from __future__ import annotations

import json
from pathlib import Path

from ..io import digest, read_json, save_json
from . import procedure_memory as mem

ARMS = ("table", "examples")
COMMON = {"任务", "情形", "可选操作", "轮次", "以往自行提出"}
TABLE = {"分组规模", "操作实测", "技能实测", "晋升记录"}
EXAMPLES = {"换位案例"}


def redact(messages, arm):
    if arm not in ARMS or len(messages) != 2 or messages[0] != {"role": "system", "content": mem.PROMPT}:
        raise ValueError("unexpected feedback request")
    packet = json.loads(messages[1]["content"])
    if messages[1]["role"] != "user" or packet.keys() != COMMON | TABLE | EXAMPLES:
        raise ValueError("changed feedback keys")
    omit = TABLE if arm == "examples" else EXAMPLES
    kept = {k: v for k, v in packet.items() if k not in omit}
    return [messages[0], {"role": "user", "content": json.dumps(kept, ensure_ascii=False, separators=(",", ":"))}]


class Channel:
    def __init__(self, client, arm):
        if arm not in ARMS:
            raise ValueError("unknown intervention")
        self.client = client
        self.arm = arm

    def chat_json(self, messages, **kwargs):
        return self.client.chat_json(redact(messages, self.arm), **kwargs)


def run(rows, bank, out, client, *, domain, arm):
    """Bind the intervention to the run directory before opening its state.

    The parent saves the complete post-reveal packet locally for auditing.
    Only its redacted copy reaches the client or the offline request matcher.
    """
    filtered = Channel(client, arm)
    config = {"arm": arm, "domain": domain, "algorithm": digest(Path(__file__).read_text(encoding="utf8"))}
    record = out / "channel.json"
    if record.exists():
        if read_json(record) != config:
            raise ValueError("changed intervention")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("unbound study")
        save_json(record, config)
    return mem.run(rows, bank, out, filtered, domain=domain)
