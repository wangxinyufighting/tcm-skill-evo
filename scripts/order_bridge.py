"""Repeat the five PTM trials with two changes to operation display order only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from hba_cases import freeze
from learn_bridge import DOCS, ROOT, STUDIES, bridge, domains, magpie, make, materialize
from lock_bridge import export, inspect

from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest, read_json

ORDERS = ("reverse", "shuffle")
FOLDS = tuple(s for s in STUDIES if s.isdigit())
RUN = ROOT / "order"
PAPER = DOCS / "order"


def reorder(info, ordering):
    keys = info["操作顺序"]
    if len(keys) != len(set(keys)) or set(keys) != set(bridge.ACTIONS) or ordering not in ORDERS:
        raise ValueError("unknown operation or order")
    order = keys[::-1] if ordering == "reverse" else sorted(keys, key=lambda k: digest(["PTM-2049", k]))
    changed = dict(info, 操作顺序=order)
    if "整体" in info:
        # Keep each operation's feedback aligned. Previously generated rules go last, as before.
        table = info["整体"]
        changed["整体"] = {k: table[k] for k in order+[k for k in table if k not in order]}
        bands = {}
        for key, stats in info["条件实测"].items():
            by_key = dict(zip(keys, stats["前五"], strict=True))
            bands[key] = dict(stats, 前五=[by_key[k] for k in order])
        changed["条件实测"] = bands
    return changed


class Display:
    def __init__(self, client, ordering):
        self.client = client
        self.ordering = ordering

    def chat_json(self, messages, **kwargs):
        info = reorder(json.loads(messages[-1]["content"]), self.ordering)
        user = dict(messages[-1], content=json.dumps(info, ensure_ascii=False, separators=(",", ":")))
        return self.client.chat_json([*messages[:-1], user], **kwargs)


def run(out, client):
    source = read_json(DOCS / "lock.json")
    if digest(source) != read_json(DOCS / "forecasts.json")["lock"]:
        raise ValueError("missing primary registration")
    code = digest(Path(__file__).read_text(encoding="utf8"))
    contents = {}
    parent = read_json(DOCS.parent / "procedure/lock.json")
    for study in FOLDS:
        contents[study] = {}
        for domain in domains(study):
            rows, bank = make(study, domain, "practice")
            meta = materialize(study, domain, "practice", rows, bank)
            main = source["studies"][study][domain]
            if digest(meta) != main["inputs"]:
                raise ValueError("different treatment inputs")
            contents[study][domain] = {}
            for order in ORDERS:
                dest = out / order / study / domain
                freeze(dest / "condition.json", {"order": order, "source": digest(source), "code": code})
                for channel in bridge.CHANNELS:
                    state = bridge.run(rows, bank, dest / channel, Display(client, order),
                                       domain=domain, channel=channel)
                    control = read_json(ROOT / study / domain / channel / "state.json")
                    for a, b in zip(state["history"], control["history"], strict=True):
                        if any(a["effects"][k] != b["effects"][k] for k in bridge.ACTIONS):
                            raise ValueError("changed action effect")
                    print(study, domain, order, channel, [d["selected"] for d in state["decisions"]],
                          client.usage_snapshot(), flush=True)
                entry = inspect(out / order, study, domain, parent)
                for k in ("inputs", "partition", "grid"):
                    if main[k] != entry[k]:
                        raise ValueError("changed fixed controls")
                contents[study][domain][order] = entry
    return {"source": digest(source), "script": code, "studies": contents}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path)
    p.add_argument("--docs", type=Path, default=PAPER)
    a = p.parse_args()
    if a.replay and a.replay.exists() and any(a.replay.iterdir()):
        p.error("expected empty replay directory")
    client = Replay(a.docs / "answers.json") if a.replay else magpie(RUN / "learning.sqlite", workers=1)
    try:
        lock = run(a.replay or RUN, client)
        if a.replay:
            if lock != read_json(a.docs / "lock.json"):
                raise ValueError("replay mismatch")
            freeze(a.docs / "audit.json", {"lock": digest(lock), **client.usage_snapshot()})
        else:
            export(RUN, a.docs)
            freeze(a.docs / "lock.json", lock)
        print("verified", digest(lock))
    finally:
        client.close()


if __name__ == "__main__":
    main()
