"""Learn new case programs via free Magpie DeepSeek or exact, local, zero-network replay."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from outpatient_history import DOCS, ROOT, o, stored

from tcm_evo.caseskills import outpatient_stream as stream
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import read_json


def source(rows, i):
    data, stamp = stored(rows, str(i))
    if read_json(DOCS / "evidence.json")["windows"][i]["signals"] != stamp:
        raise ValueError("different training evidence")
    return data, stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    folder = args.replay or ROOT / "trials"
    if args.replay and folder.exists() and any(folder.iterdir()):
        parser.error("use an empty replay directory")
    client = Replay(DOCS / "answers.json") if args.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        _, windows = o.schedule(o.load("train"))
        for mode in stream.MODES:
            state = stream.run(windows, source, folder / mode, client, mode)
            print(mode, [len(v) for v in state["offers"]], [v["selected"] for v in state["choices"]],
                  client.usage_snapshot(), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
