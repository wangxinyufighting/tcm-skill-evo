"""Propose slot-specific reading edits with Magpie's free DeepSeek or deterministic replay."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from motif_cases import ALL, DOCS, ROOT, build

from tcm_evo.caseskills import slot_edits
from tcm_evo.caseskills.agent import magpie
from tcm_evo.caseskills.replay import Replay
from tcm_evo.io import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--studies", nargs="+", choices=ALL, default=ALL)
    p.add_argument("--replay", type=Path, help="fresh offline target directory")
    p.add_argument("--answers", type=Path, default=DOCS / "answers.json")
    args = p.parse_args()
    target = args.replay or ROOT
    if args.replay and target.exists() and any(target.iterdir()):
        p.error("replay requires an empty directory")
    client = Replay(args.answers) if args.replay else magpie(ROOT / "learning.sqlite", workers=1)
    try:
        for study in args.studies:
            rows, bank = build(study, "practice")
            for key in ("shown", "hidden"):
                library = slot_edits.run(rows, bank, target / study / key, client, hidden=key == "hidden")
                print(study, key, digest(library), [len(v) for v in library["proposals"]], flush=True)
            print(client.usage_snapshot(), flush=True)
    finally:
        if not args.replay:
            client.close()


if __name__ == "__main__":
    main()
