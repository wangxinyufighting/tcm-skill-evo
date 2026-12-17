"""Re-examine competing interpretations using only the next PTM training windows."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.apprentice import consult, reread

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Root of the four-round study")
    p.add_argument("--work", type=Path, required=True, help="Separate directory for the next reading exercise")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--replay", action="store_true", help="Rebuild from the cache in --work into a temporary folder")
    args = p.parse_args()
    cache = args.work / "reading.sqlite"
    if args.replay:
        import tempfile

        from replay_apprentice import Replay

        from tcm_evo.io import read_json

        with tempfile.TemporaryDirectory() as tmp, closing(Replay(cache)) as agent:
            _, _, state = reread.follow(agent, args.out, Path(tmp))
            if state != read_json(args.work / "state.json"):
                raise ValueError("different state")
            print("matched reading exercise", agent.calls)
    else:
        with closing(consult.client(cache, args.workers)) as agent:
            reread.follow(agent, args.out, args.work)
