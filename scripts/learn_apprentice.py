"""Run the historical PTM exercise with Magpie's free model."""
from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from tcm_evo.apprentice import cases, consult, stream


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pilot", action="store_true", help="Replay the exploratory shared-pair criterion")
    p.add_argument("--stop", type=int, choices=range(1, cases.BLOCKS+1))
    opt = p.parse_args()
    batches, _ = cases.cohort()
    agent = consult.client(opt.out / "learning.sqlite", opt.workers)
    try:
        stream.learn(batches, agent, opt.out / ("shared" if opt.pilot else "lessons"),
                     stop=opt.stop, pilot=opt.pilot)
        print(agent.usage_snapshot())
    finally:
        agent.close()


if __name__ == "__main__":
    main()
