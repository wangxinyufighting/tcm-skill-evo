from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_portable import predict
from portable_inputs import prepare
from test_case_scoped import data

from tcm_evo.caseskills import moments, motifs
from tcm_evo.caseskills import procedure_memory as mem
from tcm_evo.caseskills.unmapped import Unmapped


def test_frozen_transfer_expects_blank_queries_and_never_decodes_gold(tmp_path):
    past, future, signals, _ = data(tmp_path)
    rows = [Unmapped(c.cid, "test", (), "", c.vocabulary, c.text) for c in future]
    bank = motifs.compile_bank(past, rows, signals, None)
    bank.update(moments.compile_moments(past, rows, bank["id"]))
    # Blank Record.herbs raises, so a successful forecast also checks no gold was decoded.
    programs = {"base": mem.default("base"), "new": dict(mem.default("cross_1"), exceptions={"weak": "long3_1"})}
    bank["invalid"][0] = True
    result = predict(rows, bank, programs)
    for prediction in result.values():
        assert not prediction[rows[0].key]
        assert all(len(set(prediction[c.key])) == 20 for c in rows[1:])
    for item in (replace(rows[0], cues=("keyword",)), replace(rows[0], target="1 2 3")):
        with pytest.raises(ValueError, match="only held-out text"):
            predict([item, *rows[1:]], bank, programs)
    with pytest.raises(ValueError, match="self exposure"):
        prepare(past, [replace(rows[0], split="train")], rows, "pooled")
    with pytest.raises(ValueError, match="training rows"):
        prepare([replace(past[0], split="test"), *past[1:]], [], rows, "original")
