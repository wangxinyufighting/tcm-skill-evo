from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from repeat_cases import evidence
from test_case_procedure import Clerk
from test_case_readings import Checked
from test_case_repeat import example_bank

from tcm_evo.caseskills import feedback_channels as fc
from tcm_evo.caseskills.reading_stream import schedule
from tcm_evo.llm.client import LLMTransportError


@pytest.mark.parametrize("arm", fc.ARMS)
def test_client_sees_only_selected_experience(tmp_path, arm):
    past, rows, raw = example_bank()
    batches = schedule(rows, 6)
    guard = {i: tmp_path / "full/rollouts" / f"{j:02d}.json" for j, ids in enumerate(batches) for i in ids}
    guarded = [Checked(row, guard[i]) for i, row in enumerate(rows)]

    def run(group, name, client, channel=arm):
        return fc.run(group, evidence(past, group, raw), tmp_path / name, client, domain="repeat", arm=channel)

    client = Clerk("repeat")
    state = run(guarded, "full", client)
    assert len(client.calls) == 2
    for system, user in client.calls:
        assert system["content"] == fc.mem.PROMPT
        allowed = fc.TABLE if arm == "table" else fc.EXAMPLES
        assert set(json.loads(user["content"])) == fc.COMMON | allowed
    with pytest.raises(ValueError, match="changed intervention"):
        run(guarded, "full", client, next(k for k in fc.ARMS if k != arm))
    with pytest.raises(LLMTransportError):
        run(rows, "restart", Clerk("repeat", fail=True))
    retry = Clerk("repeat")
    assert run(rows, "restart", retry) == state
    assert retry.calls == client.calls[1:]
    assert (tmp_path / "restart/state.json").read_bytes() == (tmp_path / "full/state.json").read_bytes()
    changed = list(rows)
    for i in batches[2]:
        changed[i] = replace(changed[i], target="3 5 9 12")
    other = Clerk("repeat")
    run(changed, "other", other)
    assert other.calls[0] == client.calls[0]
    for i in range(3):
        name = f"rollouts/{i:02d}.json"
        assert (tmp_path / "other" / name).read_bytes() == (tmp_path / "full" / name).read_bytes()
    for wrong in ([rows[0], *past[1:]], [replace(past[0], split="valid"), *past[1:]]):
        with pytest.raises(ValueError):
            evidence(wrong, rows, raw)
    with pytest.raises(ValueError):
        run([replace(rows[0], split="test"), *rows[1:]], "test", client)


def test_reject_unknown_payload_fields():
    spec = [{"role": "system", "content": fc.mem.PROMPT}, {"role": "user", "content": "{}"}]
    with pytest.raises(ValueError, match="feedback keys"):
        fc.redact(spec, "table")
    with pytest.raises(ValueError):
        fc.redact(spec, "other")
