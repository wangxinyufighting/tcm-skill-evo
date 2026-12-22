from __future__ import annotations

import json
import pathlib
import sys
import threading
import time
import urllib.error

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runs/route2_teachability"))
sys.path.insert(0, str(ROOT / "src"))

import run_route2_teachability as route2
from rskill.data import HerbNormalizer
from rskill.schema import MemoryRecord
from rskill.llm import ENDPOINT_OPENCODE_GO, RSkillLLMClient
from concurrent.futures import ThreadPoolExecutor


def _card(cid: str, title: str) -> str:
    return f"### [{cid}] {title}\n適用表現：咳嗽遇冷加重。\n鑑別邊界：痰少咽癢。\n方義配伍：宣肺化痰，佐以健脾。\n隨證加減：痰多時加半夏。\n避藥：避免照搬固定處方。"


def test_projection_discards_hidden_rationales_and_all_prompts_are_counterfactually_invariant():
    base = {"case_id": "v1", "text_key": "k1", "text": "咳嗽遇冷加重，咽癢。", "gold_herbs": ["黃芪"],
            "syndrome": ["肺脾氣虛"], "treatment": ["益氣健脾"], "formula": ["補中益氣湯"]}
    altered = {**base, "gold_herbs": ["大黃"], "syndrome": ["肝火上炎"], "treatment": ["清熱瀉火"], "formula": ["龍膽瀉肝湯"]}
    v1 = route2.validation_projection([base])[0]
    v2 = route2.validation_projection([altered])[0]
    assert v1 == v2 == {"case_id": "v1", "text_key": "k1", "text": base["text"]}
    cards = {"C01": _card("C01", "風痰咳嗽卡"), "C02": _card("C02", "脾虛咳嗽卡")}
    casebook = [MemoryRecord(f"t{i}", f"訓練病歷{i}", f"tk{i}", "", ("黃芪", "白朮")) for i in range(25)]
    def prompts(val):
        return {
            "zero_shot": route2.build_prompt("zero_shot", val),
            "expel_insights": route2.build_prompt("expel_insights", val, insights="- 風寒咳嗽辨證時關注舌脈。"),
            "casebook_25": route2.build_prompt("casebook_25", val, prototypes=casebook),
            "archskill_cardtext": route2.build_prompt("archskill_cardtext", val, cards=cards, card_ids=["C01", "C02"]),
            "archskill_centroid": route2.build_prompt("archskill_centroid", val, cards=cards, card_ids=["C01", "C02"]),
        }
    p1, p2 = prompts(v1), prompts(v2)
    assert p1 == p2
    assert set(p1) == set(route2.ARMS)
    for messages in p1.values():
        encoded = json.dumps(messages, ensure_ascii=False).encode("utf-8")
        assert b"????" not in encoded and "\ufffd" not in encoded.decode("utf-8")
        assert "肝火上炎" not in encoded.decode("utf-8") and "清熱瀉火" not in encoded.decode("utf-8")
    assert _card("C01", "風痰咳嗽卡") in p1["archskill_cardtext"][-1]["content"]
    assert _card("C01", "風痰咳嗽卡") in p1["archskill_centroid"][-1]["content"]


def test_card_only_tfidf_fits_only_complete_card_bodies_and_ties_are_stable():
    train_sentinel = "病例文本絕不應進入技能卡索引"
    cards = {"C02": _card("C02", "咳嗽卡二"), "C01": _card("C01", "咳嗽卡一")}
    vectorizer, ids, matrix, audit = route2.card_only_index(cards)
    assert ids == ["C01", "C02"]
    assert matrix.shape[0] == 2
    assert train_sentinel not in "\n".join(cards.values())
    assert audit["fit_inputs"] == "card-only text; no training cases"
    assert route2.route_card_only(vectorizer, ids, matrix, "完全未命中詞") == ["C01", "C02"]


def test_card_readers_share_prompt_shape_and_never_receive_centroid_training_or_d0_material():
    marker = "D0_PRIVATE_SENTINEL_TRAIN_CASE"
    cards = {"C01": _card("C01", "技能卡一"), "C02": _card("C02", "技能卡二")}
    val = {"case_id": "v", "text_key": "vk", "text": "目前病情病歷文字"}
    p_card = route2.build_prompt("archskill_cardtext", val, cards=cards, card_ids=["C01", "C02"])
    # The synthetic centroid index contains card identity only; the student API accepts only the selected full cards and x.
    p_centroid = route2.build_prompt("archskill_centroid", val, cards=cards, card_ids=["C01", "C02"])
    assert p_card == p_centroid
    assert marker not in json.dumps(p_centroid, ensure_ascii=False)
    assert "D0_PRIVATE_SENTINEL_TRAIN_CASE" not in p_centroid[-1]["content"]


def test_secure_transport_pins_endpoint_auth_and_session_and_blocks_redirect(monkeypatch):
    captured = {}
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def geturl(self): return captured["url"]
        def read(self): return b'{"choices": []}'
    class Opener:
        def open(self, req, timeout):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            return Response()
    monkeypatch.setattr(route2.urllib.request, "build_opener", lambda *args: Opener())
    go = route2.secure_transport(route2.ENDPOINT_OPENCODE_GO, "ses_" + "a" * 32)
    assert tuple(route2.MODELS)==("qwen3.8-flash","glm-5.3-flash","claude-haiku-5-5")
    assert all(v[0]==ENDPOINT_OPENCODE_GO and v[1]==m for m,v in route2.MODELS.items())
    for model in (*route2.MODELS,"gpt-5.6-luna"):
        go({"model":model,"temperature":0.0,"reasoning_effort":"none"}, "secret-in-memory")
    assert captured["url"] == "https://opencode.ai/zen/go/v1/chat/completions"
    assert captured["headers"]["X-opencode-session"] == "ses_" + "a" * 32
    assert captured["headers"]["Authorization"] == "Bearer secret-in-memory"
    with pytest.raises(ValueError):
        route2.secure_transport("magpie_workbuddy","unused")
    with pytest.raises(ValueError):
        go({"model":"workbuddy-ai/hy4flash-free","temperature":0.0,"reasoning_effort":"none"}, "key")
    with pytest.raises(ValueError):
        go({"model":"claude-haiku-5-5","temperature":0.0,"reasoning_effort":"none"},"")
    with pytest.raises(ValueError):
        route2.secure_transport(ENDPOINT_OPENCODE_GO,"bad-session")({"model":"claude-haiku-5-5"},"k")
    with pytest.raises(urllib.error.HTTPError):
        req = route2.urllib.request.Request("https://opencode.ai/zen/go/v1/chat/completions")
        route2.NoRedirect().redirect_request(req, None, 302, "Found", {}, "https://attacker.invalid/")


def test_barrier_blocks_gold_loader_before_lock_and_detects_file_mutation(tmp_path):
    expected = {doc: {f"{doc}-{i}": f"key-{doc}-{i}" for i in range(100)} for doc in route2.DOCTORS}
    called = False
    def gold_loader():
        nonlocal called
        called = True
        return {}
    with pytest.raises(FileNotFoundError):
        route2.run_phase2b(tmp_path, expected, gold_loader, route2.CostLedger(), [], mock=True)
    assert called is False
    for model in route2.MODELS:
        for arm in route2.ARMS:
            for doc in route2.DOCTORS:
                rows = [{"case_id": cid, "text_key": key, "herbs": ["黃芪"]} for cid, key in expected[doc].items()]
                route2.write_prediction_group(route2.prediction_path(tmp_path, model, arm, doc), rows, expected[doc])
    barrier = route2.make_barrier(tmp_path, expected)
    assert len(barrier["files"]) == 45
    assert sum("claude-haiku-5-5" in k for k in barrier["files"])==15
    assert not any("hy4" in k for k in barrier["files"])
    target=tmp_path/"prediction_barrier.json"
    original=target.read_bytes()
    retired=json.loads(original)
    retired["models"][-1]="hy4flash-free"
    target.write_text(json.dumps(retired),encoding="utf-8")
    with pytest.raises(ValueError):
        route2.run_phase2b(tmp_path,expected,gold_loader,route2.CostLedger(),[],mock=True)
    assert not called
    target.write_bytes(original)
    path = route2.prediction_path(tmp_path, next(iter(route2.MODELS)), route2.ARMS[0], route2.DOCTORS[0])
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        route2.verify_prediction_barrier(tmp_path, expected)


def test_prediction_group_and_barrier_are_non_overwriting_and_strict_utf8(tmp_path):
    target = tmp_path / "group.jsonl"
    expected = {f"id{i}": f"key{i}" for i in range(100)}
    rows = [{"case_id": cid, "text_key": key} for cid, key in expected.items()]
    route2.write_prediction_group(target, rows, expected)
    before = target.read_bytes()
    changed = [{"case_id": cid, "text_key": key, "new": True} for cid, key in expected.items()]
    route2.write_prediction_group(target, changed, expected)
    assert target.read_bytes() == before
    with pytest.raises(FileExistsError):
        route2.exclusive_atomic_write(target, b"corruption")
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b'{"herbs": "\xff"}\n')
    with pytest.raises(UnicodeDecodeError):
        route2.read_jsonl(bad)


def test_covariance_definition_and_holm_hypothesis_deduplication():
    norm = HerbNormalizer()
    rows = [{"herbs": ["黃芪", "白朮", "茯苓"]}, {"herbs": ["白朮", "甘草"]}]
    assert route2.cov_at_5(rows, {"黃芪", "白朮", "茯苓", "甘草"}, norm) == 1.0
    p = route2.unique_holm({"H1": 0.01, "H2": 0.04, "H3": 0.01})
    assert len(p) == 3 and p["H1"] == p["H3"]


def test_judge_workers_are_bounded_deterministic_and_resume_only_missing_cases(tmp_path):
    expected_ids = [f"case-{i:03d}" for i in range(100)]
    gold = {cid: {"doctor_id": "108635", "syndrome": ["肺脾氣虛"], "treatment": ["益氣健脾"]} for cid in expected_ids}
    predictions = [{"case_id": cid, "text_key": f"key-{i:03d}", "syndrome": ["肺脾氣虛"], "treatment": ["益氣健脾"]}
                   for i, cid in enumerate(expected_ids)]
    class ConcurrentJudge:
        def __init__(self):
            self.active = 0; self.peak = 0; self.calls = 0; self.lock = threading.Lock()
        def judge(self, case_id, field_name, pred_terms, gold_terms):
            with self.lock:
                self.active += 1; self.peak = max(self.peak, self.active); self.calls += 1
            time.sleep(0.004 if case_id.endswith("000") else 0.001)
            with self.lock: self.active -= 1
            return {"ok": True, "equivalent": True, "score": 0.75 if field_name == "syndrome" else 0.5,
                    "matched_gold_count": 1, "reason": "synthetic"}
    serial_judge = ConcurrentJudge()
    parallel_judge = ConcurrentJudge()
    serial_root, parallel_root = tmp_path / "serial", tmp_path / "parallel"
    route2.judge_rows(serial_root, gold, model="deepseek", arm="baseline", doc="108635", predictions=predictions,
                      judge=serial_judge, judge_workers=1)
    route2.judge_rows(parallel_root, gold, model="deepseek", arm="baseline", doc="108635", predictions=predictions,
                      judge=parallel_judge, judge_workers=4)
    assert serial_judge.peak == 1
    assert 2 <= parallel_judge.peak <= 4
    serial_file = serial_root / "judge/deepseek/baseline/108635.json"
    parallel_file = parallel_root / "judge/deepseek/baseline/108635.json"
    assert serial_file.read_bytes() == parallel_file.read_bytes()
    def cp_bytes(root):
        return {p.name: p.read_bytes() for p in (root / "judge/deepseek/baseline").glob(".*.json")}
    assert cp_bytes(serial_root) == cp_bytes(parallel_root)

    # Simulate interruption before the group summary; 99 case checkpoints resume and one missing case runs twice.
    restart_root = tmp_path / "restart"
    checker = ConcurrentJudge()
    route2.judge_rows(restart_root, gold, model="deepseek", arm="baseline", doc="108635", predictions=predictions,
                      judge=checker, judge_workers=4)
    dest = restart_root / "judge/deepseek/baseline/108635.json"
    original = dest.read_bytes(); dest.unlink()
    one_cp = next((restart_root / "judge/deepseek/baseline").glob(".*.json"))
    one_cp.unlink()
    resume_judge = ConcurrentJudge()
    route2.judge_rows(restart_root, gold, model="deepseek", arm="baseline", doc="108635", predictions=predictions,
                      judge=resume_judge, judge_workers=4)
    assert resume_judge.calls == 2
    assert dest.read_bytes() == original
    with pytest.raises(ValueError, match="between 1 and 20"):
        route2.judge_rows(tmp_path / "bad", gold, model="deepseek", arm="baseline", doc="108635",
                          predictions=predictions, judge=ConcurrentJudge(), judge_workers=21)


def test_rskill_client_cache_ledger_and_two_key_rotation_under_concurrency(tmp_path):
    lock = threading.Lock(); active = 0; peak = 0; seen_keys = []
    def transport(payload, key):
        nonlocal active, peak
        with lock:
            active += 1; peak = max(peak, active); seen_keys.append(key)
        time.sleep(0.01)
        with lock: active -= 1
        return {"model": payload["model"], "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}
    ledger = route2.CostLedger()
    client = RSkillLLMClient(endpoint_id=ENDPOINT_OPENCODE_GO, base_url="https://opencode.ai/zen/go/v1", model="synthetic",
                             api_keys=["k-a", "k-b"], cache_path=tmp_path / "cache.sqlite", max_retries=0, max_live_calls=20,
                             ledger=ledger, transport=transport, session_id="ses_" + "b" * 32, extra_body={"reasoning_effort": "none"})
    try:
        jobs = [(f"sample-{i}", [{"role": "user", "content": f"prompt-{i}"}]) for i in range(4)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            first = list(pool.map(lambda x: client.chat_json(x[1], sample_id=x[0], temperature=0.0, max_tokens=256), jobs))
        cached = client.chat_json(jobs[0][1], sample_id=jobs[0][0], temperature=0.0, max_tokens=256)
        assert all(x.ok and not x.cached for x in first)
        assert cached.ok and cached.cached
        assert 2 <= peak <= 4
        assert sorted(client.key_pool.stats()["usage_by_slot"].values()) == [2, 2]
        assert set(seen_keys) == {"k-a", "k-b"}
        totals = ledger.summary()["totals"]
        assert totals["live_calls"] == 4 and totals["cache_hits"] == 1 and totals["calls"] == 5
    finally:
        client.close()


def test_mock_runs_complete_synthetic_2a_and_prioritized_2b_without_real_io(tmp_path):
    result = route2.run_mock_pipeline(tmp_path)
    assert result["groups"] == 45
    assert result["prediction_rows"] == 4500
    assert result["priority1_cases"] == 1800
    assert result["priority2_cases"] == 2700
    assert result["reads_real_data"] is False
    assert result["reads_real_gold"] is False
    assert result["reads_credentials"] is False
    assert result["network_calls"] == 0
    assert result["additional_cases"] == 1800
    required=[x for x in (tmp_path/"judge").glob("*/*/[0-9]*.json") if x.parent.name not in ("casebook_25","archskill_cardtext")]
    predictions=list((tmp_path/"preds").glob("*/*/*.jsonl"))
    assert len(required)==len(predictions)==45
    judges=list((tmp_path/"judge").glob("*/*/[0-9]*.json"))
    assert len(judges)==63
    frozen=judges+predictions+[tmp_path/"prediction_barrier.json",
        tmp_path/"audit/priority1_complete.json",tmp_path/"audit/priority2_complete.json"]
    original={p:(p.stat().st_mtime_ns,p.read_bytes()) for p in frozen}
    assert route2.run_mock_pipeline(tmp_path,judge_workers=16)==result
    assert all((p.stat().st_mtime_ns,p.read_bytes())==x for p,x in original.items())
    predictions[0].write_bytes(predictions[0].read_bytes().replace(b'"prompt_tokens":',b'"prompt_tokens": ',1))
    with pytest.raises(ValueError,match="hash"):
        route2.run_mock_pipeline(tmp_path,judge_workers=8)
    assert (tmp_path/"prediction_barrier.json").read_bytes()==original[tmp_path/"prediction_barrier.json"][1]


def test_three_students_overlap_with_shared_rotation_ledger_and_readonly_resume(tmp_path,monkeypatch):
    import collections
    import sqlite3
    import contextlib
    monkeypatch.setattr(route2,"DOCTORS",("108635",))
    monkeypatch.setattr(route2,"ARMS",("zero_shot",))
    prepared = {"108635":{"val":[{"case_id":f"c{i}","text_key":f"k{i}","text":f"咳嗽{i}"} for i in range(100)],
                         "cards":{},"casebook":[],"insights":""}}
    active = collections.Counter()
    peak = collections.Counter()
    calls = collections.Counter()
    key_counts = collections.Counter()
    go_peak = models_peak = 0
    synchronized = threading.Barrier(6,timeout=15)
    admitted = 0
    lock = threading.Lock()
    def fake(endpoint,session):
        def post(payload,key):
            nonlocal go_peak, models_peak, admitted
            name = payload["model"].split("/")[-1]
            assert payload["temperature"]==0 and payload["max_tokens"]==1024 and payload["reasoning_effort"]=="none"
            assert key in ("a","b") and endpoint==ENDPOINT_OPENCODE_GO
            with lock:
                active[name]+=1
                calls[name]+=1
                key_counts[key]+=1
                peak[name]=max(peak[name],active[name])
                models_peak=max(models_peak,sum(v>0 for v in active.values()))
                go_peak=max(go_peak,sum(active.values()))
                admitted += 1
                first = admitted<=6
            if first:
                synchronized.wait()
            elif admitted<60:
                time.sleep(.008)
            with lock:
                active[name]-=1
            data = {"syndrome":["痰湿"],"treatment":["化痰"],"formula":"二陈汤","herbs":["半夏","陈皮"],"reasoning":"化痰，理气。"}
            return {"choices":[{"finish_reason":"stop","message":{"content":json.dumps(data)}}],
                    "usage":{"prompt_tokens":5,"completion_tokens":4,"completion_tokens_details":{"reasoning_tokens":3}}}
        return post
    monkeypatch.setattr(route2,"secure_transport",fake)
    left = tmp_path/"parallel"
    right = tmp_path/"serial"
    result = route2.run_phase2a(left,prepared,route2.CostLedger(),["a","b"])
    assert result["ledger"]["totals"]["http_attempts"] == 300
    assert result["traffic"]["model_peaks"] == peak
    assert set(peak)==set(route2.MODELS) and all(2<=v<=3 for v in peak.values())
    assert go_peak == result["traffic"]["go_peak"] == 6 and models_peak == result["traffic"]["active_models_peak"] == 3
    assert key_counts == {"a":150,"b":150}
    log = left/"logs/request_metadata.jsonl"
    events = [json.loads(x) for x in log.read_bytes().splitlines()]
    assert len(events)==len({x["sample_hash"] for x in events})==300
    assert all(x["success"] and x["reasoning_tokens"]==3 and x["http_attempts"]==1 for x in events)
    assert result["ledger"]["totals"]["reasoning_tokens"]==900
    control = route2.run_phase2a(right,prepared,route2.CostLedger(),["a","b"],serial=True)
    assert control["traffic"]["active_models_peak"]==1
    for m in route2.MODELS:
        path=route2.prediction_path(left,m,"zero_shot","108635")
        assert path.read_bytes()==route2.prediction_path(right,m,"zero_shot","108635").read_bytes()
        with contextlib.closing(sqlite3.connect(left/"cache"/(m+".sqlite"))) as con:
            assert con.execute("PRAGMA integrity_check").fetchone()==("ok",)
            assert con.execute("select count(*) from responses").fetchone()==(100,)
            assert con.execute("select distinct endpoint_id from responses").fetchall()==[(ENDPOINT_OPENCODE_GO,)]
            if m=="claude-haiku-5-5":
                item = prepared["108635"]["val"][0]
                prompt = route2.build_prompt("zero_shot",item)
                sid=f"route2:{m}:zero_shot:108635:c0:{route2.canonical_hash(prompt)}:predict:max1024:temp0:reasoningnone:v1"
                key = RSkillLLMClient.make_cache_key(m,prompt,sid,endpoint_id=ENDPOINT_OPENCODE_GO)
                assert con.execute("SELECT COUNT(*) FROM responses WHERE key=?",(key,)).fetchone()==(1,)
    # Interrupted synthetic group with 99 checkpoints and the last response in SQLite only.
    path = route2.prediction_path(left,"qwen3.8-flash","zero_shot","108635")
    path.unlink()
    route2.checkpoint_path(left,"qwen3.8-flash","zero_shot","108635","c99").unlink()
    old = {p:p.read_bytes() for p in (left/"checkpoints").rglob("*.json")}
    resumed = route2.run_phase2a(left,prepared,route2.CostLedger(),["a","b"])
    assert resumed["completed_from_checkpoints"]==99 and resumed["skipped_groups"]==2
    assert resumed["ledger"]["totals"]["cache_hits"]==1 and resumed["live_requests"]==0
    assert all(p.read_bytes()==b for p,b in old.items())
    assert sum(calls.values())==600 and len(log.read_bytes().splitlines())==301
    rerun = route2.run_phase2a(left,prepared,route2.CostLedger(),["a","b"])
    assert rerun["skipped_groups"]==3 and len(log.read_bytes().splitlines())==301
    assert not rerun["ledger"]["totals"]["calls"]


def test_repeated_go_429_reduces_three_students_to_four_total():
    control = route2.Traffic(["a","b"],cooldown=0.02)
    def limited(p,k):
        raise urllib.error.HTTPError("https://opencode.ai/zen/go/v1",429,"x",{},None)
    for model in ("qwen","glm"):
        with pytest.raises(urllib.error.HTTPError):
            control.wrap(model,ENDPOINT_OPENCODE_GO,limited)({},"key")
    assert control.reduced and control.n429==2 and control.until>time.monotonic()
    with pytest.raises(ValueError):
        control.wrap("hy","magpie_workbuddy",lambda p,k:"wrong")
    end=control.until
    sync=threading.Barrier(4,timeout=5)
    seen=[]
    def post(p,k):
        seen.append(time.monotonic())
        if len(seen)<=4:
            sync.wait()
        return {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda m:control.wrap(m,ENDPOINT_OPENCODE_GO,post)({},"key"),list(route2.MODELS)*3))
    assert min(seen)>=end and control.go_peak==4
    assert set(control.peaks).issuperset(route2.MODELS)


def test_retry_preserves_original_material_and_prose_and_rejects_truncation():
    from rskill.llm import LLMResponse
    class Fake:
        def __init__(self):
            self.calls=[]
        def chat_json(self,messages,**kwargs):
            self.calls.append((messages,kwargs))
            return LLMResponse(ok=True,finish_reason="length" if len(self.calls)==1 else "stop",
                               data={"herbs":[{"name":"白术"},{"herb":"甘草"},{"item":"桔梗"},{"title":"甘草"},{"x":"误入"}],
                                     "reasoning":"胸闷，咳嗽，咯痰。","formula":"二陈汤，加味。"})
    client=Fake()
    cards={"C01":_card("C01","气虚"),"C02":_card("C02","痰湿")}
    v,ids,m,_=route2.card_only_index(cards)
    row=route2.predict_one(client,"qwen3.8-flash","archskill_cardtext","108635",{"case_id":"c","text_key":"k","text":"咳嗽"},
                           {"card_vec":v,"card_ids":ids,"card_matrix":m,"cards":cards,"casebook":[],"insights":""},HerbNormalizer())
    assert row["retry_used"] and row["reasoning"]=="胸闷，咳嗽，咯痰。" and row["formula"]=="二陈汤，加味。"
    assert row["herbs"]==["白术","甘草","桔梗"]
    (first,k1),(second,k2)=client.calls
    assert [k1["max_tokens"],k2["max_tokens"]]==[1024,1536] and k2["sample_id"]==k1["sample_id"]+":jsonretry1:max1536"
    assert second[-1]["content"].startswith(first[-1]["content"])
    raw=second[-1]["content"].encode("utf-8")
    assert all(v.encode("utf-8") in raw for v in cards.values()) and b"??" not in raw and "精簡".encode("utf-8") in raw


def test_writer_lock_and_frozen_resume_fail_closed(tmp_path):
    with route2.writer(tmp_path):
        with pytest.raises(OSError):
            with route2.writer(tmp_path):
                pytest.fail("overlapping writer")
    (tmp_path/"prediction_barrier.json").write_bytes(b"{}")
    with pytest.raises(ValueError,match="lock"):
        route2.run_phase2a(tmp_path,{},route2.CostLedger(),[],mock=True)
    assert list(tmp_path.glob("preds"))==[]


@pytest.mark.parametrize("width",[8,16])
def test_judge_parallel_fields_with_single_field_sqlite_recovery(tmp_path,monkeypatch,width):
    from collections import Counter
    import re
    pairs=[{"case_id":f"case{i:03d}","syndrome":[f"症{i:03d}"],"treatment":[f"法{i:03d}"]} for i in range(100)]
    gold={p["case_id"]:{"doctor_id":"108635","syndrome":["气滞"],"treatment":["理气"]} for p in pairs}
    keys=["dummy-a","dummy-b"]
    def run(root,workers,*,pause=False,block=False):
        barrier=threading.Barrier(width,timeout=12)
        seen=[]
        lock=threading.Lock()
        def wire(payload,key):
            assert payload["model"]=="gpt-5.6-luna" and payload["reasoning_effort"]=="none"
            assert payload["max_tokens"]==256 and payload["temperature"]==0.0
            match=re.search(r"[症法]([0-9]{3})",payload["messages"][-1]["content"])
            field="syndrome" if "syndrome" in payload["messages"][-1]["content"] else "treatment"
            with lock:
                seen.append((match[1],field,keys.index(key)))
                num=len(seen)
            if block and num<=width:
                barrier.wait()
                time.sleep(.02 if num==1 else .001)
            if pause:
                (root/"pause.request").touch()
            value={"equivalent":False,"score":.46 if field=="syndrome" else .32,"matched_gold_count":0,"reason":"合成"}
            return {"model":payload["model"],"choices":[{"finish_reason":"stop","message":{"content":json.dumps(value)}}],
                    "usage":{"prompt_tokens":13,"completion_tokens":9}}
        monkeypatch.setattr(route2,"secure_transport",lambda *_:wire)
        traffic=route2.Traffic(keys,judge=True,judge_workers=workers)
        cost=route2.CostLedger()
        prior=route2.judge_usage(root)
        real=route2.make_judge_client(root,cost,keys,traffic=traffic)
        assert real.max_live_calls==min(16000-prior["http"],14500-prior["live"])
        judge=route2.LLMRationaleJudge(route2.Accounting(real,root/"logs/judge_metadata.jsonl",traffic.stop),
                                        task_prefix="route2_gpt56_luna")
        def call():
            return route2.judge_rows(root,gold,model="deepseek",arm="toy",doc="108635",predictions=pairs,
                                     judge=judge,judge_workers=workers,stop=traffic.stop)
        try:
            if pause:
                with pytest.raises(RuntimeError,match="draining"):
                    call()
                assert not list((root/"judge").rglob("*.json"))
            else:
                assert len(call()["per_case"])==100
        finally:
            real.close()
        return seen,traffic.snapshot(),cost.summary()["totals"]
    par,serial=tmp_path/"eight",tmp_path/"one"
    seen,t,cost=run(par,width,block=True)
    assert t["go_peak"]==width and t["slot_peaks"]=={0:width//2,1:width//2}
    assert {(i,f) for i,f,k in seen[:width]}=={(f"{j:03d}",f) for j in range(width//2) for f in ("syndrome","treatment")}
    assert cost["live_calls"]==200 and cost["cache_hits"]==0
    a,_,_=run(serial,1,pause=True)
    assert len(a)==1 and route2.judge_usage(serial)["http"]==1
    (serial/"pause.request").unlink()
    b,_,cost=run(serial,1)
    assert len(b)==199 and cost["live_calls"]==199 and cost["cache_hits"]==1
    assert Counter((i,f) for i,f,k in a+b)==Counter((i,f) for i,f,k in seen)
    def files(root):
        return {p.name:p.read_bytes() for p in (root/"judge/deepseek/toy").glob("*.json")}
    assert len(files(par))==101 and files(serial)==files(par)
    assert route2.judge_usage(serial)=={"live":200,"http":200,"cache":1,"http_429":0}
    assert run(serial,8)[0]==[]


def test_judge_429_ladder_trip_and_per_key_limit():
    import control
    t=route2.Traffic(["a","b"],judge=True,judge_workers=8,cooldown=0)
    called=[]
    def err(payload,key):
        called.append(1)
        raise urllib.error.HTTPError("",429,"",{},None)
    send=t.wrap("gpt-5.6-luna",ENDPOINT_OPENCODE_GO,err)
    for i,limit in enumerate([8,6,6,4,4]):
        with pytest.raises(urllib.error.HTTPError):
            send({},"ab"[i%2])
        assert t.snapshot()["judge_limit"]==limit and t.stop.is_set()==(i==4)
    with pytest.raises(control.JudgeCircuitOpen):
        send({},"a")
    assert len(called)==5 and t.n429==5 and t.snapshot()["circuit_open"]
    t=route2.Traffic(["a","b"],judge=True,judge_workers=8)
    wait=threading.Barrier(4,timeout=10)
    def block(payload,key):
        wait.wait()
        return {}
    send=t.wrap("gpt-5.6-luna",ENDPOINT_OPENCODE_GO,block)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i:send({},"a"),range(8)))
    assert t.snapshot()["go_peak"]==4 and t.snapshot()["slot_peaks"]=={0:4}


def test_output_length_counts_and_empty_vs_shortcut_are_distinct():
    import length_sensitivity as ls
    import build_report as br
    empty={"ok":True,"equivalent":False,"reason":"empty_pred","score":0.}
    flag,values=ls.parse_features({"syndrome":[],"ok":False,"invalid_json":True},"syndrome",empty,br.valid)
    assert values==(0,0,0.) and flag["empty"]==1 and flag["shortcut"]==flag["assessed"]==0
    assert flag["judge_valid"]==1 and flag["model_not_ok"]==1
    same={"ok":True,"equivalent":True,"reason":"exact_normalized_match","score":1.,"shortcut":True}
    flag,values=ls.parse_features({"syndrome":[" 气虚 ","血瘀，夹湿"]},"syndrome",same,br.valid)
    assert values==(7,2,1.) and flag["empty"]==0 and flag["shortcut"]==1 and flag["assessed"]==0
    flag,values=ls.parse_features({"syndrome":["气虚"]},"syndrome",{"ok":False},br.valid)
    assert values is None and flag["judge_missing"] and flag["assessed"]==1


def test_output_length_doctor_fe_and_nonempty_bootstrap_are_identifiable():
    import numpy as np
    import length_sensitivity as ls
    import build_report as br
    expected,left,right={},{},{}
    for j,d in enumerate(ls.DOCS):
        expected[d]={f"id{i}":f"k{i:03d}" for i in range(24)}
        left[d],right[d]={},{}
        for i,cid in enumerate(expected[d]):
            base=0.0 if i==0 else 0.42
            chars=0 if i==0 else 8
            items=0 if i==0 else 2
            dc=(i%5-2) if i else 4
            di=(i%3-1) if i else 1
            right[d][cid]=(chars,items,base)
            left[d][cid]=(chars+dc,items+di,base+0.01*(j+1)+0.012*dc-0.025*di)
    out=ls.fit_pair(left,right,expected)
    main=out["adjusted"]
    assert main["n_cases"]==72 and main["estimable_draws"]==5000 and main["seed"]==42
    assert out["doctors_in_hull"]==3 and out["exact_pairs"]>0
    assert np.allclose([main["diff"],*main["ci95"]],.02)
    assert np.allclose(list(out["slopes"].values()),[.012,-.025])
    assert np.allclose([out["by_doctor"][d]["adjusted"]["diff"] for d in ls.DOCS],[.01,.02,.03])
    nonempty=ls.fit_pair(left,right,expected,drop_empty=True)
    assert nonempty["raw"]["n_cases"]==69 and np.isclose(nonempty["adjusted"]["diff"],.02)
    scores=lambda x:{d:{cid:z[2] for cid,z in x[d].items()} for d in ls.DOCS}
    assert np.allclose(br.paired(scores(left),scores(right),expected)["ci95"],out["raw"]["ci95"])
    assert ls.fit_pair(left,left,expected)["adjusted"]["diff"]==0
    shifted={d:{i:(v[0]+1,v[1]+1,v[2]) for i,v in left[d].items()} for d in ls.DOCS}
    aliased=ls.fit_pair(shifted,left,expected)
    assert aliased["adjusted"]["diff"] is None and aliased["doctors_in_hull"]==0


def test_judge_sixteen_windows_ladder_and_exact_threshold(monkeypatch):
    import control
    from types import SimpleNamespace
    clock=[1200.]
    monkeypatch.setattr(control,"time",SimpleNamespace(monotonic=lambda:clock[0]))
    def setup(width):
        t=route2.Traffic(["a","b"],judge=True,judge_workers=width,cooldown=0)
        def serve(code,key):
            if code==0:
                raise OSError("synthetic")
            if code==429:
                raise urllib.error.HTTPError("",429,"",{},None)
            return {}
        send=t.wrap("gpt-5.6-luna",ENDPOINT_OPENCODE_GO,serve)
        def transmit(code):
            clock[0]=max(clock[0],t.until)
            if code==200:
                send(code,"a")
            else:
                with pytest.raises(OSError):
                    send(code,"b")
        return t,transmit
    t,send=setup(20)
    for limit in (16,12,8,6,4):
        send(429)
        send(429)
        assert t.snapshot()["judge_limit"]==limit and t.snapshot()["slot_cap"]==limit//2
        send(200)
    for _ in range(6):send(0)
    assert t.judge_limit==4 and not t.tripped and t.until==clock[0]+10
    t,send=setup(16)
    for i in range(40):
        send(0 if i in (3,8,13,18,23,28) else 200)
    assert t.snapshot()["recent_zeros"]==6 and t.judge_limit==16
    send(0)
    assert t.snapshot()["recent_zeros"]==7 and t.judge_limit==12 and t.until==clock[0]+10
    for _ in range(10):send(0)
    assert t.judge_limit==12 and not t.tripped and len(t.reductions)==1
    for _ in range(40):send(200)
    for _ in range(5):send(0)
    assert t.judge_limit==12
    send(0)
    assert t.judge_limit==8 and not t.stop.is_set()
    for _ in range(40):send(200)
    for _ in range(6):send(0)
    assert t.judge_limit==8 and not t.stop.is_set()
    for width in (1,3,5,7,9,15,17,19):
        assert setup(width)[0].snapshot()["slot_cap"]==(width+1)//2
    with pytest.raises(ValueError):
        setup(21)


def test_judge_old_tickets_drain_after_dynamic_cap_without_locking_network():
    t=route2.Traffic(["a","b"],judge=True,judge_workers=16,cooldown=0)
    ready=threading.Barrier(17,timeout=12)
    release=threading.Event()
    next_batch=threading.Barrier(12,timeout=12)
    entered=[]
    def transport(i,key):
        if i<16:
            ready.wait()
            if i<2:
                raise urllib.error.HTTPError("",429,"",{},None)
            assert release.wait(15)
        else:
            with t.condition:
                entered.append((t.go_active,t.slot_active[t.key_pool.slot_for(key)]))
            next_batch.wait()
        return {}
    send=t.wrap("gpt-5.6-luna",ENDPOINT_OPENCODE_GO,transport)
    with ThreadPoolExecutor(max_workers=28) as pool:
        old=[pool.submit(send,i,"ab"[i%2]) for i in range(16)]
        new=[pool.submit(send,i,"ab"[i%2]) for i in range(16,28)]
        ready.wait()
        for f in old[:2]:
            with pytest.raises(urllib.error.HTTPError):
                f.result(timeout=12)
        assert t.snapshot()["judge_limit"]==12 and t.snapshot()["slot_cap"]==6 and not entered
        release.set()
        for f in [*old[2:],*new]:
            f.result(timeout=18)
    assert max(x for x,y in entered)==12 and max(y for x,y in entered)==6
    assert not t.queue and t.go_active==0 and not any(t.slot_active.values())

