"""skill-library-v9.3 数据流测试（需要 data/processed）：防泄漏 20.1–20.4、续跑一致、mock 端到端。"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

HAS_DATA = (ROOT / "data" / "processed" / "cases.jsonl").exists()
pytestmark = pytest.mark.skipif(not HAS_DATA, reason="需要 data/processed（scripts/prepare_data.py）")

if HAS_DATA:
    from test_skilllib_units import write_kg

    from tcmskill.data import Resources
    from tcmskill.decision import text_key
    from tcmskill.skilllib.blocks import split_block
    from tcmskill.skilllib.rollout import allocate
    from tcmskill.skilllib.stream import StreamRunner, load_config, load_kg, make_llm

WORDS = ["咳嗽", "咳逆", "咳血", "喘", "哮", "肺痿", "肺痈"]
FAST = ["skilllib.organize.every=10", "skilllib.organize.min_uses=1", "skilllib.organize.merge_min=2",
        "skilllib.organize.merge_sim=0.3", "skilllib.log_every=5", "skilllib.snapshot_every=10"]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sl")
    kg_dir = tmp / "kg"
    kg_dir.mkdir()
    write_kg(kg_dir)
    (kg_dir / "herbPair-40.txt").write_text("1 2\n", encoding="utf-8")
    cfg = load_config(str(ROOT / "configs/default.yaml"), ["llm.provider=mock", f"paths.runs_dir={tmp}",
                                                           f"skilllib.kg_dir={kg_dir}"] + FAST,
                      str(ROOT / "configs/skilllib.yaml"))
    res = Resources(cfg)
    lists = split_block(res, WORDS)
    block = {"block": "咳喘", "words": WORDS, "stream": lists["stream"][:60], "val": lists["val"][:10],
             "dev_test": lists["dev_test"][:5], "final_test": lists["final_test"][:5]}
    bf = tmp / "block.json"
    bf.write_text(json.dumps(block, ensure_ascii=False), encoding="utf-8")
    cfg.skilllib.block_file = str(bf)
    return {"tmp": tmp, "cfg": cfg, "res": res, "block": block, "block_file": bf, "kg_dir": kg_dir, "full_stream": lists["stream"]}


def runner(env, name, n=12, block_file=None, **over):
    import copy
    cfg = copy.deepcopy(env["cfg"])
    cfg.skilllib.n_stream = n
    if block_file:
        cfg.skilllib.block_file = str(block_file)
    for k, v in over.items():
        cfg.skilllib[k] = v
    d = env["tmp"] / name
    d.mkdir(exist_ok=True)
    return StreamRunner(cfg, env["res"], d, make_llm(cfg, d, "agent"), make_llm(cfg, d, "review"), load_kg(cfg.skilllib))


class GuardCase:
    """读取 herbs 时检查：该病例各方案已经落盘（20.1、20.4）；未处理的病例的原方永远不被读取。"""

    def __init__(self, inner, rollouts_dir, log):
        self._inner, self._dir, self._log = inner, rollouts_dir, log

    def __getattr__(self, k):
        return getattr(self._inner, k)

    @property
    def herbs(self):
        ok = (self._dir / f"{self._inner.cid}.json").exists()
        self._log.append((self._inner.cid, ok))
        return self._inner.herbs


# ---------------------------------------------------------------------- 20.1 + 20.4
def test_gold_read_only_after_all_paths_persisted(env):
    r = runner(env, "guard", n=15)
    res, log = env["res"], []
    saved = {c: res.cases[c] for c in r.order}
    try:
        for c in r.order:
            res.cases[c] = GuardCase(saved[c], r.dir / "rollouts", log)
        r.run()
    finally:
        res.cases.update(saved)
    assert log and all(ok for _, ok in log), [c for c, ok in log if not ok][:3]
    assert r.state["cursor"] == 15


def test_prompts_independent_of_current_gold(env):
    """反事实：把当前病例的原方换掉，读题排序与 8 个方案的全部提示词逐字不变（20.1）。"""
    r = runner(env, "cf", n=12)
    r.run()
    case = env["res"].cases[env["block"]["stream"][12]]

    def build():
        retr = r.reader.retrieve(case, r.case_index, r.lib, r.precedents)
        msgs = [r.reader.plan_messages(case, retr, r.lib)]
        ranking = retr["candidates"][:3] + ["D1"] + retr["seeds"]
        slots = allocate(retr["seeds"], ranking, 8, r.lib)
        drafts = {"D1": {"编号": "D1", "辨证": "甲", "治法": "宣肺", "选方用药": "", "与已有思路的不同": ""}}
        msgs += [r.roll.messages(s, case, retr, r.lib, drafts)[0] for s in slots]
        return json.dumps(msgs, ensure_ascii=False)

    before = build()
    orig = case.herbs
    try:
        case.herbs = ["甘草"] if orig != ["甘草"] else ["人参"]
        after = build()
    finally:
        case.herbs = orig
    assert before == after
    user_text = "".join(m["content"] for ms in json.loads(before) for m in ms if m["role"] == "user")
    assert "、".join(orig) not in user_text


# ---------------------------------------------------------------------- 20.2
def test_retrieval_excludes_only_self_and_gives_precedents(env, monkeypatch):
    res, stream = env["res"], env["block"]["stream"]
    by = {}
    for c in env["full_stream"]:
        by.setdefault(text_key(res.text(res.cases[c])), []).append(c)
    pair = next(v for v in by.values() if len(v) >= 2)
    a, b = pair[0], pair[1]
    others = [c for c in stream if c not in pair][:4]
    block = {**env["block"], "stream": [a, *others, b] + [c for c in stream if c not in pair and c not in others]}
    bf = env["tmp"] / "block_same.json"
    bf.write_text(json.dumps(block, ensure_ascii=False), encoding="utf-8")
    r = runner(env, "same", n=6, block_file=bf)
    r.run(max_cases=5)
    case_b = res.cases[b]
    p = r.prepare(case_b, 6)
    got = [c["cid"] for c in p["retrieval"]["cases"]]
    assert a in got and b not in got                                   # 同文的更早病例是合法先例
    assert [x["cid"] for x in p["retrieval"]["precedents"]] == [a] and p["retrieval"]["seeds"] == ["S0"]
    assert ("S0", 0) in [(s["id"], s["sample"]) for s in p["slots"]] and all(s["id"] not in ("S1", "S2") for s in p["slots"])

    from tcmskill.skilllib import review as R
    orig = R.Reviewer.run
    seen = []

    def check(self, llm, case, *x, **k):                               # 复盘时当前病例还没入库
        seen.append((case.cid, case.cid in r.case_index.ids, any(case.cid in v for v in r.precedents.by.values())))
        return orig(self, llm, case, *x, **k)

    monkeypatch.setattr(R.Reviewer, "run", check)
    r.run(max_cases=1)
    assert seen == [(b, False, False)] and b in r.case_index.ids


# ---------------------------------------------------------------------- 20.3
def test_eval_cases_never_enter_library(env):
    bad = {**env["block"], "stream": env["block"]["stream"][:5] + env["block"]["val"][:1]}
    bf = env["tmp"] / "block_bad.json"
    bf.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        runner(env, "bad", n=6, block_file=bf)
    r = runner(env, "clean", n=12)
    r.run()
    ev = set(env["block"]["val"]) | set(env["block"]["dev_test"]) | set(env["block"]["final_test"])
    assert not ev & set(r.state["done"])
    for c in r.lib.cards.values():
        assert not ev & set(c.sources) and not ev & {x[0] for x in c.record}


# ---------------------------------------------------------------------- 续跑
def test_resume_after_crash_matches_one_shot(env, monkeypatch):
    one = runner(env, "one", n=14)
    one.run()
    two = runner(env, "two", n=14)
    two.run(max_cases=5)
    from tcmskill.skilllib import review as R

    calls = {"n": 0}
    orig = R.Reviewer.run

    def boom(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("模拟中断")
        return orig(self, *a, **k)

    monkeypatch.setattr(R.Reviewer, "run", boom)
    with pytest.raises(RuntimeError):
        two.run()
    assert two.state["cursor"] == 7                      # 第 8 例中断，回滚到第 7 例提交时
    monkeypatch.setattr(R.Reviewer, "run", orig)
    again = runner(env, "two", n=14)
    again.run()
    lib1 = json.loads((one.dir / "library.json").read_text(encoding="utf-8"))
    lib2 = json.loads((again.dir / "library.json").read_text(encoding="utf-8"))
    assert lib1 == lib2
    s1 = json.loads((one.dir / "state.json").read_text(encoding="utf-8"))
    s2 = json.loads((again.dir / "state.json").read_text(encoding="utf-8"))
    assert s1 == s2 and s1["organized"] == [10]


def test_protocol_change_refused(env):
    runner(env, "proto", n=3).run()
    with pytest.raises(SystemExit):
        runner(env, "proto", n=3, n_paths=4)
    with pytest.raises(ValueError):
        runner(env, "proto3", n=3, n_paths=3)


# ---------------------------------------------------------------------- mock 端到端：40 例训练、10 例评测、导出评阅表
def test_mock_end_to_end_scripts(env):
    tmp = env["tmp"]
    common = ["--set", f"paths.runs_dir={tmp}", "--set", f"skilllib.block_file={env['block_file']}",
              "--set", f"skilllib.kg_dir={env['kg_dir']}", "--set", "skilllib.organize.every=20",
              "--set", "skilllib.organize.min_uses=1"]
    run = subprocess.run([sys.executable, "scripts/run_skill_library.py", "--llm", "mock", "--run_name", "e2e",
                          "--set", "skilllib.n_stream=40"] + common, cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    d = tmp / "e2e"
    st = json.loads((d / "state.json").read_text(encoding="utf-8"))
    assert st["cursor"] == 40 and st["organized"] == [20, 40]
    for c in st["done"][:5]:
        log = json.loads((d / "cases" / f"{c}.json").read_text(encoding="utf-8"))
        assert len(log["solutions"]) == 8 and log["solutions"][0]["id"] == "S0" and {"f1@1", "f1@out", "f1@3"} <= set(log["submit"])
        assert "buckets" in log and "diagnosis" in log and "原方治法功效构成" in log["diagnosis"]["text"]
    lib = json.loads((d / "library.json").read_text(encoding="utf-8"))
    assert all(c["id"] not in ("S1", "S2") for c in lib["cards"])
    for card in lib["cards"]:
        for sec in ("何时想到它", "我怎么想的", "立法", "组方", "变化", "容易错在哪", "说不清的"):
            assert f"【{sec}】" in card["body"]
    rep = (d / "report.md").read_text(encoding="utf-8")
    assert "实现说明" in rep and "数据流曲线" in rep
    ev = subprocess.run([sys.executable, "scripts/eval_skill_library.py", "--run_dir", str(d), "--split", "val", "--llm", "mock"],
                        cwd=ROOT, capture_output=True, text=True, check=False)
    assert ev.returncode == 0, ev.stderr[-2000:]
    rows = [json.loads(x) for x in (d / "eval_val" / "per_case.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 10 and set(rows[0]["scores"]) >= {"full", "seeds_only", "no_skill", "resample3", "copy3"}
    assert "配对 bootstrap" in (d / "eval_val" / "report.md").read_text(encoding="utf-8")
    ex = subprocess.run([sys.executable, "scripts/export_skill_review.py", "--run_dir", str(d), "--n", "9",
                         "--out", str(tmp / "rev")], cwd=ROOT, capture_output=True, text=True, check=False)
    assert ex.returncode == 0, ex.stderr[-2000:]
    table = (tmp / "rev" / "skill_review.csv").read_text(encoding="utf-8-sig")
    assert "战绩" not in table and "存疑" not in table and "像不像医生的思路" in table
    assert "S0," not in table and "通用开方" not in table                  # 只抽学到的卡
    assert (tmp / "rev" / "skill_review_key.csv").exists()
