"""skill-library-v9 数据流测试（需要 data/processed）：防泄漏 19.1–19.4、续跑一致、mock 端到端。"""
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
    from tcmskill.skilllib.rollout import (
        fill_hypotheses,
        layout,
        n_hypothesis_slots,
        pick_distinct_skills,
    )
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
    """读取 herbs 时检查：该病例各路的输出已经落盘（19.1、19.4）；未处理的病例的原方永远不被读取。"""

    def __init__(self, inner, rollouts_dir, log):
        self._inner, self._dir, self._log = inner, rollouts_dir, log

    def __getattr__(self, k):
        return getattr(self._inner, k)

    @property
    def herbs(self):
        ok = (self._dir / f"{self._inner.cid}.json").exists()
        self._log.append((self._inner.cid, ok))
        return self._inner.herbs


# ---------------------------------------------------------------------- 19.1 + 19.4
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
    """反事实：把当前病例的原方换掉，读题分路与 8 路的全部提示词逐字不变（19.1）。"""
    r = runner(env, "cf", n=12)
    r.run()
    case = env["res"].cases[env["block"]["stream"][12]]

    def build():
        excl = r.same.exclude(case)
        retr = r.reader.retrieve(case, r.case_index, r.lib, excl)
        ids = pick_distinct_skills(r.lib, [s for s, _ in retr["skills"]], 3, 0.5)
        slots = layout(8, bool(retr["cases"]), ids)
        msgs = [r.reader.plan_messages(case, retr, r.lib, n_hypothesis_slots(slots) + 1)]
        fill_hypotheses(slots, [{"证": "甲", "治法": "宣肺", "依据": ""}], r.lib, 0.5)
        deploy_ids = r.roll.deploy_cards(r.lib, retr, excl)
        msgs += [r.roll.messages(s, case, retr, r.lib, deploy_ids)[0] for s in slots]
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


# ---------------------------------------------------------------------- 19.2
def test_retrieval_excludes_self_and_same_text(env):
    res, stream = env["res"], env["block"]["stream"]
    by = {}
    for c in env["full_stream"]:
        by.setdefault(text_key(res.text(res.cases[c])), []).append(c)
    pair = next(v for v in by.values() if len(v) >= 2)
    a, b = pair[0], pair[1]
    others = [c for c in stream if c not in pair][:4]
    block = {**env["block"], "stream": [a] + others + [b] + [c for c in stream if c not in pair and c not in others]}
    bf = env["tmp"] / "block_same.json"
    bf.write_text(json.dumps(block, ensure_ascii=False), encoding="utf-8")
    r = runner(env, "same", n=5, block_file=bf)
    r.run()
    assert a in r.state["done"] and any(a in c.sources for c in r.lib.cards.values())
    case_b = res.cases[b]
    unfiltered = r.case_index.query([res.text(case_b)], 5)[0]
    assert unfiltered[0][0] == a                       # 不排除时同描述病例排第一
    p = r.prepare(case_b, 6)
    got = [c["cid"] for c in p["retrieval"]["cases"]]
    assert a not in got and b not in got and {a, b} <= set(p["exclude"])
    for sid, _ in p["retrieval"]["skills"]:
        assert a not in r.lib.cards[sid].sources
    for sid in p["deploy_cards"]:
        assert a not in r.lib.cards[sid].sources


# ---------------------------------------------------------------------- 19.3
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
        assert len(log["solutions"]) == 8 and sum(s["type"] == "部署" for s in log["solutions"]) == 1
    lib = json.loads((d / "library.json").read_text(encoding="utf-8"))
    for card in lib["cards"]:
        for sec in ("何时想到它", "我怎么想的", "立法", "组方", "变化", "容易错在哪", "说不清的"):
            assert f"【{sec}】" in card["body"]
    rep = (d / "report.md").read_text(encoding="utf-8")
    assert "实现说明" in rep and "数据流曲线" in rep
    ev = subprocess.run([sys.executable, "scripts/eval_skill_library.py", "--run_dir", str(d), "--split", "val", "--llm", "mock"],
                        cwd=ROOT, capture_output=True, text=True, check=False)
    assert ev.returncode == 0, ev.stderr[-2000:]
    rows = [json.loads(x) for x in (d / "eval_val" / "per_case.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 10 and set(rows[0]["scores"]) >= {"full", "no_skill", "cases_with_cards", "resample3", "copy3"}
    assert "配对 bootstrap" in (d / "eval_val" / "report.md").read_text(encoding="utf-8")
    ex = subprocess.run([sys.executable, "scripts/export_skill_review.py", "--run_dir", str(d), "--n", "9",
                         "--out", str(tmp / "rev")], cwd=ROOT, capture_output=True, text=True, check=False)
    assert ex.returncode == 0, ex.stderr[-2000:]
    table = (tmp / "rev" / "skill_review.csv").read_text(encoding="utf-8-sig")
    assert "战绩" not in table and "存疑" not in table and "像不像医生的思路" in table
    assert (tmp / "rev" / "skill_review_key.csv").exists()
