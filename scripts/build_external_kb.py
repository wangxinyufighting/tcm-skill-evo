#!/usr/bin/env python3
"""Build and strictly zero-leakage-audit the Route A+ External TCM Knowledge Base.

Parses open-source external TCM KBs under `data/external_kb/` (TCM-MKG, 2015/2022 Chinese
Pharmacopoeia, 《方剂学》/《中药学》 textbooks, TCMChat Jun-Chen-Zuo-Shi formulas & classical pairs,
LingLan famous-doctor cases, zhongyi-graph, famous_doctor_cases, GB/T 16751.1/2, 《本草纲目》,
《神农本草经》), audits EVERY formula against the union of all PTM `val+test` splits (exact
`text_key`, char 2-3gram TF-IDF cosine, and herb-set Jaccard), and writes the verified bundle
to `data/external_kb/clean_ext_kb.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from tcm_evo.cli import resources_from_config
from tcm_evo.config import load_config
from tcm_evo.data.dataset import text_key


def _extract_herbs_punct(text: str, lex) -> list[str]:
    out, seen = [], set()
    for ch in re.split(r"[、，,。；;\s\n:：/（）()\[\]【】\d]+", text):
        ch = re.sub(
            r"(?:去皮|去节|去心|去核|炙|炒|生|酒|醋|盐|姜|蜜|煅|制|研|碎|切|擘|洗|包|先煎|后下|冲服|另煎|烊化|各|钱|两|分|克|枚|片|升|合|g|kg|ml)+$",
            "",
            ch.strip(),
        )
        if ch:
            for h in lex.normalize(ch):
                if h not in seen:
                    seen.add(h)
                    out.append(h)
    return out


def _parse_gb(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    items, idx = [], 0
    while idx < len(lines):
        if re.fullmatch(r"\d+(?:\.\d+)+", lines[idx].strip()) and idx + 1 < len(lines):
            name = lines[idx + 1].strip()
            j, parts = idx + 2, []
            while j < len(lines) and not re.fullmatch(r"\d+(?:\.\d+)+", lines[j].strip()):
                parts.append(lines[j].strip())
                j += 1
            desc = " ".join(parts)
            if 2 <= len(name) <= 10 and re.fullmatch(r"[\u4e00-\u9fff]+", name) and len(desc) >= 8:
                items.append({"name": name, "desc": desc[:260]})
            idx = j
        else:
            idx += 1
    return items


def build(ext_dir: Path, out_path: Path, config_path: str = "configs/tcm_evo.yaml") -> dict:
    # Load uncapped PTM splits to audit against EVERY val+test case across FULL, KECHUAN, and processed splits.json
    cfg_all = load_config(config_path, ["data.n_train=0", "data.n_val=0", "data.n_test=0", "kb.external_kb_path=null"])
    kb, splits_all, _ = resources_from_config(cfg_all)
    lex = kb.lexicon
    cfg_kc = load_config(
        config_path,
        ['data.block_terms=["咳嗽","咳逆","咳血","喘","哮","肺痿","肺痈"]',
         "data.n_train=0", "data.n_val=0", "data.n_test=0", "kb.external_kb_path=null"],
    )
    _, splits_kc, _ = resources_from_config(cfg_kc)

    all_cases = splits_all["train"] + splits_all["val"] + splits_all["test"]
    by_cid = {c.cid: c for c in all_cases}
    eval_by_cid = {c.cid: c for c in splits_all["val"] + splits_all["test"] + splits_kc["val"] + splits_kc["test"]}
    proc_splits_path = Path("data/processed/splits.json")
    if proc_splits_path.exists():
        proc_splits = json.loads(proc_splits_path.read_text(encoding="utf-8"))
        for sp_name in ("val", "test"):
            for cid in proc_splits.get(sp_name, ()):
                if cid in by_cid:
                    eval_by_cid[cid] = by_cid[cid]
    eval_cases = list(eval_by_cid.values())
    eval_tkeys = {text_key(c.text) for c in eval_cases}
    eval_hsets = [frozenset(c.herbs) for c in eval_cases]
    eval_hset_map = defaultdict(list)
    herb_to_eval = defaultdict(list)
    for i, hs in enumerate(eval_hsets):
        eval_hset_map[hs].append(i)
        for h in hs:
            herb_to_eval[h].append(i)
    vec_aud = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
    eval_mat = vec_aud.fit_transform([c.text for c in eval_cases])

    records: list[dict] = []
    herb_mono: dict[str, list[str]] = defaultdict(list)
    ext_pairs: list[dict] = []
    sources_used: list[str] = []

    # 1. 2015 Chinese Pharmacopoeia Clinical Guidelines (patent_formulas.txt)
    pf_path = ext_dir / "patent_formulas.txt"
    if pf_path.exists():
        sources_used.append("pharmacopoeia_patent_2015")
        pf = pf_path.read_text(encoding="utf-8", errors="replace")
        matches = list(re.finditer(r"【药物组成】", pf))
        for idx, m in enumerate(matches):
            start, end = m.start(), (matches[idx + 1].start() if idx + 1 < len(matches) else len(pf))
            prev_block = pf[max(0, start - 200):start].strip().splitlines()
            name = next(
                (ln.strip()[:40] for ln in reversed(prev_block)
                 if ln.strip() and not re.fullmatch(r"[A-Za-z0-9\s().,\-·]+", ln.strip())
                 and not ln.strip().startswith(("【", "["))),
                "",
            )
            body = pf[start:end]

            def _grab(tag: str) -> str:
                mm = re.search(rf"【{tag}】(.*?)(?=【|$)", body, re.S)
                return re.sub(r"\s+", " ", mm.group(1)).strip() if mm else ""

            comp, ind, clin, fj = _grab("药物组成"), _grab("功能与主治"), _grab("临床应用"), _grab("方解")
            caut = (_grab("禁忌") + " " + _grab("注意事项")).strip()
            herbs = _extract_herbs_punct(comp, lex)
            if len(herbs) < 2:
                herbs = lex.tokenize(comp)
            if herbs and ind:
                records.append({
                    "source": "pharmacopoeia_patent_2015", "name": name,
                    "indication": (ind + " " + clin[:220]).strip(),
                    "rationale": fj[:320], "caution": caut[:180], "herbs": herbs,
                })

    # 2. National Textbook 《方剂学》
    fj_path = ext_dir / "textbook_fangjixue.txt"
    if fj_path.exists():
        sources_used.append("textbook_fangjixue")
        fj_txt = fj_path.read_text(encoding="utf-8", errors="replace")
        ms2 = list(re.finditer(r"\[组成\]", fj_txt))
        for idx, m in enumerate(ms2):
            start, end = m.start(), (ms2[idx + 1].start() if idx + 1 < len(ms2) else len(fj_txt))
            prev_lines = fj_txt[max(0, start - 120):start].strip().splitlines()
            name = prev_lines[-1].strip()[:40] if prev_lines else ""
            body = fj_txt[start:end]

            def _grab2(tag: str) -> str:
                mm = re.search(rf"\[{tag}\](.*?)(?=\[|\n\d+[\.．]|$)", body, re.S)
                return re.sub(r"\s+", " ", mm.group(1)).strip() if mm else ""

            herbs = lex.tokenize(_grab2("组成"))
            ind = f"{_grab2('功用')} {_grab2('主治')}".strip()
            if herbs and ind:
                records.append({
                    "source": "textbook_fangjixue", "name": name, "indication": ind,
                    "rationale": _grab2("方解")[:320], "caution": "", "herbs": herbs,
                })

    # 3. Zenodo TCM-MKG
    mkg_dir = ext_dir / "tcm_mkg"
    tcm_terms: set[str] = set()
    if mkg_dir.exists():
        sources_used.append("tcm_mkg")
        with (mkg_dir / "D1_TCM_terminology.tsv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                for field in (r.get("Chinese_term", ""), r.get("Chinese_synonyms", "")):
                    for t in re.split(r"[;；,，、\s]+", field):
                        t = t.strip()
                        if 2 <= len(t) <= 6 and re.fullmatch(r"[\u4e00-\u9fff]+", t):
                            tcm_terms.add(t)
        d2 = {r["CPM_ID"]: r.get("Chinese_patent_medicine", "") for r in csv.DictReader((mkg_dir / "D2_Chinese_patent_medicine.tsv").open(encoding="utf-8"), delimiter="\t")}
        d6 = {r["CHP_ID"]: (r.get("Chinese_herbal_pieces", ""), r.get("Chinese_synonyms", "")) for r in csv.DictReader((mkg_dir / "D6_Chinese_herbal_pieces.tsv").open(encoding="utf-8"), delimiter="\t")}
        d18 = {r.get("ICD11_code", "").strip(): r.get("Chinese_term", "").strip() for r in csv.DictReader((mkg_dir / "D18_ICD11.tsv").open(encoding="utf-8"), delimiter="\t") if r.get("ICD11_code", "").strip()}
        cpm_herbs, cpm_tcmt, cpm_icd = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in csv.DictReader((mkg_dir / "D4_CPM_CHP.tsv").open(encoding="utf-8"), delimiter="\t"):
            hid = r["CHP_ID"]
            if hid in d6:
                cname, syns = d6[hid]
                hs = lex.normalize(cname)
                if not hs and syns:
                    for s in re.split(r"[;；,，、]", syns):
                        hs = lex.normalize(s.strip())
                        if hs:
                            break
                for h in hs:
                    if h not in cpm_herbs[r["CPM_ID"]]:
                        cpm_herbs[r["CPM_ID"]].append(h)
        for r in csv.DictReader((mkg_dir / "D3_CPM_TCMT.tsv").open(encoding="utf-8"), delimiter="\t"):
            t = r.get("Chinese_term", "").strip()
            if t and t not in cpm_tcmt[r["CPM_ID"]]:
                cpm_tcmt[r["CPM_ID"]].append(t)
        for r in csv.DictReader((mkg_dir / "D5_CPM_ICD11.tsv").open(encoding="utf-8"), delimiter="\t"):
            t = d18.get(r.get("ICD11_code", "").strip(), "")
            if t and t not in cpm_icd[r["CPM_ID"]]:
                cpm_icd[r["CPM_ID"]].append(t)
        for cid, cname in d2.items():
            herbs, terms, icds = cpm_herbs.get(cid, []), cpm_tcmt.get(cid, []), cpm_icd.get(cid, [])
            if herbs and (terms or icds):
                records.append({
                    "source": "tcm_mkg", "name": cname, "indication": " ".join(terms[:12] + icds[:8]),
                    "rationale": "", "caution": "", "herbs": herbs,
                })

    # 4. LingLan famous-doctor clinical prescriptions
    ll_dir = ext_dir / "linglan"
    if (ll_dir / "医家处方.jsonl").exists():
        sources_used.append("linglan_doctors")
        ll_rx = [json.loads(ln) for ln in (ll_dir / "医家处方.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        sy_by = {r.get("病历文本", "")[:120]: r.get("answer", "") for r in (json.loads(ln) for ln in (ll_dir / "医家辨证.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
        tm_by = {r.get("病历文本", "")[:120]: r.get("answer", "") for r in (json.loads(ln) for ln in (ll_dir / "医家治法.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
        for r in ll_rx:
            txt = r.get("病历文本", "")
            herbs = lex.tokenize(r.get("answer", ""))
            syn, tm = sy_by.get(txt[:120], ""), tm_by.get(txt[:120], "")
            if herbs and txt:
                records.append({
                    "source": "linglan_doctors", "name": f"{r.get('医家', '名医')}医案({syn[:24]})",
                    "indication": f"{syn} {tm} {txt[:260]}".strip(),
                    "rationale": f"辨证：{syn}；治法：{tm}", "caution": "", "herbs": herbs,
                })

    # 5. zhongyi-graph
    zg_path = ext_dir / "zhongyi_graph.json"
    if zg_path.exists():
        sources_used.append("zhongyi_graph")
        zg = json.loads(zg_path.read_text(encoding="utf-8"))
        nodes = {n["id"]: n for n in zg["nodes"]}
        rx_herbs, rx_inds = defaultdict(list), defaultdict(list)
        for e in zg["edges"]:
            rel, s, t = e.get("relation"), e.get("source"), e.get("target")
            if rel == "COMPOSED_OF" and s in nodes and t in nodes:
                for h in lex.normalize(nodes[t].get("name", "")):
                    if h not in rx_herbs[s]:
                        rx_herbs[s].append(h)
            elif rel == "TREATS" and s in nodes and t in nodes:
                iname = nodes[t].get("name", "")
                if iname and iname not in rx_inds[s]:
                    rx_inds[s].append(iname)
        for nid, herbs in rx_herbs.items():
            inds = rx_inds.get(nid, [])
            if herbs and inds:
                records.append({
                    "source": "zhongyi_graph", "name": nodes[nid].get("name", ""),
                    "indication": " ".join(inds), "rationale": "", "caution": "", "herbs": herbs,
                })

    # 6. famous_doctor_cases.csv
    fd_path = ext_dir / "famous_doctor_cases.csv"
    if fd_path.exists():
        sources_used.append("famous_doctor_cases")
        for r in csv.DictReader(fd_path.open(encoding="utf-8", errors="replace")):
            herbs = lex.tokenize(r.get("故事", ""))
            ind = " ".join(x for x in [r.get("主要症状", ""), r.get("中医诊断", ""), r.get("证型", ""), r.get("病因病机", ""), r.get("治则", "")] if x).strip()
            if len(herbs) >= 2 and ind:
                records.append({
                    "source": "famous_doctor_cases", "name": r.get("标题", "")[:36],
                    "indication": ind, "rationale": f"病机：{r.get('病因病机', '')}；治则：{r.get('治则', '')}",
                    "caution": "", "herbs": herbs[:18],
                })

    # 7. TCMChat knowledge.json (Jun-Chen-Zuo-Shi formulas, herb monographs, classical herb pairs)
    tk_path = ext_dir / "tcmchat_knowledge.json"
    if tk_path.exists():
        sources_used.append("tcmchat_formulas")
        tk = json.loads(tk_path.read_text(encoding="utf-8"))
        fj_expl = {}
        for x in tk:
            if x.get("instruction") == "方剂-方解":
                m = re.match(r"(?:中成药|方剂)?([^\s，。？?]+?)(?:的|由什么|有哪些|方解|君臣)", x["input"])
                if m:
                    fj_expl[m.group(1)] = x["output"][:300]
        for x in tk:
            inst, out = x.get("instruction", ""), x.get("output", "")
            if inst == "方剂-介绍":
                m_name = re.match(r"([^\s，。？?]+?)是一种方剂", out)
                name = m_name.group(1) if m_name else x["input"][:24]

                def _g(tag: str) -> str:
                    mm = re.search(rf"【{tag}】([^\n【]+)", out)
                    return mm.group(1).strip() if mm else ""

                comp, ind, syn = _g("处方"), _g("功能主治"), _g("证候")
                tcm_dis, west_dis, jczs = _g("中药疾病"), _g("西医疾病"), _g("君臣佐使")
                herbs = lex.tokenize(comp)
                if herbs and (ind or syn or tcm_dis):
                    jun_m = re.search(r"君药[：:]([^；;。\n]+)", jczs)
                    chen_m = re.search(r"臣药[：:]([^；;。\n]+)", jczs)
                    records.append({
                        "source": "tcmchat_formulas", "name": name,
                        "indication": " ".join(p for p in [ind, syn, tcm_dis, west_dis] if p),
                        "rationale": (jczs or fj_expl.get(name, ""))[:300], "caution": "",
                        "herbs": herbs,
                        "jun_herbs": lex.tokenize(jun_m.group(1)) if jun_m else [],
                        "chen_herbs": lex.tokenize(chen_m.group(1)) if chen_m else [],
                    })
            elif inst == "以下是关于中药配伍功效的相关知识。":
                hs = lex.tokenize(x.get("input", ""))
                if len(hs) >= 2 and len(out) >= 12:
                    ext_pairs.append({"h1": hs[0], "h2": hs[1], "desc": out[:220]})
            elif "【功效主治】" in out and "【性味归经】" in out:
                m_h = re.match(r"([^\s，。？?]+?)是一种中药材", out)
                if m_h:
                    hs = lex.normalize(m_h.group(1))
                    if hs:
                        h = hs[0]
                        m_xw = re.search(r"【性味归经】([^\n【]+)", out)
                        m_gx = re.search(r"【功效主治】([^\n【]+)", out)
                        m_pw = re.search(r"【配伍应用】([^\n【]+)", out)
                        piece = " ".join(m.group(1).strip() for m in (m_xw, m_gx) if m)
                        if piece and piece not in herb_mono[h]:
                            herb_mono[h].append(piece[:260])
                        if m_pw:
                            for h2 in lex.tokenize(m_pw.group(1)):
                                if h2 != h:
                                    ext_pairs.append({"h1": h, "h2": h2, "desc": f"{h}配{h2}({m_gx.group(1)[:60] if m_gx else ''})"})

    # 8. Herb monographs: 2022 Pharmacopoeia + 《中药学》 + 《本草纲目》 + 《神农本草经》
    if (ext_dir / "pharmacopoeia_2022.txt").exists():
        sources_used.append("pharmacopoeia_2022")
        ph = (ext_dir / "pharmacopoeia_2022.txt").read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"【性味与归经】(.*?)【功能与主治】(.*?)(?=【用法|【贮藏|【注意|$)", ph, re.S):
            prev = ph[max(0, m.start() - 1500):m.start()]
            for ln in reversed(prev.splitlines()):
                ln = ln.strip()
                if 1 <= len(ln) <= 8 and re.fullmatch(r"[\u4e00-\u9fff]+", ln):
                    hs = lex.normalize(ln)
                    if hs:
                        herb_mono[hs[0]].append(re.sub(r"\s+", " ", m.group(1) + " " + m.group(2)).strip()[:260])
                        break
    if (ext_dir / "textbook_zhongyaoxue.txt").exists():
        sources_used.append("textbook_zhongyaoxue")
        zy = (ext_dir / "textbook_zhongyaoxue.txt").read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"【药性】(.*?)【功效】(.*?)【应用】(.*?)(?=【用法|【使用|$)", zy, re.S):
            prev = zy[max(0, m.start() - 800):m.start()]
            for ln in reversed(prev.splitlines()):
                ln = ln.strip()
                if 1 <= len(ln) <= 6 and re.fullmatch(r"[\u4e00-\u9fff]+", ln):
                    hs = lex.normalize(ln)
                    if hs:
                        herb_mono[hs[0]].append(re.sub(r"\s+", " ", m.group(1) + " " + m.group(2) + " " + m.group(3)[:300]).strip())
                        break
    for fn, src_tag in (("本草纲目.md", "bencao_gangmu"), ("神农本草经.md", "shennong_bencaojing")):
        p = ext_dir / "classics" / fn
        if p.exists():
            sources_used.append(src_tag)
            cur_h = None
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                s = ln.strip()
                if 1 <= len(s) <= 5 and re.fullmatch(r"[\u4e00-\u9fff]+", s):
                    hs = lex.normalize(s)
                    if hs:
                        cur_h = hs[0]
                elif cur_h and ("主治" in s or "主" in s[:6] or "治" in s[:6]) and len(s) >= 8:
                    herb_mono[cur_h].append(s[:160])

    # 8b. Tang & Han Classical Formula Canons (《备急千金要方》, 《千金翼方》, 《伤寒论》, 古方集, 中成药说明书)
    qj_path = ext_dir / "classics" / "千金要方.md"
    if qj_path.exists():
        sources_used.append("qianjin_yaofang")
        qj_txt = qj_path.read_text(encoding="utf-8", errors="replace")
        for blk in re.split(r"\n(?=●)", qj_txt)[1:]:
            lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            name = lines[0].lstrip("●").strip()[:32]
            body = "\n".join(lines[1:6])
            m_ind = re.search(r"(治[^\n。]+?(?:方|。))", body)
            ind = m_ind.group(1) if m_ind else lines[1][:140]
            htxt = body[m_ind.end():] if m_ind else "\n".join(lines[2:5])
            htxt = re.split(r"上[一二三四五六七八九十百\d]+味|右[一二三四五六七八九十百\d]+味|右为末|以水|煮取", htxt)[0]
            htxt = re.sub(r"（[^）]*）|\([^)]*\)", " ", htxt)
            hs = lex.tokenize(htxt)
            if len(hs) >= 2 and len(ind) >= 4:
                records.append({
                    "source": "qianjin_yaofang", "name": name, "indication": ind[:180],
                    "rationale": "", "caution": "", "herbs": hs[:20],
                })

    yf_path = ext_dir / "classics" / "千金翼方.md"
    if yf_path.exists():
        sources_used.append("qianjin_yifang")
        yf_lines = [ln.strip() for ln in yf_path.read_text(encoding="utf-8", errors="replace").splitlines()]
        for idx in range(len(yf_lines) - 2):
            l0, l1, l2 = yf_lines[idx], yf_lines[idx + 1], yf_lines[idx + 2]
            if (2 <= len(l0) <= 14
                    and re.fullmatch(r"[\u4e00-\u9fff]+(?:汤|散|丸|饮|膏|酒|丹|方|煎|饼|汤方|散方|丸方)", l0)
                    and l1.startswith(("主", "治")) and len(l1) >= 5):
                htxt = re.split(r"上[一二三四五六七八九十百\d]+味|右[一二三四五六七八九十百\d]+味|以水|煮取|捣筛", l2)[0]
                htxt = re.sub(r"（[^）]*）|\([^)]*\)", " ", htxt)
                hs = lex.tokenize(htxt)
                if len(hs) >= 2:
                    records.append({
                        "source": "qianjin_yifang", "name": l0, "indication": l1[:180],
                        "rationale": "", "caution": "", "herbs": hs[:20],
                    })
            m_in = re.match(r"^(?:[\u4e00-\u9fff]{2,8}方\s+)?((?:治|主)[^∶:]{3,80}方)[∶:](.+)$", l0)
            if m_in:
                htxt = re.split(r"上[一二三四五六七八九十百\d]+味|右[一二三四五六七八九十百\d]+味|以水|煮取|捣筛", m_in.group(2))[0]
                htxt = re.sub(r"（[^）]*）|\([^)]*\)", " ", htxt)
                hs = lex.tokenize(htxt)
                if len(hs) >= 2:
                    records.append({
                        "source": "qianjin_yifang", "name": "千金翼方", "indication": m_in.group(1)[:180],
                        "rationale": "", "caution": "", "herbs": hs[:20],
                    })

    sh_path = ext_dir / "classics" / "伤寒论.md"
    if sh_path.exists():
        sources_used.append("shanghanlun")
        sh_txt = sh_path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"([\u4e00-\u9fff]{2,12}(?:汤|散|丸)方)\s*\n([^\n]+(?:\n[^\n]+){0,3})", sh_txt):
            prev = sh_txt[max(0, m.start() - 300):m.start()].strip().splitlines()
            ind = prev[-1].strip() if prev else ""
            htxt = re.split(r"上[一二三四五六七八九十百\d]+味|右[一二三四五六七八九十百\d]+味|以水", m.group(2))[0]
            htxt = re.sub(r"（[^）]*）|\([^)]*\)", " ", htxt)
            hs = lex.tokenize(htxt)
            if len(hs) >= 2 and len(ind) >= 6:
                records.append({
                    "source": "shanghanlun", "name": m.group(1), "indication": ind[:180],
                    "rationale": "", "caution": "", "herbs": hs[:16],
                })

    gf_path = ext_dir / "gufang_example.xlsx"
    if gf_path.exists():
        try:
            import pandas as pd
            sources_used.append("gufang_example")
            df_gf = pd.read_excel(gf_path)
            for _, row in df_gf.iterrows():
                nm = str(row.get("方剂名称", "")).strip()
                ind = str(row.get("主治", "")).strip()
                comp = str(row.get("方剂药物组成", "")).strip()
                if ind == "nan":
                    ind = ""
                hs = lex.tokenize(re.sub(r"（[^）]*）|\([^)]*\)", " ", comp))
                if len(hs) >= 2 and len(ind) >= 3:
                    records.append({
                        "source": "gufang_example", "name": nm[:32], "indication": ind[:180],
                        "rationale": "", "caution": "", "herbs": hs[:20],
                    })
        except Exception:
            pass

    cm_path = ext_dir / "chinesemedicine.csv"
    if cm_path.exists():
        sources_used.append("chinesemedicine_otc")
        with cm_path.open(encoding="utf-8-sig", errors="replace") as f:
            for r in csv.DictReader(f):
                nm = (r.get("药品名称") or "").strip()
                comp = (r.get("主要成分") or "").strip()
                ind = (r.get("主治功能") or "").strip()
                caut = (r.get("注意事项") or "").strip()
                hs = lex.tokenize(re.sub(r"（[^）]*）|\([^)]*\)", " ", comp))
                if len(hs) >= 2 and len(ind) >= 6:
                    records.append({
                        "source": "chinesemedicine_otc", "name": nm[:32], "indication": ind[:220],
                        "rationale": "", "caution": caut[:160], "herbs": hs[:20],
                    })

    # 8c. SymMap standardized TCM symptoms (2,364 authoritative clinical terms)
    sm_path = ext_dir / "symmap_symptom.xlsx"
    if sm_path.exists():
        try:
            import pandas as pd
            sources_used.append("symmap_symptoms")
            df_sm = pd.read_excel(sm_path)
            for _, row in df_sm[df_sm["Field_name"] == "TCM_symptom_name"].iterrows():
                t = str(row.get("Field_context", "")).strip()
                if 2 <= len(t) <= 6 and re.fullmatch(r"[\u4e00-\u9fff]+", t):
                    tcm_terms.add(t)
        except Exception:
            pass

    # 9. Strict automated zero-leakage audit against ALL PTM val+test cases
    X_rec = vec_aud.transform([r["indication"] for r in records])
    max_cos = np.zeros(len(records), dtype=np.float32)
    for i in range(0, len(records), 500):
        max_cos[i:i + 500] = (X_rec[i:i + 500] @ eval_mat.T).toarray().max(axis=1)
    exact_tk = np.array([text_key(r["indication"]) in eval_tkeys for r in records], dtype=bool)
    max_jac = np.zeros(len(records), dtype=np.float32)
    for i, r in enumerate(records):
        hs = frozenset(r["herbs"])
        if hs in eval_hset_map:
            max_jac[i] = 1.0
            continue
        cnt = defaultdict(int)
        for h in hs:
            for ei in herb_to_eval.get(h, ()):
                cnt[ei] += 1
        lh = len(hs)
        max_jac[i] = max((inter / (lh + len(eval_hsets[ei]) - inter) for ei, inter in cnt.items()), default=0.0)

    def _dedup(items: list[dict]) -> list[dict]:
        by_key: dict[tuple, dict] = {}
        for r in items:
            key = (r["name"].strip(), tuple(sorted(r["herbs"])))
            prev = by_key.get(key)
            score = len(r.get("rationale", "")) + 40 * len(r.get("jun_herbs", ()))
            prev_s = len(prev.get("rationale", "")) + 40 * len(prev.get("jun_herbs", ())) if prev else -1
            if score > prev_s:
                by_key[key] = r
        return list(by_key.values())

    full_recs = _dedup(records)
    strict_recs = _dedup([
        records[i] for i in range(len(records))
        if (not exact_tk[i]) and max_cos[i] < 0.55 and not (max_jac[i] >= 0.80 and max_cos[i] >= 0.30)
    ])
    ultra_recs = _dedup([
        records[i] for i in range(len(records))
        if (not exact_tk[i]) and max_cos[i] < 0.45 and max_jac[i] < 0.80
    ])

    gb_dis = _parse_gb(ext_dir / "gb_diseases.txt")
    gb_syn = _parse_gb(ext_dir / "gb_syndromes.txt")
    if gb_dis:
        sources_used.append("gb_t_16751_1")
    if gb_syn:
        sources_used.append("gb_t_16751_2")

    pair_map: dict[tuple[str, str], dict] = {}
    for p in ext_pairs:
        a, b = sorted([p["h1"], p["h2"]])
        if (a, b) not in pair_map or len(p["desc"]) > len(pair_map[(a, b)]["desc"]):
            pair_map[(a, b)] = {"h1": a, "h2": b, "desc": p["desc"]}

    bundle = {
        "version": 3,
        "audit_eval_cases": len(eval_cases),
        "sources": sources_used,
        "full_formulas": full_recs,
        "strict_formulas": strict_recs,
        "ultra_formulas": ultra_recs,
        "herb_monographs": {h: "；".join(dict.fromkeys(v))[:950] for h, v in sorted(herb_mono.items())},
        "classical_pairs": list(pair_map.values()),
        "gb_diseases": gb_dis,
        "gb_syndromes": gb_syn,
        "tcm_mkg_terms": sorted(tcm_terms),
    }
    tmp_path = out_path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    summary = {
        "audit_eval_cases": len(eval_cases),
        "raw_records": len(records),
        "full_formulas": len(full_recs),
        "strict_formulas": len(strict_recs),
        "ultra_formulas": len(ultra_recs),
        "herb_monographs": len(bundle["herb_monographs"]),
        "classical_pairs": len(bundle["classical_pairs"]),
        "gb_diseases": len(gb_dis),
        "gb_syndromes": len(gb_syn),
        "tcm_mkg_terms": len(tcm_terms),
        "out_path": str(out_path),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leakage Route A+ External TCM KB")
    parser.add_argument("--ext_dir", default="data/external_kb")
    parser.add_argument("--out", default="data/external_kb/clean_ext_kb.json")
    parser.add_argument("--config", default="configs/tcm_evo.yaml")
    args = parser.parse_args()
    build(Path(args.ext_dir), Path(args.out), args.config)


if __name__ == "__main__":
    main()
