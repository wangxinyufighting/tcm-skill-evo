from __future__ import annotations

import collections
import copy
import hashlib
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans

from ..data.dataset import _check_ids, text_key
from . import prompts
from .agent import (
    install_mock_handlers,
    parse_deliberative_output,
    score_prediction,
    summarize_metrics,
)
from .concepts import CLINICAL_FACETS, PATHOGENESIS_VOCAB
from .io_utils import (
    digest,
    dir_lock as _dir_lock,
    hydrate_kb_pharmacopoeia,
    load_classic_formulas,
    read_json,
    save_json,
)
from .memory import DualSkillMemory, ROLE_MAP
from .schema import (
    DeliberativeOutput,
    FormulaSyndromeCard,
    LFFYAuditTrace,
    PlaybookBullet,
    SyndromeSkill,
)

# Non-medical 2-char grammatical fragments produced by 4-char splitting in legacy ontology
GARBAGE_SYM_STOP: frozenset[str] = frozenset({
    "不利", "不通", "不愈", "不散", "不行", "血不", "不思", "不下", "不调", "不安", "不遂",
    "不出", "不得", "不宣", "不消", "不化", "不收", "不固", "不止", "不退", "不明", "不清",
    "口流", "气息", "四肢", "小便", "大便", "心神", "神烦", "身上", "一切", "日久", "多年",
    "初起", "所致", "引起", "伴有", "或者", "以及", "用于", "主治", "治疗", "患者", "症状",
    "全身", "局部", "反复", "持续", "明显", "轻度", "重度", "饮食", "言语", "角弓", "反张",
})

# Classical 1-char TCM medical root morphemes (diseases, four-diagnosis signs, pathogens, Zang-Fu, populations)
TCM_MEDICAL_ROOT_CHARS: frozenset[str] = frozenset(
    "咳喘哮痰涎饮水肿胀满痞痛痹痿痉痫狂癫惊悸忡寐忘昏眩晕聋鸣翳赤渊衄吐呕哕呃噎膈泻痢秘淋浊遗癃疝瘕积聚疳虫疟疸消渴燥烦热寒冷汗虚劳损血瘀崩漏带经胎产乳疮痈疽疔疖癣疥痒烂脓毒伤折扑蛇风湿火暑气阴阳肺脾胃肝肾心胆肠胞喉咽舌口牙齿唇鼻目眼耳头胸胁腹腰膝足肢筋骨皮肌痔脱肛石脉苔便尿纳眠乏倦酸麻闷逆坠急频溏稀黏苦淡胖紫暗孕妊儿幼老妇男滑弦沉浮数缓迟细涩弱紧"
)

CLAUSE_SPLIT_RE = re.compile(r"[^\u4e00-\u9fff]+")
FORMULA_SPLIT_RE = re.compile(r"(?:合|与|及|并|、|/|\+|兼)")
FORMULA_MODIFIER_TAIL_RE = re.compile(r"(?:加减|合方|化裁|类方|出入|随症加减|随证加减|加味|方意|之属|主之|加[\u4e00-\u9fff、]+|去[\u4e00-\u9fff、]+)$")
FORMULA_VALID_SUFFIX_RE = re.compile(r"(?:汤|散|丸|饮|膏|丹|煎|酒|露|珠|方|合剂|颗粒|胶囊|口服液|片)$")
SIGN_BOUNDARY_BAD_CHARS: frozenset[str] = frozenset(
    "的不了与及和或其之见现示闻片伴呈稍很较并而于为以在由被把将向从自至乃即皆均各每此该"
)
SIGN_TRAILING_BAD_CHARS: frozenset[str] = frozenset(
    "轻重微显度侧无未不着发呼分黏直"
)

# Stage-1: 36 Canonical Pathogenesis (理) Nodes (18 Eight-Principle/Pathogen + 18 Zang-Fu/Locus)
CANONICAL_LI_NODES: tuple[str, ...] = (
    "理:风寒束表", "理:风热犯表", "理:实热火盛", "理:热毒炽盛", "理:血热妄行", "理:湿热蕴结",
    "理:痰热壅盛", "理:痰湿寒饮", "理:水湿停聚", "理:里寒阳虚", "理:气虚不足", "理:血虚失养",
    "理:阴虚内热", "理:气滞不畅", "理:瘀血阻络", "理:风痰惊痫", "理:风湿痹阻", "理:食积虫滞",
    "理:病位在肺", "理:病位脾胃", "理:病位肝胆", "理:病位心神", "理:病位在肾", "理:病位大肠",
    "理:病位膀胱", "理:肌表经络", "理:头目清窍", "理:咽喉口齿", "理:妇科冲任", "理:胎前产后",
    "理:小儿惊疳", "理:外科疮疡", "理:跌打外伤", "理:五劳虚损", "理:气血两虚", "理:寒热错杂",
)

# Stage-2: 20 Canonical Therapeutic Principle (法) Nodes aligned with read-only pharmacology categories
CANONICAL_FA_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("法:发汗解表", ("解表药", "解表"), ("解表", "发汗", "散寒", "疏风", "发表", "透疹")),
    ("法:清热泻火", ("清热药", "清热"), ("清热", "泻火", "清气", "清胃", "清肺", "清心", "清肝", "退热")),
    ("法:清热解毒", ("解毒药",), ("解毒", "排脓", "消痈", "辟疫")),
    ("法:理血活血止血", ("理血药", "补血", "活血化瘀"), ("活血", "化瘀", "破血", "凉血", "止血", "行血", "散瘀")),
    ("法:补益气血阴阳", ("补益药", "补虚", "补气", "补血"), ("益气", "补气", "健脾", "补血", "养血", "滋阴", "养阴", "补肾", "温阳", "助阳", "补肺")),
    ("法:理气行滞", ("理气药",), ("理气", "行气", "疏肝", "降气", "宽胸", "破气", "和胃")),
    ("法:利水渗湿", ("利水渗湿药", "利水"), ("利水", "渗湿", "利湿", "通淋", "消肿", "利尿", "退黄")),
    ("法:祛风除湿", ("祛风湿药", "祛风药", "风药"), ("祛风湿", "除湿", "通络", "蠲痹", "祛风", "搜风")),
    ("法:化痰止咳平喘", ("化痰止咳平喘药", "化痰药", "化痰", "止咳平喘"), ("化痰", "止咳", "平喘", "宣肺", "降逆", "涤痰", "豁痰", "润肺")),
    ("法:养心重镇安神", ("安神药",), ("安神", "镇惊", "定志", "养心")),
    ("法:平肝熄风镇痉", ("平肝熄风药",), ("平肝", "熄风", "息风", "潜阳", "镇痉", "止痉", "定惊")),
    ("法:固涩收敛", ("收涩药",), ("固涩", "收敛", "涩肠", "止泻", "固表", "止汗", "固精", "止带", "敛肺")),
    ("法:攻下润下通便", ("泻下药",), ("泻下", "攻下", "通便", "润肠", "逐水", "通腑")),
    ("法:温里散寒回阳", ("祛寒药", "温里药"), ("温里", "温中", "回阳", "救逆", "暖肝", "温肾", "温经")),
    ("法:开窍醒神", ("开窍药",), ("开窍", "醒神", "辟秽", "通关")),
    ("法:芳香化湿燥湿", ("化湿药",), ("化湿", "燥湿", "醒脾", "辟浊")),
    ("法:消食导滞", ("消食药",), ("消食", "导滞", "化积", "消痞")),
    ("法:驱虫杀虫", ("驱虫药", "杀虫药"), ("驱虫", "杀虫", "安蛔")),
    ("法:外用拔毒生肌", ("外用药",), ("生肌", "敛疮", "拔毒", "蚀疮", "止痒", "外敷")),
    ("法:软坚散结止痛", ("软坚药", "止痛药"), ("软坚", "散结", "消瘿", "止痛")),
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))


def _softmax(x: np.ndarray, tau: float = 1.0) -> np.ndarray:
    z = (x - np.max(x)) / tau
    ez = np.exp(np.clip(z, -30.0, 0.0))
    return ez / max(1e-12, float(ez.sum()))


def _l2_rows(mat):
    if sp.issparse(mat):
        nrm = np.sqrt(np.maximum(1e-8, np.asarray(mat.multiply(mat).sum(axis=1)).ravel()))
        return sp.diags(1.0 / nrm) @ mat
    nrm = np.maximum(1e-8, np.linalg.norm(mat, axis=1, keepdims=True))
    return mat / nrm


def _topk_sparse(row: np.ndarray, k: int, min_val: float = 0.06) -> list[tuple[int, float]]:
    if row.size == 0:
        return []
    kk = min(k, row.size)
    idx = np.argpartition(-row, kk - 1)[:kk]
    items = [(int(j), float(row[j])) for j in idx if row[j] >= min_val]
    items.sort(key=lambda x: (-x[1], x[0]))
    s = sum(v for _, v in items)
    if s <= 1e-6:
        return []
    return [(j, v / s) for j, v in items]


def assign_group_folds(tkeys: list[str], n_folds: int = 5) -> np.ndarray:
    """Deterministic text_key-isolated K-fold assignment preventing twin-text OOF leakage."""
    eff_folds = max(2, min(n_folds, len(set(tkeys))))
    folds = np.zeros(len(tkeys), dtype=np.int32)
    for i, tk in enumerate(tkeys):
        h = int(hashlib.md5(tk.encode("utf-8")).hexdigest()[:8], 16)
        folds[i] = h % eff_folds
    return folds


def dual_ridge_fit_only(X: sp.csr_matrix, Y: np.ndarray, alpha: float = 3.0) -> np.ndarray:
    n = X.shape[0]
    if n == 0 or X.shape[1] == 0 or Y.shape[1] == 0:
        return np.zeros((X.shape[1], Y.shape[1]), dtype=np.float32)
    k_mat = (X @ X.T).toarray().astype(np.float64)
    a_mat = k_mat + alpha * np.eye(n, dtype=np.float64)
    dual_coef = np.linalg.solve(a_mat, Y.astype(np.float64))
    return (X.T @ dual_coef).astype(np.float32)


def group_kfold_ridge(X: sp.csr_matrix, Y: np.ndarray, folds: np.ndarray, alpha: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Twin-text-isolated Group-KFold OOF predictions + full primal skill projection matrix W."""
    oof = np.zeros((X.shape[0], Y.shape[1]), dtype=np.float32)
    unique_f = sorted(set(int(f) for f in folds))
    if len(unique_f) < 2 or X.shape[1] == 0 or Y.shape[1] == 0:
        w_full = dual_ridge_fit_only(X, Y, alpha=alpha)
        return w_full, (X @ w_full).astype(np.float32) if X.shape[1] else oof
    for f in unique_f:
        tr = folds != f
        va = folds == f
        if not np.any(tr) or not np.any(va):
            continue
        wf = dual_ridge_fit_only(X[tr], Y[tr], alpha=alpha)
        oof[va] = X[va] @ wf
    w_full = dual_ridge_fit_only(X, Y, alpha=alpha)
    return w_full, oof


def parse_formula_names(raw: str, herb_vocab: set[str] | frozenset[str] | None = None) -> list[str]:
    """Decompose compound formula strings (e.g. '二陈汤合三子养亲汤加杏仁、半夏') into valid formula names.

    Strips modification tails ('加...', '去...', '加减'), requires a valid TCM dosage-form suffix,
    and explicitly excludes canonical herb names so single herbs (e.g. '杏仁', '半夏') are never
    misclassified as formula names.
    """
    if not raw:
        return []
    s = re.sub(r"[《》「」『』（）()\[\]].*?[》」』）)\]]?", " ", raw)
    # Strip trailing modification clauses like '加杏仁、半夏' before splitting
    s = re.sub(r"(?:加味|加减|随症加减|随证加减|加|去)[^合与及并/+]*$", "", s).strip()
    out: list[str] = []
    for part in FORMULA_SPLIT_RE.split(s):
        p = re.sub(r"[^\u4e00-\u9fff]", "", part.strip())
        p = FORMULA_MODIFIER_TAIL_RE.sub("", p).strip()
        if not (2 <= len(p) <= 7):
            continue
        if p in {"汤", "散", "丸", "饮", "膏", "丹", "煎", "方", "类方", "合方", "古方", "验方", "经方", "主方", "底方"}:
            continue
        if herb_vocab and p in herb_vocab:
            continue
        if not FORMULA_VALID_SUFFIX_RE.search(p):
            continue
        if p not in out:
            out.append(p)
    return out[:3]


def _build_herb_fa_matrix(vocab: list[str], kb) -> np.ndarray:
    """Build [H, n_fa] Pharmacopoeia efficacy projection from kb.categories + KG herb_functions.

    Automatically hydrates missing kb.categories from the read-only Chinese Pharmacopoeia reference
    (`kb/herb_pharmacopoeia.json`) if kb.categories is sparse/empty (e.g., on EMR datasets without
    a local `herb_category/` directory).
    """
    h_dim = len(vocab)
    n_fa = len(CANONICAL_FA_SPECS)
    m_fa = np.zeros((h_dim, n_fa), dtype=np.float32)
    if h_dim == 0:
        return m_fa

    # Hydrate read-only pharmacopoeia categories/natures/meridians if sparse on kb
    cur_cov = sum(1 for h in vocab if getattr(kb, "categories", {}).get(h))
    if cur_cov < max(1, int(0.35 * h_dim)):
        hydrate_kb_pharmacopoeia(kb, fa_specs=CANONICAL_FA_SPECS)

    cats_map = getattr(kb, "categories", {})
    funcs_map = getattr(kb, "herb_functions", {})
    for hi, h in enumerate(vocab):
        hcats = cats_map.get(h, frozenset())
        hit_any = False
        for fi, (_, cat_names, _) in enumerate(CANONICAL_FA_SPECS):
            if any(cn in hcats for cn in cat_names):
                m_fa[hi, fi] = 1.0
                hit_any = True
        if not hit_any and funcs_map.get(h):
            fblob = " ".join(funcs_map.get(h, ()))
            for fi, (_, _, kw_hints) in enumerate(CANONICAL_FA_SPECS):
                if any(kw in fblob for kw in kw_hints):
                    m_fa[hi, fi] = 1.0
    return m_fa


def _dominant_label(
    vec: np.ndarray,
    labels: list[str] | tuple[str, ...],
    corpus_mean: np.ndarray | None = None,
    *,
    strip_prefix: int = 2,
    fallback: str = "未定",
) -> str:
    """Select the most distinctive nonzero node label; NEVER defaults an all-zero vector to index 0."""
    if vec.size == 0 or not labels or float(np.max(vec)) <= 1e-6:
        return fallback
    if corpus_mean is not None and corpus_mean.size == vec.size:
        # Lift-weighted prominence avoids ubiquitous categories (e.g., 甘草->补益) masking specific principles
        score = vec * np.log((vec + 0.05) / (corpus_mean + 0.05) + 1.0)
        best_i = int(np.argmax(score)) if float(np.max(score)) > 1e-6 else int(np.argmax(vec))
    else:
        best_i = int(np.argmax(vec))
    lbl = str(labels[best_i])
    return lbl[strip_prefix:] if len(lbl) > strip_prefix else lbl


def induce_autonomous_sign_lexicon(
    episodes: list[dict],
    n_herbs: int,
    *,
    min_df: int = 3,
    max_signs: int = 3800,
) -> list[str]:
    """Strictly causal train-only discovery of clean 1..4 char Chinese medical signs with subsumption pruning."""
    n_ep = len(episodes)
    if n_ep == 0:
        return []
    eff_min_df = 1 if n_ep < 15 else min_df
    df: collections.Counter[str] = collections.Counter()
    ep_cand_sets: list[set[str]] = []
    gold_tot = np.zeros(n_herbs, dtype=np.float32)

    for ep in episodes:
        gold_tot[ep["gold_idx"]] += 1.0
        txt = ep["text"]
        cands: set[str] = set()
        for clause in CLAUSE_SPLIT_RE.split(txt):
            if not clause:
                continue
            for ch in clause:
                if ch in TCM_MEDICAL_ROOT_CHARS:
                    cands.add(ch)
            clen = len(clause)
            for w in (2, 3, 4):
                for idx in range(clen - w + 1):
                    sub = clause[idx : idx + w]
                    if sub in GARBAGE_SYM_STOP or sub.startswith("不") or sub.endswith("不"):
                        continue
                    if sub[0] in SIGN_BOUNDARY_BAD_CHARS or sub[-1] in SIGN_BOUNDARY_BAD_CHARS:
                        continue
                    if sub[-1] in SIGN_TRAILING_BAD_CHARS:
                        continue
                    if any(ch in TCM_MEDICAL_ROOT_CHARS for ch in sub):
                        cands.add(sub)
        ep_cand_sets.append(cands)
        for s in cands:
            df[s] += 1

    base_p = gold_tot / max(1, n_ep)
    max_df = max(eff_min_df + 2, int(0.65 * n_ep) if n_ep < 40 else int(0.45 * n_ep))
    raw_valid = [s for s, c in df.items() if eff_min_df <= c <= max_df]

    # C-value / maximal-substring subsumption pruning: drop chopped 2..3-char fragments
    # whose occurrences are >= 65% nested inside a single longer valid medical phrase
    max_super_df: dict[str, int] = {}
    for t in raw_valid:
        tl = len(t)
        if tl <= 2:
            continue
        ct = df[t]
        for w in range(2, tl):
            for st in range(tl - w + 1):
                sub = t[st : st + w]
                if ct > max_super_df.get(sub, 0):
                    max_super_df[sub] = ct

    valid = sorted(
        s for s in raw_valid
        if len(s) == 1 or len(s) >= 4 or max_super_df.get(s, 0) < 0.65 * df[s]
    )
    valid_set = set(valid)
    herb_co = {s: np.zeros(n_herbs, dtype=np.float32) for s in valid}

    for ep, cands in zip(episodes, ep_cand_sets):
        g_idx = ep["gold_idx"]
        if not g_idx:
            continue
        for s in (cands & valid_set):
            herb_co[s][g_idx] += 1.0

    min_lift = 0.03 if n_ep < 30 else 0.06
    scored: list[tuple[float, str]] = []
    for s in valid:
        c = float(df[s])
        diff = (herb_co[s] / c) - base_p
        top3 = np.sort(diff)[-min(3, n_herbs) :]
        if top3.size and float(top3[-1]) >= min_lift:
            score = round(float(top3.sum()) * math.log(c + 1.5), 8)
            scored.append((score, s))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [s for _, s in scored[:max_signs]]


def compute_empirical_fa_li(
    gold_herbs: list[str],
    text: str,
    delib: DeliberativeOutput | None,
    kb,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive ground-truth Fa (20) and Li (36) vectors strictly on revealed training cases."""
    n_fa = len(CANONICAL_FA_SPECS)
    n_li = len(CANONICAL_LI_NODES)
    y_fa = np.zeros(n_fa, dtype=np.float32)
    y_li = np.zeros(n_li, dtype=np.float32)
    if not gold_herbs:
        return y_fa, y_li

    cat_counts: collections.Counter[str] = collections.Counter()
    nat_counts: collections.Counter[str] = collections.Counter()
    mer_counts: collections.Counter[str] = collections.Counter()
    herb_nat_map = getattr(kb, "herb_nature", {})
    herb_mer_map = getattr(kb, "herb_meridian", {})

    for h in set(gold_herbs):
        for c in kb.categories.get(h, ()):
            cat_counts[c] += 1
        for n in herb_nat_map.get(h, ()):
            nat_counts[n] += 1
        for m in herb_mer_map.get(h, ()):
            for mp in m.split("、"):
                mer_counts[mp] += 1

    denom = max(2.0, 0.35 * len(set(gold_herbs)))
    diag_blob = f"{delib.syndrome} {delib.principle} {' '.join(delib.pathogenesis_tags)}" if (delib and delib.ok) else ""
    for fi, (_, cat_names, kw_hints) in enumerate(CANONICAL_FA_SPECS):
        c_hit = sum(cat_counts[cn] for cn in cat_names)
        v = min(1.0, c_hit / denom)
        if v > 0.0 and any(kw in diag_blob for kw in kw_hints):
            v = min(1.0, v + 0.15)
        elif v == 0.0 and any(kw in diag_blob for kw in kw_hints):
            v = 0.25
        y_fa[fi] = v

    cold_herbs = nat_counts["寒"] + nat_counts["微寒"] + nat_counts["凉"] + nat_counts["大寒"]
    warm_herbs = nat_counts["温"] + nat_counts["微温"] + nat_counts["热"]
    gh = max(1, len(set(gold_herbs)))
    li_idx = {name: i for i, name in enumerate(CANONICAL_LI_NODES)}

    jiebiao = cat_counts["解表药"] + cat_counts["解表"]
    qingre = cat_counts["清热药"] + cat_counts["清热"]
    huatan = cat_counts["化痰止咳平喘药"] + cat_counts["化痰药"] + cat_counts["化痰"] + cat_counts["止咳平喘"]
    buyi = cat_counts["补益药"] + cat_counts["补虚"] + cat_counts["补气"] + cat_counts["补血"]
    lixue = cat_counts["理血药"] + cat_counts["补血"] + cat_counts["活血化瘀"]
    lishui = cat_counts["利水渗湿药"] + cat_counts["利水"]

    if jiebiao >= 1 and warm_herbs >= cold_herbs:
        y_li[li_idx["理:风寒束表"]] = min(1.0, 0.5 + 0.25 * jiebiao)
    if jiebiao >= 1 and (cold_herbs > warm_herbs or "风热" in diag_blob):
        y_li[li_idx["理:风热犯表"]] = min(1.0, 0.5 + 0.25 * jiebiao)
    if qingre >= 1 and (cold_herbs / gh >= 0.35 or "热" in text):
        y_li[li_idx["理:实热火盛"]] = min(1.0, max(0.55, cold_herbs / gh + 0.2))
    if cat_counts["解毒药"] >= 1 or (qingre >= 2 and any(k in text for k in ("毒", "疮", "痈"))):
        y_li[li_idx["理:热毒炽盛"]] = 0.85
    if lixue >= 1 and (cold_herbs > warm_herbs or "血" in text) and any(k in text for k in ("血", "衄", "崩")):
        y_li[li_idx["理:血热妄行"]] = 0.85
    if qingre >= 1 and (lishui + cat_counts["化湿药"]) >= 1:
        y_li[li_idx["理:湿热蕴结"]] = 0.80
    if huatan >= 1 and (cold_herbs > warm_herbs or "痰热" in diag_blob or "肺热" in text):
        y_li[li_idx["理:痰热壅盛"]] = 0.85
    if huatan >= 1 and warm_herbs >= cold_herbs and "肺热" not in text:
        y_li[li_idx["理:痰湿寒饮"]] = 0.85
    if lishui >= 2:
        y_li[li_idx["理:水湿停聚"]] = 0.85
    if (cat_counts["祛寒药"] + cat_counts["温里药"]) >= 1 or (warm_herbs / gh >= 0.55):
        y_li[li_idx["理:里寒阳虚"]] = min(1.0, 0.5 + 0.3 * (cat_counts["祛寒药"] + cat_counts["温里药"]))
    if buyi >= 1:
        if "气虚" in diag_blob or "健脾" in diag_blob or "益气" in diag_blob or mer_counts["脾经"] >= 2 or "虚" in text:
            y_li[li_idx["理:气虚不足"]] = 0.80
        if "血虚" in diag_blob or "养血" in diag_blob or "补血" in diag_blob or lixue >= 1:
            y_li[li_idx["理:血虚失养"]] = 0.75
        if cold_herbs >= 1 or "阴虚" in diag_blob or "养阴" in diag_blob or "滋阴" in diag_blob or "骨蒸" in text:
            y_li[li_idx["理:阴虚内热"]] = 0.75
        if buyi >= 2 and lixue >= 1:
            y_li[li_idx["理:气血两虚"]] = 0.75
    if cat_counts["理气药"] >= 1:
        y_li[li_idx["理:气滞不畅"]] = min(1.0, 0.45 + 0.25 * cat_counts["理气药"])
    if lixue >= 1 and warm_herbs >= cold_herbs:
        y_li[li_idx["理:瘀血阻络"]] = min(1.0, 0.45 + 0.25 * lixue)
    if (cat_counts["平肝熄风药"] + cat_counts["开窍药"]) >= 1:
        y_li[li_idx["理:风痰惊痫"]] = 0.85
    if (cat_counts["祛风湿药"] + cat_counts["祛风药"] + cat_counts["风药"]) >= 1:
        y_li[li_idx["理:风湿痹阻"]] = 0.80
    if (cat_counts["消食药"] + cat_counts["驱虫药"] + cat_counts["杀虫药"]) >= 1:
        y_li[li_idx["理:食积虫滞"]] = 0.85
    if cold_herbs >= 1 and warm_herbs >= 1:
        y_li[li_idx["理:寒热错杂"]] = 0.60

    if mer_counts["肺经"] >= 2 or any(k in text for k in ("咳", "喘", "肺", "痰")):
        y_li[li_idx["理:病位在肺"]] = max(0.70 if any(k in text for k in ("咳", "喘", "肺")) else 0.0, min(1.0, mer_counts["肺经"] / denom))
    if (mer_counts["脾经"] + mer_counts["胃经"]) >= 2 or any(k in text for k in ("呕", "吐", "泻", "腹胀")):
        y_li[li_idx["理:病位脾胃"]] = max(0.65 if any(k in text for k in ("呕", "吐", "泻")) else 0.0, min(1.0, (mer_counts["脾经"] + mer_counts["胃经"]) / (1.4 * denom)))
    if (mer_counts["肝经"] + mer_counts["胆经"]) >= 2:
        y_li[li_idx["理:病位肝胆"]] = min(1.0, (mer_counts["肝经"] + mer_counts["胆经"]) / denom)
    if mer_counts["心经"] >= 2 or cat_counts["安神药"] >= 1:
        y_li[li_idx["理:病位心神"]] = 0.80
    if mer_counts["肾经"] >= 2:
        y_li[li_idx["理:病位在肾"]] = min(1.0, mer_counts["肾经"] / denom)
    if mer_counts["大肠经"] >= 2 or cat_counts["泻下药"] >= 1:
        y_li[li_idx["理:病位大肠"]] = 0.75
    if mer_counts["膀胱经"] >= 1 or mer_counts["小肠经"] >= 1:
        y_li[li_idx["理:病位膀胱"]] = 0.65
    if (jiebiao + cat_counts["祛风湿药"] + cat_counts["祛风药"]) >= 2:
        y_li[li_idx["理:肌表经络"]] = 0.80
    if any(k in text for k in ("头", "目", "眼", "耳", "鼻")):
        y_li[li_idx["理:头目清窍"]] = 0.80
    if any(k in text for k in ("咽", "喉", "口", "牙", "齿", "舌", "唇")):
        y_li[li_idx["理:咽喉口齿"]] = 0.80
    if any(k in text for k in ("妇人", "女子", "月经", "经水", "崩", "带下", "痛经", "闭经")):
        y_li[li_idx["理:妇科冲任"]] = 0.90
    if any(k in text for k in ("产后", "妊娠", "胎", "恶露", "难产", "坐草", "乳")):
        y_li[li_idx["理:胎前产后"]] = 0.90
    if any(k in text for k in ("小儿", "婴儿", "惊风", "疳", "痘", "疹", "夜啼")):
        y_li[li_idx["理:小儿惊疳"]] = 0.90
    if cat_counts["外用药"] >= 1 or any(k in text for k in ("疮", "痈", "疽", "疔", "癣", "疥", "臁", "溃")):
        y_li[li_idx["理:外科疮疡"]] = 0.90
    if any(k in text for k in ("跌打", "金疮", "折", "扑", "扭伤", "蛇", "虫咬")):
        y_li[li_idx["理:跌打外伤"]] = 0.90
    if any(k in text for k in ("虚劳", "五劳", "七伤", "骨蒸", "劳嗽", "羸瘦")):
        y_li[li_idx["理:五劳虚损"]] = 0.90

    return y_fa, y_li


def induce_autonomous_fa_li(
    episodes: list[dict],
    vocab: list[str],
    kb,
    *,
    max_induced_li: int = 18,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Pharmacopoeia-Grounded Autonomous Fa (20) & Li (18+M) Induction.

    Combines:
      1) Materia-Medica algebraic projection of revealed gold prescriptions onto read-only
         Chinese Pharmacopoeia efficacy categories (Fa), Four Natures, and Twelve Meridians
         (with automatic pharmacopoeia/KG fallback when dataset-local herb_category is absent);
      2) Agent self-induced diagnostic pathogenesis concepts (`理:自悟·*`) selected strictly from
         revealed train deliberations by prescription excess-lift information gain.
    """
    n_tr = len(episodes)
    h_dim = len(vocab)
    m_fa = _build_herb_fa_matrix(vocab, kb)
    c_cold = np.zeros(h_dim, dtype=np.float32)
    c_warm = np.zeros(h_dim, dtype=np.float32)
    c_neut = np.zeros(h_dim, dtype=np.float32)
    mer_groups = [
        ("理:归经在肺", ("肺经",)),
        ("理:归经脾胃", ("脾经", "胃经")),
        ("理:归经肝胆", ("肝经", "胆经")),
        ("理:归经心神", ("心经", "心包经")),
        ("理:归经在肾", ("肾经",)),
        ("理:归经大肠", ("大肠经",)),
        ("理:归经膀胱小肠", ("膀胱经", "小肠经")),
        ("理:归经三焦", ("三焦经",)),
    ]
    m_mer = np.zeros((h_dim, len(mer_groups)), dtype=np.float32)
    nat_map = getattr(kb, "herb_nature", {})
    mer_map = getattr(kb, "herb_meridian", {})

    for hi, h in enumerate(vocab):
        nats = set(nat_map.get(h, ()))
        if nats & {"寒", "微寒", "凉", "大寒"}:
            c_cold[hi] = 1.0
        if nats & {"温", "微温", "热", "大热"}:
            c_warm[hi] = 1.0
        if "平" in nats:
            c_neut[hi] = 1.0
        mers: set[str] = set()
        for m_str in mer_map.get(h, ()):
            mers.update(m_str.split("、"))
        for mi, (_, m_targets) in enumerate(mer_groups):
            if any(mt in mers for mt in m_targets):
                m_mer[hi, mi] = 1.0

    y_tr = np.zeros((n_tr, h_dim), dtype=np.float32)
    g_lens = np.zeros(n_tr, dtype=np.float32)
    for i, ep in enumerate(episodes):
        y_tr[i, ep["gold_idx"]] = 1.0
        g_lens[i] = max(1.0, float(len(ep["gold_idx"])))

    denom = np.maximum(2.0, 0.35 * g_lens)[:, None]
    y_fa = np.clip((y_tr @ m_fa) / denom, 0.0, 1.0).astype(np.float32)

    cold_cnt = y_tr @ c_cold
    warm_cnt = y_tr @ c_warm
    neut_cnt = y_tr @ c_neut
    pharm_cols = [
        np.clip(cold_cnt / denom.ravel(), 0.0, 1.0),
        np.clip(warm_cnt / denom.ravel(), 0.0, 1.0),
        np.where((cold_cnt >= 1) & (warm_cnt >= 1), np.minimum(1.0, (cold_cnt + warm_cnt) / g_lens), 0.0),
        np.clip(neut_cnt / g_lens, 0.0, 1.0),
        np.clip((y_tr @ (c_warm * m_fa[:, 0])) / 1.5, 0.0, 1.0),
        np.clip((y_tr @ (c_cold * np.maximum(m_fa[:, 0], m_fa[:, 1]))) / 2.0, 0.0, 1.0),
        np.clip((y_tr @ (c_cold * m_fa[:, 8])) / 1.8, 0.0, 1.0),
        np.clip((y_tr @ (c_warm * m_fa[:, 8])) / 1.8, 0.0, 1.0),
        np.clip((y_tr @ (c_warm * m_fa[:, 4])) / 1.8, 0.0, 1.0),
        np.clip((y_tr @ (c_cold * m_fa[:, 4])) / 1.8, 0.0, 1.0),
    ]
    pharm_names = [
        "理:药性寒凉", "理:药性温热", "理:寒温并用", "理:药性甘平",
        "理:辛温宣表", "理:寒凉清泄", "理:清化痰热", "理:温化寒饮", "理:温补阳气", "理:甘寒养阴",
    ]
    mer_vals = np.clip((y_tr @ m_mer) / denom, 0.0, 1.0)
    for mi, (mname, _) in enumerate(mer_groups):
        pharm_cols.append(mer_vals[:, mi])
        pharm_names.append(mname)

    base_rate = y_tr.mean(axis=0)
    tag_buckets: dict[str, list[int]] = collections.defaultdict(list)
    for i, ep in enumerate(episodes):
        tags_i: set[str] = set()
        for gl in ep.get("gold_li", ()):
            t = str(gl).strip()
            if 2 <= len(t) <= 12:
                tags_i.add(t)
        d = ep.get("delib_obj")
        if d and d.ok:
            for tag in d.pathogenesis_tags:
                t = str(tag).strip()
                if 2 <= len(t) <= 8:
                    tags_i.add(t)
            if d.population and d.population != "通用":
                tags_i.add(f"人群·{d.population}")
        for t in tags_i:
            tag_buckets[t].append(i)

    min_sup = 2 if n_tr < 30 else max(4, n_tr // 250)
    scored_tags: list[tuple[float, str, np.ndarray]] = []
    for tag, idxs in tag_buckets.items():
        if len(idxs) < min_sup or len(idxs) > max(min_sup + 1, int(0.80 * n_tr)):
            continue
        arr = np.array(idxs, dtype=int)
        p_h = y_tr[arr].mean(axis=0)
        lift = (p_h + 0.005) / (base_rate + 0.005)
        prof = np.where((p_h >= 0.12) & (lift >= 1.25), p_h * np.minimum(2.2, np.log(np.maximum(1.0, lift)) + 0.5), 0.0)
        if np.count_nonzero(prof) < 2:
            continue
        gain = float(np.sort(p_h - base_rate)[-min(3, h_dim) :].sum()) * math.log(len(idxs) + 1.5)
        scored_tags.append((round(gain, 8), tag, prof / max(1e-6, float(np.linalg.norm(prof)))))

    scored_tags.sort(key=lambda x: (-x[0], x[1]))
    ind_cols = []
    ind_names = []
    for _, tag, prof_nrm in scored_tags[:max_induced_li]:
        ind_cols.append(np.clip((y_tr @ prof_nrm) / math.sqrt(2.0), 0.0, 1.0))
        ind_names.append(f"理:自悟·{tag}")

    all_li_names = pharm_names + ind_names
    y_li = np.column_stack(pharm_cols + ind_cols).astype(np.float32)
    return y_fa, y_li, all_li_names


def extract_hlffy_features(
    text: str,
    delib: DeliberativeOutput | None,
    kb,
    learned_signs: set[str],
    discovered_cues: dict[str, str],
    *,
    use_learned_signs: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    """Extract separated (clinical_signs [症], s2_lffy_concepts [理法方], s2_role_herbs [拟药])."""
    signs: set[str] = set()
    raw = text or ""
    style = kb.clinical_style(raw) if hasattr(kb, "clinical_style") else "历代古方"
    signs.add(f"文风:{style}")

    clean_len = len(re.sub(r"[\W_]+", "", raw))
    signs.add("详略:极简" if clean_len < 12 else ("详略:简短" if clean_len < 24 else ("详略:中等" if clean_len <= 48 else "详略:详述")))

    active_facets: list[str] = []
    for fn, kws in CLINICAL_FACETS:
        if any(kw in raw for kw in kws):
            signs.add(fn)
            active_facets.append(fn)

    ont = kb.match_kg_ontology(raw) if hasattr(kb, "match_kg_ontology") else kb.match_symptoms(raw)
    clean_ont: list[str] = []
    for t in ont:
        if t in GARBAGE_SYM_STOP or t.startswith("不") or t.endswith("不"):
            continue
        signs.add(f"症:{t}")
        clean_ont.append(t)

    if use_learned_signs and learned_signs:
        for clause in CLAUSE_SPLIT_RE.split(raw):
            if not clause:
                continue
            for ch in clause:
                if ch in learned_signs:
                    signs.add(f"症根:{ch}")
            clen = len(clause)
            for w in (2, 3, 4):
                for i in range(clen - w + 1):
                    sub = clause[i : i + w]
                    if sub in learned_signs:
                        signs.add(f"自悟症:{sub}")

    for cue in discovered_cues:
        if cue and cue in raw:
            signs.add(f"自悟词:{cue}")

    base_conj = [f"文风:{style}"] + sorted(active_facets)[:6]
    for i in range(len(base_conj)):
        for j in range(i + 1, len(base_conj)):
            signs.add(f"{base_conj[i]}∧{base_conj[j]}")

    multi_syms = [t for t in clean_ont if len(t) >= 2][:6]
    for i in range(len(multi_syms)):
        for j in range(i + 1, len(multi_syms)):
            a, b = sorted((multi_syms[i], multi_syms[j]))
            if a not in b and b not in a:
                signs.add(f"复症:{a}∧{b}")

    s2_lffy: set[str] = set()
    s2_herbs: list[str] = []
    if delib is not None and delib.ok:
        if delib.register in {"历代古方", "现代药典"} and delib.register != style:
            s2_lffy.add(f"自判文风:{delib.register}")
        if delib.population and delib.population != "通用":
            s2_lffy.add(f"自判人群:{delib.population}")
        for tag in delib.pathogenesis_tags:
            t = str(tag).strip()
            if 2 <= len(t) <= 8:
                s2_lffy.add(f"辨证:{t}")
        blob = f"{delib.syndrome} {delib.principle} {delib.formula}"
        for tag in PATHOGENESIS_VOCAB:
            if tag in blob:
                s2_lffy.add(f"辨证:{tag}")
        herb_vocab_set = set(kb.lexicon.labels) if hasattr(kb, "lexicon") else None
        for fm in parse_formula_names(delib.formula, herb_vocab=herb_vocab_set):
            s2_lffy.add(f"方骨:{fm}")
        if delib.alt_syndrome:
            for tag in PATHOGENESIS_VOCAB:
                if tag in delib.alt_syndrome:
                    s2_lffy.add(f"备选:{tag}")

        for idx, item in enumerate(delib.primary_herbs[:12]):
            h = item.get("herb", "") if isinstance(item, dict) else str(item)
            role = item.get("role", "") if isinstance(item, dict) else ""
            tier = "T1" if idx < 3 else ("T2" if idx < 5 else ("T3" if idx < 8 else "T4"))
            if h:
                s2_herbs.append(f"拟药:{h}")
                s2_herbs.append(f"拟药:{tier}:{h}")
                if role in {"君", "臣", "佐", "使"}:
                    s2_herbs.append(f"拟药角色:{role}:{h}")
        for h in delib.alt_herbs[:6]:
            if h:
                s2_herbs.append(f"拟药:ALT:{h}")

    return sorted(signs), sorted(s2_lffy), s2_herbs


def build_tfidf_matrix(
    feature_lists: list[list[str]],
    vocab_map: dict[str, int] | None = None,
    idf_vec: np.ndarray | None = None,
    *,
    min_df: int = 2,
) -> tuple[sp.csr_matrix, dict[str, int], np.ndarray]:
    n = len(feature_lists)
    if vocab_map is None:
        eff_min = 1 if n < 10 else min_df
        df = collections.Counter(f for fs in feature_lists for f in set(fs))
        feats = sorted(f for f, c in df.items() if c >= eff_min)
        vocab_map = {f: i for i, f in enumerate(feats)}
        idf_vec = np.array([math.log((n + 2.0) / (df[f] + 1.0)) + 0.8 for f in feats], dtype=np.float32)

    assert idf_vec is not None
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i, fs in enumerate(feature_lists):
        c_map = collections.Counter(f for f in fs if f in vocab_map)
        if not c_map:
            continue
        idxs = [vocab_map[f] for f in c_map]
        ws = np.array([idf_vec[j] * (1.0 + 0.3 * math.log(cnt)) for j, cnt in zip(idxs, c_map.values())], dtype=np.float32)
        nrm = float(np.linalg.norm(ws))
        if nrm > 0:
            ws /= nrm
        rows.extend([i] * len(idxs))
        cols.extend(idxs)
        vals.extend(ws.tolist())
    mat = sp.csr_matrix((vals, (rows, cols)), shape=(n, len(vocab_map)), dtype=np.float32)
    return mat, vocab_map, idf_vec


def extract_proposal_slots(case_text: str, delib: DeliberativeOutput | None, kb, h2i: dict[str, int]) -> tuple[int, list[tuple[int, int, int, int, str]]]:
    style = kb.clinical_style(case_text) if hasattr(kb, "clinical_style") else "历代古方"
    reg_name = delib.register if (delib and delib.ok and delib.register in {"历代古方", "现代药典"}) else style
    reg_i = 1 if reg_name == "现代药典" else 0
    slots: list[tuple[int, int, int, int, str]] = []
    if delib and delib.ok:
        seen: set[int] = set()
        for idx, item in enumerate(delib.primary_herbs):
            h = item.get("herb", "") if isinstance(item, dict) else str(item)
            role_s = item.get("role", "") if isinstance(item, dict) else ""
            hi = h2i.get(h)
            if hi is None or hi in seen:
                continue
            seen.add(hi)
            tier5 = 0 if idx < 3 else (1 if idx < 5 else (2 if idx < 8 else 3))
            sb3 = 0 if idx < 5 else 1
            ri = ROLE_MAP.get(role_s, -1)
            slots.append((hi, tier5, sb3, ri, h))
        for h in delib.alt_herbs:
            hi = h2i.get(h)
            if hi is None or hi in seen:
                continue
            seen.add(hi)
            slots.append((hi, 4, 2, -1, h))
    return reg_i, slots


class HLFFYMemory:
    """Explicit 4-Stage Hierarchical Li-Fa-Fang-Yao Autonomous Skill Memory (H-LFFY / DP-ASE v5).

    Causal Hierarchy:
      Stage 0 (审症): Autonomous Clinical Sign Lexicon (自悟症/症根) + noise-filtered ontology.
      Stage 1 (辨理): 36 Canonical Pathogenesis States grounded in Four-Natures & Meridian pharmacology.
      Stage 2 (立法): 20 Canonical Therapeutic Principles conditioned on [症, 理].
      Stage 3 (选方): Multi-Scale Formula-Syndrome Skill Card Library (经典方证 + 总方 + 专方),
                      verified & graduated strictly via twin-isolated Group-KFold Out-of-Fold precision lift.
      Stage 4 (遣药): Two-Phase Hierarchical Log-Odds Consolidation:
                      Phase 1 fits [理->药, 法->药, 毕业方证卡->药, 君臣自校准 + 方药契合协同];
                      Phase 2 fits [随症加减 W_jj (strictly clinical signs ONLY!)] on the residual.
      Stage 5 (类比): Differential Mean-Centered LFFY Hippocampal Precedent Memory with Adaptive Sharp Kernel.
    """

    def __init__(
        self,
        vocab: list[str],
        *,
        max_learned_signs: int = 3800,
        min_sign_df: int = 3,
        max_named_cards: int = 85,
        macro_clusters: int = 24,
        max_micro_clusters: int = 180,
        phase1_epochs: int = 7,
        phase2_epochs: int = 9,
        lr: float = 0.20,
        l2: float = 0.015,
        episodic_k: int = 30,
        episodic_power: float = 3.0,
        episodic_floor_ratio: float = 0.40,
        li_mode: str = "autonomous",
        seed: int = 42,
    ):
        self.vocab = sorted(set(vocab))
        self.h2i = {h: i for i, h in enumerate(self.vocab)}
        self.H = len(self.vocab)

        self.max_learned_signs = int(max_learned_signs)
        self.min_sign_df = int(min_sign_df)
        self.max_named_cards = int(max_named_cards)
        self.macro_clusters = int(macro_clusters)
        self.max_micro_clusters = int(max_micro_clusters)
        self.phase1_epochs = int(phase1_epochs)
        self.phase2_epochs = int(phase2_epochs)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.episodic_k = int(episodic_k)
        self.episodic_power = float(episodic_power)
        self.episodic_floor_ratio = float(episodic_floor_ratio)
        self.li_mode = str(li_mode)
        self.seed = int(seed)
        self.li_nodes: list[str] = list(CANONICAL_LI_NODES)

        # System-2 Cognitive Playbook & Discovered Cues (evolves via slow reflection)
        self.playbook: dict[str, PlaybookBullet] = {}
        self.syndrome_skills: dict[str, SyndromeSkill] = {}
        self.discovered_cues: dict[str, str] = {}
        self.next_bid: int = 1
        self.next_sid: int = 1

        # Strictly causal revealed train episodes
        self.n_cases: int = 0
        self.episodes: list[dict] = []
        self._revealed_cids: set[str] = set()

        # Consolidated Hierarchical LFFY Skill State
        self._consolidated_n: int = 0
        self.learned_signs_list: list[str] = []
        self.learned_signs: set[str] = set()
        self.grad_cards: list[FormulaSyndromeCard] = []
        self.fid_to_gidx: dict[str, int] = {}

        self.bias: np.ndarray = np.full(self.H, -3.8, dtype=np.float64)
        self.w_tier: np.ndarray = np.array([[1.4, 1.0, 0.6, 0.3, 0.4], [1.4, 1.0, 0.6, 0.3, 0.4]], dtype=np.float64)
        self.w_role: np.ndarray = np.array([0.25, 0.15, 0.05, 0.0], dtype=np.float64)
        self.w_self_herb: np.ndarray = np.zeros((2, self.H, 3), dtype=np.float64)
        self.w_confirm: float = 0.35
        self.ep_weight: float = 0.35
        self.w_sub: dict[str, np.ndarray] = {}
        self.sub_counts: dict[str, int] = {}
        self.sub_hits: dict[str, int] = {}
        self.W_jj: dict[str, np.ndarray] = {}
        self.jj_counts: dict[str, int] = {}

        self.W_li_h: np.ndarray = np.zeros((len(CANONICAL_LI_NODES), self.H), dtype=np.float64)
        self.W_fa_h: np.ndarray = np.zeros((len(CANONICAL_FA_SPECS), self.H), dtype=np.float64)
        self.W_fang_h: np.ndarray = np.zeros((0, self.H), dtype=np.float64)
        self.U_fang_g: np.ndarray = np.zeros((0, self.H), dtype=np.float64)

        # Runtime projection & precedent indices (rebuilt deterministically by consolidate_hierarchy)
        self._ready: bool = False
        self.v_sg: dict[str, int] = {}
        self.idf_sg: np.ndarray = np.zeros(0, dtype=np.float32)
        self.v_dg: dict[str, int] = {}
        self.idf_dg: np.ndarray = np.zeros(0, dtype=np.float32)
        self.v_sh: dict[str, int] = {}
        self.idf_sh: np.ndarray = np.zeros(0, dtype=np.float32)
        self.W_li: np.ndarray = np.zeros((0, len(CANONICAL_LI_NODES)), dtype=np.float32)
        self.W_fa: np.ndarray = np.zeros((0, len(CANONICAL_FA_SPECS)), dtype=np.float32)
        self.W_fang: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.W_li_txt: np.ndarray = np.zeros((0, len(CANONICAL_LI_NODES)), dtype=np.float32)
        self.W_fa_txt: np.ndarray = np.zeros((0, len(CANONICAL_FA_SPECS)), dtype=np.float32)
        self.W_fang_txt: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.W_txt_herb: np.ndarray = np.zeros((0, self.H), dtype=np.float32)

        self.mean_li: np.ndarray = np.zeros(len(CANONICAL_LI_NODES), dtype=np.float32)
        self.mean_fa: np.ndarray = np.zeros(len(CANONICAL_FA_SPECS), dtype=np.float32)
        self.mean_fang: np.ndarray = np.zeros(0, dtype=np.float32)
        self.base_rate: np.ndarray = np.zeros(self.H, dtype=np.float64)
        self.Y_prec: np.ndarray = np.zeros((0, self.H), dtype=np.float64)
        self.X_signs_tr_l2: sp.csr_matrix | None = None
        self.X_signs_tr_l2_T: sp.csc_matrix | None = None
        self.X_s2h_tr_l2: sp.csr_matrix | None = None
        self.X_s2h_tr_l2_T: sp.csc_matrix | None = None
        self.Y_li_diff_l2: np.ndarray | None = None
        self.Y_fa_diff_l2: np.ndarray | None = None
        self.Y_fang_diff_l2: np.ndarray | None = None
        self.tr_cids: list[str] = []

    def retrieve_playbook(self, max_playbook: int = 6) -> list[PlaybookBullet]:
        active = [b for b in self.playbook.values() if b.status == "active"]
        active.sort(key=lambda b: (-b.alpha / max(1.0, b.alpha + b.beta), b.created_step, b.bid))
        return active[:max_playbook]

    def update_online(
        self,
        case,
        delib: DeliberativeOutput,
        gold_herbs: list[str],
        pred_herbs: list[str],
        kb,
        *,
        fired_playbook_ids: tuple[str, ...] | list[str] = (),
    ) -> None:
        """Strictly train-only causal update upon gold prescription reveal."""
        if getattr(case, "split", "") != "train":
            raise ValueError(f"HLFFYMemory accepts ONLY revealed train cases (got split={getattr(case, 'split', '')!r})")
        if case.cid in self._revealed_cids:
            return
        g_norm = [h for h in dict.fromkeys(gold_herbs) if h in self.h2i]
        g_idx = [self.h2i[h] for h in g_norm]
        style = kb.clinical_style(case.text) if hasattr(kb, "clinical_style") else "历代古方"
        gs = set(g_norm)
        raw_p5 = len(set(delib.herbs[:5]) & gs) / 5.0 if (delib and delib.ok) else 0.0
        fin_p5 = len(set(pred_herbs[:5]) & gs) / 5.0 if pred_herbs else 0.0

        for bid in fired_playbook_ids:
            b = self.playbook.get(bid)
            if b is not None:
                b.uses += 1
                b.delta_p5_sum += fin_p5 - raw_p5
                if fin_p5 >= raw_p5 and fin_p5 >= 0.2:
                    b.alpha += 0.5
                elif fin_p5 < raw_p5:
                    b.beta += 0.5

        case_meta = getattr(case, "meta", None) or {}
        self.episodes.append({
            "cid": case.cid,
            "text": case.text,
            "style": style,
            "delib": delib.to_dict(),
            "delib_obj": delib,
            "gold": g_norm,
            "gold_idx": g_idx,
            "gold_li": list(case_meta.get("gold_li", ())),
            "gold_fa": list(case_meta.get("gold_fa", ())),
            "gold_fang": list(case_meta.get("gold_fang", ())),
            "raw_p5": round(raw_p5, 4),
            "final_p5": round(fin_p5, 4),
        })
        self._revealed_cids.add(case.cid)
        self.n_cases = len(self.episodes)

        # Lightweight online bias & self-calibration warm adaptation between full consolidations
        if g_idx:
            y = np.zeros(self.H, dtype=np.float64)
            y[g_idx] = 1.0
            reg_i, pslots = extract_proposal_slots(case.text, delib, kb, self.h2i)
            lg = self.bias.copy()
            for hi, t5, sb3, ri, _ in pslots:
                lg[hi] += self.w_tier[reg_i, t5] + self.w_self_herb[reg_i, hi, sb3] + (self.w_role[ri] if ri >= 0 else 0.0)
            err = y - _sigmoid(lg)
            step_lr = 0.04
            self.bias += step_lr * (err - 0.001 * (self.bias + 3.8))
            for hi, t5, sb3, _, _ in pslots:
                self.w_self_herb[reg_i, hi, sb3] += step_lr * (err[hi] - 0.05 * self.w_self_herb[reg_i, hi, sb3])

    def consolidate_hierarchy(self, kb) -> None:
        """Consolidate the full 4-Stage Hierarchical Li-Fa-Fang-Yao Skill Graph over revealed train episodes."""
        n_tr = len(self.episodes)
        h_dim = self.H
        if n_tr < 4:
            self._consolidated_n = n_tr
            self._ready = False
            return

        folds = assign_group_folds([text_key(ep["text"]) for ep in self.episodes], n_folds=5)
        y_tr = np.zeros((n_tr, h_dim), dtype=np.float64)
        gold_lens = np.zeros(n_tr, dtype=np.float64)
        for i, ep in enumerate(self.episodes):
            if "delib_obj" not in ep:
                ep["delib_obj"] = DeliberativeOutput.from_dict(ep["delib"])
            y_tr[i, ep["gold_idx"]] = 1.0
            gold_lens[i] = max(1, len(ep["gold_idx"]))

        m_herb_fa = _build_herb_fa_matrix(self.vocab, kb).astype(np.float64)

        if self.li_mode == "ontology_rules":
            self.li_nodes = list(CANONICAL_LI_NODES)
            y_fa = np.zeros((n_tr, len(CANONICAL_FA_SPECS)), dtype=np.float32)
            y_li = np.zeros((n_tr, len(self.li_nodes)), dtype=np.float32)
            for i, ep in enumerate(self.episodes):
                y_fa[i], y_li[i] = compute_empirical_fa_li(ep["gold"], ep["text"], ep["delib_obj"], kb)
        else:
            y_fa, y_li, self.li_nodes = induce_autonomous_fa_li(self.episodes, self.vocab, kb)

        self.base_rate = y_tr.mean(axis=0)
        inv_len_w = (1.0 / np.sqrt(np.maximum(4.5, gold_lens)))[:, None]
        self.Y_prec = (y_tr * inv_len_w * math.sqrt(6.5)).astype(np.float64)

        # Stage 0: Autonomous Clinical Sign Lexicon
        self.learned_signs_list = induce_autonomous_sign_lexicon(
            self.episodes, h_dim, min_df=self.min_sign_df, max_signs=self.max_learned_signs
        )
        self.learned_signs = set(self.learned_signs_list)

        tr_signs: list[list[str]] = []
        tr_s2_lffy: list[list[str]] = []
        tr_s2_herbs: list[list[str]] = []
        tr_slots: list[tuple[int, list[tuple[int, int, int, int, str]]]] = []
        self.sub_counts = {}
        self.sub_hits = {}

        for ep in self.episodes:
            s, l, h = extract_hlffy_features(ep["text"], ep["delib_obj"], kb, self.learned_signs, self.discovered_cues)
            tr_signs.append(s)
            tr_s2_lffy.append(l)
            tr_s2_herbs.append(h)
            reg_i, pslots = extract_proposal_slots(ep["text"], ep["delib_obj"], kb, self.h2i)
            tr_slots.append((reg_i, pslots))
            reg_l = "现代药典" if reg_i == 1 else "历代古方"
            gset = set(ep["gold"])
            for _, _, sb3, _, hname in pslots:
                if sb3 == 0:
                    sk = f"{reg_l}::{hname}"
                    self.sub_counts[sk] = self.sub_counts.get(sk, 0) + 1
                    if hname in gset:
                        self.sub_hits[sk] = self.sub_hits.get(sk, 0) + 1

        x_signs_tr, self.v_sg, self.idf_sg = build_tfidf_matrix(tr_signs, min_df=2)
        x_diag_tr, self.v_dg, self.idf_dg = build_tfidf_matrix([s + l for s, l in zip(tr_signs, tr_s2_lffy)], min_df=2)
        x_s2h_tr, self.v_sh, self.idf_sh = build_tfidf_matrix(tr_s2_herbs, min_df=2)

        # Stage 1 (辨理) & Stage 2 (立法): Post-deliberation + Pre-deliberation Text Routers
        self.W_li, p_li_oof = group_kfold_ridge(x_diag_tr, y_li, folds, alpha=3.0)
        p_li_oof = np.clip(p_li_oof, 0.0, 1.0)
        self.W_fa, p_fa_oof = group_kfold_ridge(
            sp.hstack([x_diag_tr, sp.csr_matrix(0.50 * p_li_oof)], format="csr"), y_fa, folds, alpha=3.0
        )
        p_fa_oof = np.clip(p_fa_oof, 0.0, 1.0)

        self.W_li_txt, p_li_txt_oof = group_kfold_ridge(x_signs_tr, y_li, folds, alpha=3.0)
        p_li_txt_oof = np.clip(p_li_txt_oof, 0.0, 1.0)
        self.W_fa_txt, p_fa_txt_oof = group_kfold_ridge(
            sp.hstack([x_signs_tr, sp.csr_matrix(0.50 * p_li_txt_oof)], format="csr"), y_fa, folds, alpha=3.0
        )
        p_fa_txt_oof = np.clip(p_fa_txt_oof, 0.0, 1.0)

        # Stage 3 (选方): Multi-Scale FormulaSyndromeCard Induction & Group-KFold OOF Graduation
        raw_cards: list[FormulaSyndromeCard] = []
        fang_cols: list[np.ndarray] = []
        card_profiles: list[np.ndarray] = []
        min_named_sup = 2 if n_tr < 30 else 4
        global_sign_df: collections.Counter[str] = collections.Counter(
            s for fs in tr_signs for s in set(fs) if s.startswith(("症:", "特征:", "人群:", "自悟症:"))
        )
        fa_labels = [spec[0] for spec in CANONICAL_FA_SPECS]
        corpus_fa_mean = y_fa.mean(axis=0)
        corpus_li_mean = y_li.mean(axis=0)
        classic_formulas = load_classic_formulas()
        vocab_set = set(self.vocab)

        def _verify_named_formula(fm: str, emp_herbs: list[str], p_h: np.ndarray) -> tuple[str, float]:
            """Audit whether empirical cluster core herbs match textbook Fangjixue formula composition."""
            ref_raw = classic_formulas.get(fm)
            if not ref_raw:
                return "unverified_llm_label", 0.0
            ref_norm: set[str] = set()
            for rh in ref_raw:
                if hasattr(kb, "lexicon"):
                    mapped = kb.lexicon.normalize(rh)
                    ref_norm.update(mapped or [rh])
                else:
                    ref_norm.add(rh)
            ref_in_vocab = ref_norm & vocab_set
            if not ref_in_vocab:
                return "unverified_llm_label", 0.0
            emp_pool = set(emp_herbs[:8]) | {self.vocab[j] for j in range(h_dim) if p_h[j] >= 0.28}
            overlap = len(emp_pool & ref_in_vocab)
            denom_ref = max(1, min(len(ref_in_vocab), 5))
            ratio = min(1.0, overlap / denom_ref)
            min_hits = 2 if len(ref_in_vocab) >= 2 else 1
            if overlap >= min_hits and ratio >= 0.35:
                return "verified_classic", round(float(ratio), 3)
            return "empirical_variant", round(float(ratio), 3)

        def add_candidate_card(
            name_str: str,
            kind_str: str,
            idx: np.ndarray,
            min_p: float = 0.14,
            *,
            proposed_formula: str = "",
        ) -> None:
            p_h = y_tr[idx].mean(axis=0)
            lift = (p_h + 0.004) / (self.base_rate + 0.004)
            prof = np.where((p_h >= min_p) & (lift >= 1.25), p_h * np.minimum(2.3, np.log(np.maximum(1.0, lift)) + 0.5), 0.0)
            if np.count_nonzero(prof) < 2:
                return
            prof_nrm = prof / max(1e-6, float(np.linalg.norm(prof)))
            fang_cols.append(np.clip((y_tr @ prof_nrm) / math.sqrt(2.2), 0.0, 1.0))
            card_profiles.append(prof / max(1e-6, float(prof.max())))
            top_fa = _dominant_label(y_fa[idx].mean(axis=0), fa_labels, corpus_fa_mean, strip_prefix=2, fallback="未定治法")
            top_li = _dominant_label(y_li[idx].mean(axis=0), self.li_nodes, corpus_li_mean, strip_prefix=2, fallback="未定病机")
            order = [int(j) for j in np.argsort(-prof) if prof[j] > 0][:8]
            emp_herbs = [self.vocab[j] for j in order]

            ver_status = "empirical_cluster"
            ver_overlap = 0.0
            final_name = name_str
            if kind_str == "named" and proposed_formula:
                ver_status, ver_overlap = _verify_named_formula(proposed_formula, emp_herbs, p_h)
                if ver_status == "verified_classic":
                    final_name = f"经典方证·{proposed_formula}"
                elif ver_status == "empirical_variant":
                    final_name = f"经验类方·{proposed_formula}化裁({top_fa})"
                else:
                    final_name = f"经验方簇·{proposed_formula}"

            c_cnt = collections.Counter(
                s for ii in idx for s in set(tr_signs[int(ii)])
                if "∧" not in s and s.startswith(("症:", "特征:", "人群:", "自悟症:"))
            )
            min_trig_cnt = max(2, len(idx) // 6)
            trig_scored: list[tuple[float, str]] = []
            for s, cnt in c_cnt.items():
                if cnt < min_trig_cnt:
                    continue
                p_in = cnt / max(1, len(idx))
                p_gl = global_sign_df[s] / max(1, n_tr)
                lit_bonus = 1.15 if s.startswith(("症:", "自悟症:")) else 1.0
                disc = lit_bonus * p_in * (math.log((p_in + 0.03) / (p_gl + 0.03)) + 0.35)
                if disc > 0.05:
                    trig_scored.append((round(disc, 6), s.split(":", 1)[-1]))
            trig_scored.sort(key=lambda x: (-x[0], x[1]))
            trigs: list[str] = []
            for _, t_lbl in trig_scored:
                if t_lbl not in trigs:
                    trigs.append(t_lbl)
                if len(trigs) >= 4:
                    break
            raw_cards.append(FormulaSyndromeCard(
                fid=f"F{len(raw_cards) + 1:03d}",
                name=final_name,
                kind=kind_str,
                n_cases=int(len(idx)),
                li=top_li,
                fa=top_fa,
                triggers=trigs,
                jun_herbs=emp_herbs[:2],
                chen_herbs=emp_herbs[2:5],
                zuoshi_herbs=emp_herbs[5:8],
                verification_status=ver_status,
                verification_overlap=ver_overlap,
            ))

        fm_buckets: dict[str, list[int]] = collections.defaultdict(list)
        for i, ep in enumerate(self.episodes):
            d = ep["delib_obj"]
            if d and d.ok and d.formula:
                for fm in parse_formula_names(d.formula, herb_vocab=vocab_set):
                    fm_buckets[fm].append(i)
        for fm, idxs in sorted(fm_buckets.items(), key=lambda x: (-len(x[1]), x[0])):
            if len(idxs) >= min_named_sup:
                add_candidate_card(
                    f"经典方证·{fm}",
                    "named",
                    np.array(idxs, dtype=int),
                    min_p=0.15,
                    proposed_formula=fm,
                )
            if len(raw_cards) >= self.max_named_cards:
                break

        herb_df = np.maximum(1.0, y_tr.sum(axis=0))
        herb_idf = np.log((n_tr + 2.0) / (herb_df + 1.0)) + 0.5
        z_presc = np.hstack([y_tr * herb_idf[None, :], 1.25 * y_fa, 0.95 * y_li]).astype(np.float32)
        z_presc /= np.maximum(1e-6, np.linalg.norm(z_presc, axis=1, keepdims=True))

        micro_k = min(self.max_micro_clusters, max(4, n_tr // 4) if n_tr < 40 else max(45, n_tr // 15))
        scale_specs = [
            ("macro", min(self.macro_clusters, max(2, n_tr // 4)), 2 if n_tr < 40 else 10),
            ("micro", micro_k, 2 if n_tr < 40 else 4),
        ]
        for kind_s, n_cl, min_sup in scale_specs:
            if n_tr < max(4, n_cl * 2):
                continue
            lbls = MiniBatchKMeans(
                n_clusters=n_cl,
                random_state=42 if kind_s == "macro" else 108,
                batch_size=min(256, max(16, n_tr)),
                n_init=5,
            ).fit_predict(z_presc)
            for cid_k in range(n_cl):
                idx = np.where(lbls == cid_k)[0]
                if len(idx) >= min_sup:
                    top_fa = _dominant_label(y_fa[idx].mean(axis=0), fa_labels, corpus_fa_mean, strip_prefix=2, fallback="未定治法")
                    top_li = _dominant_label(y_li[idx].mean(axis=0), self.li_nodes, corpus_li_mean, strip_prefix=2, fallback="未定病机")
                    prefix = "总方" if kind_s == "macro" else "专方"
                    add_candidate_card(f"{prefix}·{top_li}{top_fa}", kind_s, idx, min_p=0.13 if kind_s == "macro" else 0.16)

        if fang_cols:
            y_fang = np.column_stack(fang_cols).astype(np.float32)
            u_fang = np.vstack(card_profiles).astype(np.float64)
            x_fang_tr = sp.hstack(
                [x_diag_tr, 0.50 * x_s2h_tr, sp.csr_matrix(0.50 * p_li_oof), sp.csr_matrix(0.50 * p_fa_oof)],
                format="csr",
            )
            w_fang_all, p_fang_oof = group_kfold_ridge(x_fang_tr, y_fang, folds, alpha=3.0)
            p_fang_oof = np.clip(p_fang_oof, 0.0, 1.0)

            min_oof_abs = 0.08 if n_tr < 40 else 0.18
            min_oof_lift = 0.02 if n_tr < 40 else 0.05
            grad_mask = np.zeros(len(raw_cards), dtype=bool)
            for k, card in enumerate(raw_cards):
                top_c = np.argsort(-p_fang_oof[:, k])[: max(2 if n_tr < 30 else 4, card.n_cases // 2)]
                c_idx = np.argsort(-u_fang[k])[: min(5, h_dim)]
                oof_p5 = float(y_tr[top_c][:, c_idx].sum(axis=1).mean() / max(1, len(c_idx)))
                rnd_p5 = float(self.base_rate[c_idx].sum() / max(1, len(c_idx)))
                if oof_p5 >= rnd_p5 + min_oof_lift and oof_p5 >= min_oof_abs:
                    grad_mask[k] = True
                    card.oof_p5 = round(oof_p5, 4)
                    card.baseline_p5 = round(rnd_p5, 4)

            # Deduplicate near-identical graduated cards (herb-profile cosine > 0.85) so Top-3 slots stay complementary
            grad_idxs = [k for k, g in enumerate(grad_mask) if g]
            if len(grad_idxs) > 1:
                u_nrm = u_fang / np.maximum(1e-8, np.linalg.norm(u_fang, axis=1, keepdims=True))
                grad_idxs.sort(
                    key=lambda k: (
                        1 if raw_cards[k].verification_status == "verified_classic" else 0,
                        raw_cards[k].oof_p5,
                        raw_cards[k].n_cases,
                    ),
                    reverse=True,
                )
                kept_idxs: list[int] = []
                for k in grad_idxs:
                    if all(float(u_nrm[k] @ u_nrm[prev]) <= 0.85 for prev in kept_idxs):
                        kept_idxs.append(k)
                kept_set = set(kept_idxs)
                grad_mask = np.array([k in kept_set for k in range(len(raw_cards))], dtype=bool)

            self.grad_cards = [c for c, g in zip(raw_cards, grad_mask) if g]
            for new_idx, c in enumerate(self.grad_cards, 1):
                c.fid = f"F{new_idx:03d}"
            self.fid_to_gidx = {c.fid: idx for idx, c in enumerate(self.grad_cards)}

            if any(grad_mask):
                self.W_fang = w_fang_all[:, grad_mask]
                self.U_fang_g = u_fang[grad_mask]
                y_fang_g = y_fang[:, grad_mask]
                p_fang_g_tr = p_fang_oof[:, grad_mask]
                x_fang_txt_tr = sp.hstack(
                    [x_signs_tr, sp.csr_matrix(0.50 * p_li_txt_oof), sp.csr_matrix(0.50 * p_fa_txt_oof)],
                    format="csr",
                )
                self.W_fang_txt = dual_ridge_fit_only(x_fang_txt_tr, y_fang_g, alpha=3.0)
            else:
                self.W_fang = np.zeros((x_fang_tr.shape[1], 0), dtype=np.float32)
                self.U_fang_g = np.zeros((0, h_dim), dtype=np.float64)
                y_fang_g = np.zeros((n_tr, 0), dtype=np.float32)
                p_fang_g_tr = np.zeros((n_tr, 0), dtype=np.float32)
                self.W_fang_txt = np.zeros((x_signs_tr.shape[1] + len(self.li_nodes) + len(CANONICAL_FA_SPECS), 0), dtype=np.float32)
        else:
            self.grad_cards = []
            self.fid_to_gidx = {}
            self.W_fang = np.zeros((0, 0), dtype=np.float32)
            self.U_fang_g = np.zeros((0, h_dim), dtype=np.float64)
            y_fang_g = np.zeros((n_tr, 0), dtype=np.float32)
            p_fang_g_tr = np.zeros((n_tr, 0), dtype=np.float32)
            self.W_fang_txt = np.zeros((0, 0), dtype=np.float32)

        z_txt_all = sp.hstack(
            [x_signs_tr, sp.csr_matrix(0.50 * p_li_txt_oof), sp.csr_matrix(0.50 * p_fa_txt_oof)],
            format="csr",
        )
        self.W_txt_herb = dual_ridge_fit_only(z_txt_all, self.Y_prec.astype(np.float32), alpha=3.0)

        self.mean_li = y_li.mean(axis=0)
        self.mean_fa = y_fa.mean(axis=0)
        self.mean_fang = y_fang_g.mean(axis=0) if y_fang_g.shape[1] else np.zeros(0, dtype=np.float32)

        tr_li_sp = [_topk_sparse(np.maximum(0.0, p_li_oof[i] - 0.5 * self.mean_li), k=6, min_val=0.06) for i in range(n_tr)]
        tr_fa_sp = [_topk_sparse(np.maximum(0.0, p_fa_oof[i] - 0.5 * self.mean_fa), k=5, min_val=0.06) for i in range(n_tr)]
        tr_fang_sp = [
            _topk_sparse(np.maximum(0.0, p_fang_g_tr[i] - 0.5 * self.mean_fang), k=6, min_val=0.05) if y_fang_g.shape[1] else []
            for i in range(n_tr)
        ]

        # Strictly clinical signs ONLY for Stage-4 Phase-2 Jia-Jian residual (IDF-weighted, ZERO S2 LFFY concepts!)
        eff_jj_min = 2 if n_tr < 25 else 3
        sign_df = collections.Counter(s for i in range(n_tr) for s in tr_signs[i])
        valid_jj = {s for s, c in sign_df.items() if c >= eff_jj_min}
        self.jj_counts = {s: int(sign_df[s]) for s in valid_jj}
        tr_jj_w = [self._sign_idf_weights([s for s in tr_signs[i] if s in valid_jj]) for i in range(n_tr)]

        def _fit_stage4_params(fit_indices: np.ndarray, rng_seed: int):
            bias_l = np.full(h_dim, -3.8, dtype=np.float64)
            w_li_l = np.zeros((len(self.li_nodes), h_dim), dtype=np.float64)
            w_fa_l = 0.15 * m_herb_fa.T.copy()
            w_fang_l = 0.50 * self.U_fang_g.copy()
            w_tier_l = np.array([[1.4, 1.0, 0.6, 0.3, 0.4], [1.4, 1.0, 0.6, 0.3, 0.4]], dtype=np.float64)
            w_role_l = np.array([0.25, 0.15, 0.05, 0.0], dtype=np.float64)
            w_self_l = np.zeros((2, h_dim, 3), dtype=np.float64)
            w_conf_l = 0.35
            w_sub_l: dict[str, np.ndarray] = {}
            w_jj_l: dict[str, np.ndarray] = {}

            n_fit = max(1, len(fit_indices))
            rng_l = np.random.default_rng(rng_seed)
            base_lr_l = self.lr / math.sqrt(max(1.0, n_fit / 500.0))
            eff_l2_l = self.l2 * math.sqrt(500.0 / max(50.0, float(n_fit)))

            def _logits_local(i_idx: int, use_jj_l: bool):
                lg = bias_l.copy()
                fp_v = np.zeros(h_dim, dtype=np.float64)
                for j, v in tr_li_sp[i_idx]:
                    lg += v * w_li_l[j]
                for j, v in tr_fa_sp[i_idx]:
                    lg += v * w_fa_l[j]
                if w_fang_l.shape[0] > 0:
                    for j, v in tr_fang_sp[i_idx]:
                        lg += v * w_fang_l[j]
                        fp_v += v * self.U_fang_g[j]
                ch_subs_l: list[str] = []
                reg_i, pslots = tr_slots[i_idx]
                reg_l = "现代药典" if reg_i == 1 else "历代古方"
                for hi, t5, sb3, ri, hname in pslots:
                    lg[hi] += w_tier_l[reg_i, t5] + w_self_l[reg_i, hi, sb3]
                    if ri >= 0:
                        lg[hi] += w_role_l[ri]
                    if fp_v[hi] > 0.05:
                        lg[hi] += w_conf_l * fp_v[hi]
                    if sb3 == 0:
                        sk = f"{reg_l}::{hname}"
                        if self._is_chronic_sub(sk):
                            ch_subs_l.append(sk)
                if ch_subs_l:
                    sub_sc = 0.25 / math.sqrt(len(ch_subs_l))
                    for sk in ch_subs_l:
                        sv = w_sub_l.get(sk)
                        if sv is not None:
                            lg += sub_sc * sv
                if use_jj_l and tr_jj_w[i_idx]:
                    for s_k, w_s in tr_jj_w[i_idx]:
                        sv = w_jj_l.get(s_k)
                        if sv is not None:
                            lg += w_s * sv
                return lg, ch_subs_l, fp_v

            # Phase 1: Fit ONLY [理->药, 法->药, 毕业方证技能卡->药, 君臣语体自校准 + 方药契合协同]
            for ep_idx in range(self.phase1_epochs):
                slr = base_lr_l / (1.0 + 0.25 * ep_idx)
                for i_raw in rng_l.permutation(fit_indices):
                    i = int(i_raw)
                    lg, _, fang_prior_vec = _logits_local(i, use_jj_l=False)
                    y = y_tr[i]
                    pw = 1.0 + 0.25 * min(2.5, 7.5 / max(2.0, gold_lens[i]))
                    p = _sigmoid(lg)
                    sm = _softmax(lg, tau=1.0)
                    err = 0.80 * np.where(y > 0.5, pw * (y - p), y - p) + 0.20 * ((y / max(1.0, gold_lens[i])) - sm) * min(6.0, gold_lens[i])

                    bias_l += slr * (err - 0.0005 * (bias_l + 3.8))
                    for j, v in tr_li_sp[i]:
                        w_li_l[j] += slr * (v * err - eff_l2_l * w_li_l[j])
                    for j, v in tr_fa_sp[i]:
                        w_fa_l[j] += slr * (v * err - eff_l2_l * w_fa_l[j])
                    for j, v in tr_fang_sp[i]:
                        w_fang_l[j] += slr * (v * err - eff_l2_l * w_fang_l[j])
                    reg_i, pslots = tr_slots[i]
                    for hi, t5, sb3, ri, _ in pslots:
                        w_tier_l[reg_i, t5] += 0.04 * slr * (err[hi] - 0.02 * w_tier_l[reg_i, t5])
                        if ri >= 0:
                            w_role_l[ri] += 0.03 * slr * (err[hi] - 0.02 * w_role_l[ri])
                        w_self_l[reg_i, hi, sb3] += slr * (err[hi] - 0.05 * w_self_l[reg_i, hi, sb3])
                        if fang_prior_vec[hi] > 0.05:
                            w_conf_l = float(np.clip(w_conf_l + 0.01 * slr * err[hi] * fang_prior_vec[hi], 0.0, 1.2))

            # Phase 2: Fit Sparse IDF-weighted 随症加减 W_jj on Residual
            for ep_idx in range(self.phase2_epochs):
                slr = base_lr_l / (1.0 + 0.25 * ep_idx)
                lffy_lr = 0.25 * slr
                for i_raw in rng_l.permutation(fit_indices):
                    i = int(i_raw)
                    act_w = tr_jj_w[i]
                    lg, ch_subs, _ = _logits_local(i, use_jj_l=True)
                    y = y_tr[i]
                    pw = 1.0 + 0.25 * min(2.5, 7.5 / max(2.0, gold_lens[i]))
                    p = _sigmoid(lg)
                    sm = _softmax(lg, tau=1.0)
                    err = 0.80 * np.where(y > 0.5, pw * (y - p), y - p) + 0.20 * ((y / max(1.0, gold_lens[i])) - sm) * min(6.0, gold_lens[i])

                    bias_l += lffy_lr * (err - 0.0005 * (bias_l + 3.8))
                    for j, v in tr_li_sp[i]:
                        w_li_l[j] += lffy_lr * (v * err - eff_l2_l * w_li_l[j])
                    for j, v in tr_fa_sp[i]:
                        w_fa_l[j] += lffy_lr * (v * err - eff_l2_l * w_fa_l[j])
                    for j, v in tr_fang_sp[i]:
                        w_fang_l[j] += lffy_lr * (v * err - eff_l2_l * w_fang_l[j])
                    reg_i, pslots = tr_slots[i]
                    for hi, t5, sb3, _, _ in pslots:
                        w_self_l[reg_i, hi, sb3] += lffy_lr * (err[hi] - 0.05 * w_self_l[reg_i, hi, sb3])
                    if ch_subs:
                        sub_sc = 0.25 / math.sqrt(len(ch_subs))
                        for sk in ch_subs:
                            sv = w_sub_l.get(sk)
                            if sv is None:
                                sv = np.zeros(h_dim, dtype=np.float64)
                                w_sub_l[sk] = sv
                            sv += sub_sc * slr * (err - 0.06 * sv)
                    for s_k, w_s in act_w:
                        vec = w_jj_l.get(s_k)
                        if vec is None:
                            vec = np.zeros(h_dim, dtype=np.float64)
                            w_jj_l[s_k] = vec
                        vec += slr * (w_s * err - eff_l2_l * vec)

            pruned_jj_l: dict[str, np.ndarray] = {}
            for s_k, vec in w_jj_l.items():
                sv = np.zeros(h_dim, dtype=np.float64)
                for j in np.argsort(-vec)[:18]:
                    if vec[j] >= 0.05:
                        sv[j] = vec[j]
                for j in np.argsort(vec)[:10]:
                    if vec[j] <= -0.05:
                        sv[j] = vec[j]
                if np.any(sv != 0.0):
                    pruned_jj_l[s_k] = sv
            return bias_l, w_li_l, w_fa_l, w_fang_l, w_tier_l, w_role_l, w_self_l, w_conf_l, w_sub_l, pruned_jj_l

        # Stage 4: Two-Phase Hierarchical Log-Odds Consolidation on all revealed training episodes
        (
            self.bias,
            self.W_li_h,
            self.W_fa_h,
            self.W_fang_h,
            self.w_tier,
            self.w_role,
            self.w_self_herb,
            self.w_confirm,
            self.w_sub,
            self.W_jj,
        ) = _fit_stage4_params(np.arange(n_tr, dtype=int), self.seed + n_tr)

        self.X_signs_tr_l2 = _l2_rows(x_signs_tr)
        self.X_signs_tr_l2_T = self.X_signs_tr_l2.T.tocsc()
        self.X_s2h_tr_l2 = _l2_rows(x_s2h_tr)
        self.X_s2h_tr_l2_T = self.X_s2h_tr_l2.T.tocsc()
        self.Y_li_diff_l2 = _l2_rows(y_li - self.mean_li[None, :])
        self.Y_fa_diff_l2 = _l2_rows(y_fa - self.mean_fa[None, :])
        self.Y_fang_diff_l2 = _l2_rows(y_fang_g - self.mean_fang[None, :]) if y_fang_g.shape[1] else None
        self.tr_cids = [ep["cid"] for ep in self.episodes]

        # Strictly train-only twin-isolated OOF calibration of neocortical vs episodic blend weight `ep_weight`
        cal_fold_ids = [0, 1] if (n_tr <= 1000 and len(set(int(f) for f in folds)) >= 3) else [0]
        p_neo_va_list: list[np.ndarray] = []
        p_ep_va_list: list[np.ndarray] = []
        y_va_list: list[np.ndarray] = []
        for cal_f in cal_fold_ids:
            va_idx = np.where(folds == cal_f)[0]
            tr_idx = np.where(folds != cal_f)[0]
            if n_tr < 40 or len(va_idx) < 8 or len(tr_idx) < 20:
                continue
            (b_c, wli_c, wfa_c, wfg_c, wt_c, wr_c, wsh_c, wc_c, wsub_c, wjj_c) = _fit_stage4_params(
                tr_idx, self.seed + n_tr + 7 + cal_f
            )
            p_neo_va = np.zeros((len(va_idx), h_dim), dtype=np.float64)
            p_ep_va = np.zeros((len(va_idx), h_dim), dtype=np.float64)
            sim_sg_m = (self.X_signs_tr_l2[va_idx] @ self.X_signs_tr_l2[tr_idx].T).toarray()
            sim_sh_m = (self.X_s2h_tr_l2[va_idx] @ self.X_s2h_tr_l2[tr_idx].T).toarray()
            sim_li_m = _l2_rows(p_li_oof[va_idx] - self.mean_li[None, :]) @ self.Y_li_diff_l2[tr_idx].T
            sim_fa_m = _l2_rows(p_fa_oof[va_idx] - self.mean_fa[None, :]) @ self.Y_fa_diff_l2[tr_idx].T
            sim_fg_m = (
                _l2_rows(p_fang_g_tr[va_idx] - self.mean_fang[None, :]) @ self.Y_fang_diff_l2[tr_idx].T
                if (self.Y_fang_diff_l2 is not None and p_fang_g_tr.shape[1] > 0)
                else np.zeros((len(va_idx), len(tr_idx)), dtype=np.float64)
            )
            sim_all = (
                0.50 * sim_sg_m
                + 0.30 * sim_sh_m
                + 0.05 * np.maximum(0.0, sim_li_m)
                + 0.05 * np.maximum(0.0, sim_fa_m)
                + 0.10 * np.maximum(0.0, sim_fg_m)
            )
            k_ep_c = min(self.episodic_k, len(tr_idx))
            y_prec_tr = self.Y_prec[tr_idx]
            for r_i, orig_i in enumerate(va_idx):
                i_int = int(orig_i)
                lg = b_c.copy()
                fp_v = np.zeros(h_dim, dtype=np.float64)
                for j, v in tr_li_sp[i_int]:
                    lg += v * wli_c[j]
                for j, v in tr_fa_sp[i_int]:
                    lg += v * wfa_c[j]
                if wfg_c.shape[0] > 0:
                    for j, v in tr_fang_sp[i_int]:
                        lg += v * wfg_c[j]
                        fp_v += v * self.U_fang_g[j]
                reg_i, pslots = tr_slots[i_int]
                reg_l = "现代药典" if reg_i == 1 else "历代古方"
                ch_s = []
                for hi, t5, sb3, ri, hname in pslots:
                    lg[hi] += wt_c[reg_i, t5] + wsh_c[reg_i, hi, sb3]
                    if ri >= 0:
                        lg[hi] += wr_c[ri]
                    if fp_v[hi] > 0.05:
                        lg[hi] += wc_c * fp_v[hi]
                    if sb3 == 0:
                        sk = f"{reg_l}::{hname}"
                        if self._is_chronic_sub(sk):
                            ch_s.append(sk)
                if ch_s:
                    sub_sc = 0.25 / math.sqrt(len(ch_s))
                    for sk in ch_s:
                        sv = wsub_c.get(sk)
                        if sv is not None:
                            lg += sub_sc * sv
                for s_k, w_s in tr_jj_w[i_int]:
                    sv = wjj_c.get(s_k)
                    if sv is not None:
                        lg += w_s * sv
                p_neo_va[r_i] = _sigmoid(lg)

                sv_r = sim_all[r_i]
                top_nb = np.argpartition(-sv_r, k_ep_c - 1)[:k_ep_c]
                s_top = np.maximum(0.0, sv_r[top_nb])
                ms = float(s_top.max()) if s_top.size else 0.0
                s_filt = np.where(s_top >= self.episodic_floor_ratio * ms, s_top, 0.0)
                w_nb = s_filt ** self.episodic_power
                if w_nb.sum() > 1e-8:
                    p_ep_va[r_i] = (w_nb @ y_prec_tr[top_nb]) / (w_nb.sum() + 0.20)
            p_neo_va_list.append(p_neo_va)
            p_ep_va_list.append(p_ep_va)
            y_va_list.append(y_tr[va_idx])

        if p_neo_va_list:
            p_neo_all = np.vstack(p_neo_va_list)
            p_ep_all = np.vstack(p_ep_va_list)
            y_va = np.vstack(y_va_list)
            best_w = 0.35
            best_p5 = -1.0
            kk = min(5, h_dim)
            row_ar = np.arange(len(y_va))[:, None]
            for cand_w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                blend = (1.0 - cand_w) * p_neo_all + cand_w * p_ep_all
                t5_idx = np.argpartition(-blend, kk - 1, axis=1)[:, :kk]
                p5 = float(y_va[row_ar, t5_idx].sum(axis=1).mean() / max(1, kk))
                if p5 > best_p5:
                    best_p5 = p5
                    best_w = cand_w
            self.ep_weight = float(best_w)
        else:
            self.ep_weight = 0.35

        self._consolidated_n = n_tr
        self._ready = True

    def _sign_idf_weights(self, signs: list[str]) -> list[tuple[str, float]]:
        """L2-normalized Stage-0 IDF weights for clinical signs (down-weights generic boilerplate)."""
        if not signs:
            return []
        raw_w: list[tuple[str, float]] = []
        sq_sum = 0.0
        has_idf = self.idf_sg.size > 0
        for s in signs:
            idx = self.v_sg.get(s)
            w = float(self.idf_sg[idx]) if (has_idf and idx is not None and idx < self.idf_sg.size) else 1.0
            raw_w.append((s, w))
            sq_sum += w * w
        inv_nrm = 1.0 / max(1e-8, math.sqrt(sq_sum))
        return [(s, w * inv_nrm) for s, w in raw_w]

    def _is_chronic_sub(self, sk: str) -> bool:
        cnt = self.sub_counts.get(sk, 0)
        return cnt >= 5 and (self.sub_hits.get(sk, 0) / cnt) < 0.30

    def _compute_logits(
        self,
        li_sp: list[tuple[int, float]],
        fa_sp: list[tuple[int, float]],
        fang_sp: list[tuple[int, float]],
        slots: tuple[int, list[tuple[int, int, int, int, str]]],
        act_s: list[str],
        *,
        use_li_fa: bool = True,
        use_fang: bool = True,
        use_sc: bool = True,
        use_jj: bool = True,
    ) -> tuple[np.ndarray, list[str], np.ndarray]:
        lg = self.bias.copy()
        fang_prior_vec = np.zeros(self.H, dtype=np.float64)
        if use_li_fa:
            for j, v in li_sp:
                lg += v * self.W_li_h[j]
            for j, v in fa_sp:
                lg += v * self.W_fa_h[j]
        if use_fang and self.W_fang_h.shape[0] > 0:
            for j, v in fang_sp:
                lg += v * self.W_fang_h[j]
                fang_prior_vec += v * self.U_fang_g[j]
        ch_subs: list[str] = []
        if use_sc:
            reg_i, pslots = slots
            reg_l = "现代药典" if reg_i == 1 else "历代古方"
            for hi, t5, sb3, ri, hname in pslots:
                lg[hi] += self.w_tier[reg_i, t5] + self.w_self_herb[reg_i, hi, sb3]
                if ri >= 0:
                    lg[hi] += self.w_role[ri]
                if use_fang and fang_prior_vec[hi] > 0.05:
                    lg[hi] += self.w_confirm * fang_prior_vec[hi]
                if sb3 == 0:
                    sk = f"{reg_l}::{hname}"
                    if self._is_chronic_sub(sk):
                        ch_subs.append(sk)
            if ch_subs:
                sub_sc = 0.25 / math.sqrt(len(ch_subs))
                for sk in ch_subs:
                    sv = self.w_sub.get(sk)
                    if sv is not None:
                        lg += sub_sc * sv
        if use_jj and act_s:
            for s, w_s in self._sign_idf_weights(act_s):
                v = self.W_jj.get(s)
                if v is not None:
                    lg += w_s * v
        return lg, ch_subs, fang_prior_vec

    def make_consultation_packet(self, case_text: str, kb) -> dict | None:
        """Confidence-gated Pre-Deliberation LFFY Consultation Packet (prevents Anchor Hijacking on unfamiliar cases)."""
        if not self._ready or self._consolidated_n < 16 or self.X_signs_tr_l2 is None:
            return None
        s_feats, _, _ = extract_hlffy_features(case_text, None, kb, self.learned_signs, self.discovered_cues)
        x_q, _, _ = build_tfidf_matrix([s_feats], self.v_sg, self.idf_sg)
        if x_q.nnz == 0:
            return None
        sims = (x_q @ self.X_signs_tr_l2_T).toarray().ravel() if self.X_signs_tr_l2_T is not None else (_l2_rows(x_q) @ self.X_signs_tr_l2.T).toarray().ravel()
        max_sim = float(sims.max()) if sims.size else 0.0
        p_li = np.clip((x_q @ self.W_li_txt).ravel(), 0.0, 1.0)
        p_fa = np.clip((sp.hstack([x_q, sp.csr_matrix(0.50 * p_li[None, :])], format="csr") @ self.W_fa_txt).ravel(), 0.0, 1.0)
        if self.W_fang_txt.shape[1] > 0:
            p_fg = np.clip(
                (sp.hstack([x_q, sp.csr_matrix(0.50 * p_li[None, :]), sp.csr_matrix(0.50 * p_fa[None, :])], format="csr") @ self.W_fang_txt).ravel(),
                0.0,
                1.0,
            )
        else:
            p_fg = np.zeros(0, dtype=np.float32)

        max_fg = float(p_fg.max()) if p_fg.size else 0.0
        if self._consolidated_n >= 40 and max_sim < 0.30 and max_fg < 0.22:
            return None

        top_li = [self.li_nodes[int(j)][2:] for j in np.argsort(-p_li)[:3] if p_li[j] >= (0.12 if self._consolidated_n < 40 else 0.22)]
        top_fa = [CANONICAL_FA_SPECS[int(j)][0][2:] for j in np.argsort(-p_fa)[:3] if p_fa[j] >= (0.12 if self._consolidated_n < 40 else 0.22)]
        top_cards = [
            self.grad_cards[int(k)].consultation_view()
            for k in np.argsort(-p_fg)[:3]
            if p_fg[k] >= (0.10 if self._consolidated_n < 40 else 0.16)
        ]

        emp_herbs: list[str] = []
        if max_sim >= (0.20 if self._consolidated_n < 40 else 0.35) or max_fg >= (0.15 if self._consolidated_n < 40 else 0.25):
            z_q = sp.hstack([x_q, sp.csr_matrix(0.50 * p_li[None, :]), sp.csr_matrix(0.50 * p_fa[None, :])], format="csr")
            s_h = (z_q @ self.W_txt_herb).ravel()
            k_nb = min(25, len(sims))
            top_nb = np.argpartition(-sims, k_nb - 1)[:k_nb]
            w_nb = np.maximum(0.0, sims[top_nb]) ** 3.0
            ep_h = (w_nb @ self.Y_prec[top_nb]) / (w_nb.sum() + 0.20) if w_nb.sum() > 1e-6 else np.zeros(self.H)
            comb_h = 0.50 * s_h + 0.50 * ep_h
            emp_herbs = [
                self.vocab[int(j)]
                for j in np.argsort(-comb_h)[:8]
                if comb_h[j] >= 0.16 and (self._consolidated_n < 40 or self.base_rate[j] < 0.38)
            ][:6]

        if not top_cards and not emp_herbs:
            return None
        style = kb.clinical_style(case_text) if hasattr(kb, "clinical_style") else "历代古方"
        return {
            "detected_register": style,
            "confidence": round(max(max_sim, max_fg), 2),
            "inferred_li": top_li,
            "inferred_fa": top_fa,
            "matched_formula_cards": top_cards,
            "empirical_jiajian": emp_herbs,
        }

    def _single_track_components(
        self,
        case_text: str,
        delib: DeliberativeOutput | None,
        kb,
        *,
        boost_fids: tuple[str, ...] | list[str] = (),
        fit_level: str = "",
        exclude_cid: str = "",
        ablate: dict | None = None,
    ) -> dict:
        ab = ablate or {}
        use_li_fa = ab.get("use_li_fa", True)
        use_fang = ab.get("use_fang_cards", True)
        use_sc = ab.get("use_self_cal", True)
        use_jj = ab.get("use_jiajian", True)
        use_ls = ab.get("use_learned_signs", True)
        use_ep = ab.get("use_episodic", True)
        use_diff_ep = ab.get("use_diff_lffy_ep", True) and (use_li_fa or use_fang)

        s, l, h = extract_hlffy_features(
            case_text, delib, kb, self.learned_signs, self.discovered_cues, use_learned_signs=use_ls
        )
        slots = extract_proposal_slots(case_text, delib, kb, self.h2i)

        if not self._ready or self._consolidated_n < 4:
            lg, _, _ = self._compute_logits([], [], [], slots, [], use_li_fa=False, use_fang=False, use_sc=use_sc, use_jj=False)
            p_neo = _sigmoid(lg)
            return {
                "prob": p_neo, "p_neo": p_neo, "p_ep": np.zeros(self.H), "signs": s,
                "p_li": np.zeros(len(self.li_nodes)), "p_fa": np.zeros(len(CANONICAL_FA_SPECS)),
                "p_fang": np.zeros(len(self.grad_cards)), "li_sp": [], "fa_sp": [], "fang_sp": [],
                "slots": slots, "act_jj": [], "top_precs": [], "fang_prior_vec": np.zeros(self.H),
            }

        x_sg_q, _, _ = build_tfidf_matrix([s], self.v_sg, self.idf_sg)
        x_dg_q, _, _ = build_tfidf_matrix([s + l], self.v_dg, self.idf_dg)
        x_sh_q, _, _ = build_tfidf_matrix([h], self.v_sh, self.idf_sh)

        p_li = np.clip((x_dg_q @ self.W_li).ravel(), 0.0, 1.0)
        p_fa = np.clip((sp.hstack([x_dg_q, sp.csr_matrix(0.50 * p_li[None, :])], format="csr") @ self.W_fa).ravel(), 0.0, 1.0)
        if self.W_fang.shape[1] > 0:
            x_fg_q = sp.hstack(
                [x_dg_q, 0.50 * x_sh_q, sp.csr_matrix(0.50 * p_li[None, :]), sp.csr_matrix(0.50 * p_fa[None, :])],
                format="csr",
            )
            p_fang = np.clip((x_fg_q @ self.W_fang).ravel(), 0.0, 1.0)
            for fid in boost_fids:
                gidx = self.fid_to_gidx.get(fid)
                if gidx is not None:
                    p_fang[gidx] = min(1.0, p_fang[gidx] + (0.25 if fit_level == "high" else 0.12))
        else:
            p_fang = np.zeros(0, dtype=np.float32)

        li_sp = _topk_sparse(np.maximum(0.0, p_li - 0.5 * self.mean_li), k=6, min_val=0.06)
        fa_sp = _topk_sparse(np.maximum(0.0, p_fa - 0.5 * self.mean_fa), k=5, min_val=0.06)
        fang_sp = _topk_sparse(np.maximum(0.0, p_fang - 0.5 * self.mean_fang), k=6, min_val=0.05) if p_fang.size else []
        act_jj = [f for f in s if f in self.W_jj]

        lg, _, fang_prior_vec = self._compute_logits(
            li_sp, fa_sp, fang_sp, slots, act_jj,
            use_li_fa=use_li_fa, use_fang=use_fang, use_sc=use_sc, use_jj=use_jj,
        )
        p_neo = _sigmoid(lg)

        top_precs: list[dict] = []
        if use_ep and self.X_signs_tr_l2 is not None and self._consolidated_n >= 8:
            n_tr = self._consolidated_n
            sim_sg = (x_sg_q @ self.X_signs_tr_l2_T).toarray().ravel() if (x_sg_q.nnz and self.X_signs_tr_l2_T is not None) else np.zeros(n_tr)
            sim_sh = (x_sh_q @ self.X_s2h_tr_l2_T).toarray().ravel() if (x_sh_q.nnz and self.X_s2h_tr_l2_T is not None) else np.zeros(n_tr)
            if use_diff_ep and self.Y_li_diff_l2 is not None and self.Y_fa_diff_l2 is not None:
                sim_li = (_l2_rows((p_li - self.mean_li)[None, :]) @ self.Y_li_diff_l2.T).ravel() if use_li_fa else np.zeros(n_tr)
                sim_fa = (_l2_rows((p_fa - self.mean_fa)[None, :]) @ self.Y_fa_diff_l2.T).ravel() if use_li_fa else np.zeros(n_tr)
                sim_fg = (
                    (_l2_rows((p_fang - self.mean_fang)[None, :]) @ self.Y_fang_diff_l2.T).ravel()
                    if (use_fang and p_fang.size and self.Y_fang_diff_l2 is not None)
                    else np.zeros(n_tr)
                )
                sim_vec = 0.50 * sim_sg + 0.30 * sim_sh + 0.05 * np.maximum(0.0, sim_li) + 0.05 * np.maximum(0.0, sim_fa) + 0.10 * np.maximum(0.0, sim_fg)
            else:
                sim_vec = 0.65 * sim_sg + 0.35 * sim_sh

            if exclude_cid:
                for ii, cid in enumerate(self.tr_cids):
                    if cid == exclude_cid:
                        sim_vec[ii] = -1.0

            k_ep = min(self.episodic_k, n_tr)
            top_nb = np.argpartition(-sim_vec, k_ep - 1)[:k_ep]
            s_top = np.maximum(0.0, sim_vec[top_nb])
            ms = float(s_top.max()) if s_top.size else 0.0
            s_filt = np.where(s_top >= self.episodic_floor_ratio * ms, s_top, 0.0)
            w_nb = s_filt ** self.episodic_power
            p_ep = (w_nb @ self.Y_prec[top_nb]) / (w_nb.sum() + 0.20) if w_nb.sum() > 1e-8 else np.zeros(self.H)

            ord_nb = np.argsort(-s_top)[:3]
            top_precs = [
                {"cid": self.tr_cids[int(top_nb[o])], "sim": round(float(s_top[o]), 3)}
                for o in ord_nb
                if s_top[o] > 0.0
            ]
            eff_ep_w = float(self.ep_weight)
            prob = (1.0 - eff_ep_w) * p_neo + eff_ep_w * p_ep
        else:
            p_ep = np.zeros(self.H, dtype=np.float64)
            prob = p_neo

        return {
            "prob": prob, "p_neo": p_neo, "p_ep": p_ep, "signs": s,
            "p_li": p_li, "p_fa": p_fa, "p_fang": p_fang,
            "li_sp": li_sp, "fa_sp": fa_sp, "fang_sp": fang_sp,
            "slots": slots, "act_jj": act_jj, "top_precs": top_precs,
            "fang_prior_vec": fang_prior_vec,
        }

    def predict_with_trace(
        self,
        case_text: str,
        d1: DeliberativeOutput | None,
        kb,
        *,
        d2: DeliberativeOutput | None = None,
        consulted_herbs: list[str] | None = None,
        fit_level: str = "mismatch",
        adopted_fids: tuple[str, ...] | list[str] = (),
        consultation_fired: bool = False,
        playbook_ids: list[str] | None = None,
        top_k: int = 10,
        exclude_cid: str = "",
        ablate_flags: dict | None = None,
    ) -> tuple[list[str], LFFYAuditTrace]:
        """Execute 4-Stage Hierarchical Li-Fa-Fang-Yao inference with per-herb explainable attribution."""
        ab = ablate_flags or {}
        c1 = self._single_track_components(case_text, d1, kb, exclude_cid=exclude_cid, ablate=ab)
        prob = c1["prob"]

        use_dual = ab.get("use_dual_consult", True)
        if use_dual and d2 is not None and d2.ok and fit_level in {"high", "partial"}:
            cons_list = list(consulted_herbs or [])
            if len(cons_list) >= 3:
                seen_c = set(cons_list)
                full_prim = [
                    {"herb": h, "role": "君" if idx < 2 else ("臣" if idx < 5 else "佐")}
                    for idx, h in enumerate(cons_list)
                ]
                for item in d2.primary_herbs:
                    h_d2 = item.get("herb", "") if isinstance(item, dict) else str(item)
                    if h_d2 and h_d2 not in seen_c and len(full_prim) < 12:
                        seen_c.add(h_d2)
                        full_prim.append({"herb": h_d2, "role": "佐"})
                d_eff = DeliberativeOutput(
                    register=d2.register,
                    population=d2.population,
                    pathogenesis_tags=d2.pathogenesis_tags,
                    syndrome=d2.syndrome,
                    principle=d2.principle,
                    formula=d2.formula,
                    primary_herbs=full_prim,
                    alt_syndrome=d2.alt_syndrome,
                    alt_herbs=[h for h in (list(d2.alt_herbs) + (d1.herbs[:6] if d1 else [])) if h and h not in seen_c][:6],
                    ok=True,
                )
            else:
                d_eff = d2
            c2 = self._single_track_components(
                case_text, d_eff, kb, boost_fids=adopted_fids, fit_level=fit_level, exclude_cid=exclude_cid, ablate=ab
            )
            w2 = 0.45 if fit_level == "high" else 0.28
            prob = (1.0 - w2) * c1["prob"] + w2 * c2["prob"]

        # 100% 十八反 / 十九畏 safety enforcement
        chosen: list[str] = []
        chosen_idx: list[int] = []
        blocked: list[str] = []
        for hi in np.argsort(-prob):
            hi_int = int(hi)
            hname = self.vocab[hi_int]
            if kb.safety.violations(chosen + [hname]):
                if len(blocked) < 5:
                    blocked.append(hname)
                continue
            chosen.append(hname)
            chosen_idx.append(hi_int)
            if len(chosen) >= top_k:
                break

        # Build explicit 4-stage doctor-readable LFFYAuditTrace
        p_li, p_fa, p_fang = c1["p_li"], c1["p_fa"], c1["p_fang"]
        inf_li = [
            {"node": self.li_nodes[int(j)], "prob": round(float(p_li[j]), 3)}
            for j in np.argsort(-p_li)[:4]
            if p_li.size and p_li[j] >= 0.12
        ]
        inf_fa = [
            {"node": CANONICAL_FA_SPECS[int(j)][0], "prob": round(float(p_fa[j]), 3)}
            for j in np.argsort(-p_fa)[:4]
            if p_fa.size and p_fa[j] >= 0.12
        ]
        act_cards = [
            {
                "fid": self.grad_cards[int(k)].fid,
                "name": self.grad_cards[int(k)].name,
                "kind": self.grad_cards[int(k)].kind,
                "li": self.grad_cards[int(k)].li,
                "fa": self.grad_cards[int(k)].fa,
                "prob": round(float(p_fang[k]), 3),
                "core_herbs": self.grad_cards[int(k)].core_herbs,
            }
            for k in np.argsort(-p_fang)[:4]
            if p_fang.size and p_fang[k] >= 0.08
        ]

        explanations: list[dict] = []
        li_sp, fa_sp, fang_sp = c1["li_sp"], c1["fa_sp"], c1["fang_sp"]
        reg_i, pslots = c1["slots"]
        slot_map = {hi_s: (t5, sb3, ri) for hi_s, t5, sb3, ri, _ in pslots}
        act_jj = c1["act_jj"]
        act_jj_w = self._sign_idf_weights(act_jj) if act_jj else []

        for hi_int in chosen_idx[:5]:
            li_c = sum(v * float(self.W_li_h[j, hi_int]) for j, v in li_sp) if ab.get("use_li_fa", True) else 0.0
            fa_c = sum(v * float(self.W_fa_h[j, hi_int]) for j, v in fa_sp) if ab.get("use_li_fa", True) else 0.0
            fang_c = 0.0
            best_card = ""
            best_card_v = 0.0
            if ab.get("use_fang_cards", True) and self.W_fang_h.shape[0] > 0:
                for j, v in fang_sp:
                    cv = v * float(self.W_fang_h[j, hi_int])
                    fang_c += cv
                    if cv > best_card_v:
                        best_card_v = cv
                        best_card = f"{self.grad_cards[j].fid}:{self.grad_cards[j].name}"
            sc_c = 0.0
            if ab.get("use_self_cal", True) and hi_int in slot_map:
                t5, sb3, ri = slot_map[hi_int]
                sc_c = float(self.w_tier[reg_i, t5] + self.w_self_herb[reg_i, hi_int, sb3] + (self.w_role[ri] if ri >= 0 else 0.0))
                if ab.get("use_fang_cards", True) and c1["fang_prior_vec"][hi_int] > 0.05:
                    sc_c += float(self.w_confirm * c1["fang_prior_vec"][hi_int])
            jj_c = 0.0
            best_sign = ""
            best_sign_v = 0.0
            if ab.get("use_jiajian", True) and act_jj_w:
                for s_name, w_s in act_jj_w:
                    sv = self.W_jj.get(s_name)
                    if sv is not None and sv[hi_int] != 0.0:
                        val = w_s * float(sv[hi_int])
                        jj_c += val
                        if val > best_sign_v:
                            best_sign_v = val
                            best_sign = s_name

            explanations.append({
                "herb": self.vocab[hi_int],
                "final_score": round(float(prob[hi_int]), 4),
                "neocortex_prob": round(float(c1["p_neo"][hi_int]), 4),
                "episodic_prob": round(float(c1["p_ep"][hi_int]), 4),
                "li_contrib": round(li_c, 3),
                "fa_contrib": round(fa_c, 3),
                "fang_card_contrib": round(fang_c, 3),
                "top_formula_card": best_card,
                "self_cal_contrib": round(sc_c, 3),
                "jiajian_contrib": round(jj_c, 3),
                "top_jiajian_sign": best_sign,
            })

        trace = LFFYAuditTrace(
            clinical_signs=[x for x in c1["signs"] if x.startswith(("症:", "自悟症:", "特征:", "人群:", "文风:"))][:18],
            inferred_li=inf_li,
            inferred_fa=inf_fa,
            activated_formula_cards=act_cards,
            consultation_audit={
                "fired": bool(consultation_fired),
                "fit_level": fit_level,
                "adopted_cards": list(adopted_fids),
                "consulted_herbs": list(consulted_herbs or [])[:8],
            },
            playbook_ids=list(playbook_ids or []),
            top_precedents=c1["top_precs"],
            top_herb_explanations=explanations,
            safety_blocked=blocked,
        )
        return chosen, trace

    def reflection_audit_summary(self, *, recent_window: int = 50, max_hard: int = 8) -> dict:
        """Build objective mistake & FormulaSyndromeCard audit summary for slow System-2 Reflection."""
        recent = self.episodes[-recent_window:]
        hard = sorted(recent, key=lambda e: (e.get("raw_p5", 0.0), e.get("final_p5", 0.0), e["cid"]))[:max_hard]
        hard_views = []
        for ep in hard:
            d = ep["delib"]
            raw_h = [x["herb"] if isinstance(x, dict) else str(x) for x in d.get("primary_herbs", [])][:8]
            gs = set(ep["gold"])
            hard_views.append({
                "cid": ep["cid"],
                "text": ep["text"][:160],
                "agent_syndrome": d.get("syndrome", ""),
                "agent_formula": d.get("formula", ""),
                "agent_herbs": raw_h,
                "gold": ep["gold"][:10],
                "missed_gold": [h for h in ep["gold"] if h not in set(raw_h[:5])][:6],
                "false_positives": [h for h in raw_h[:5] if h not in gs][:5],
            })
        top_cards_view = [
            {"fid": c.fid, "name": c.name, "li": c.li, "fa": c.fa, "core_herbs": c.core_herbs, "oof_p5": c.oof_p5}
            for c in self.grad_cards[:12]
        ]
        return {
            "n_revealed_cases": self.n_cases,
            "verified_companion_pairs": [],
            "missed_recall_patterns": top_cards_view,
            "hard_cases": hard_views,
            "current_playbook": [b.to_dict() for b in self.playbook.values() if b.status == "active"],
            "current_syndrome_skills": [],
        }

    def apply_reflection_updates(self, data: dict, lexicon, *, step: int, max_playbook: int = 6) -> dict:
        """Reuse DualSkillMemory's cognitive division-of-labor gate for Playbook & discovered cues."""
        helper = DualSkillMemory(self.vocab)
        helper.playbook = copy.deepcopy(self.playbook)
        helper.syndrome_skills = copy.deepcopy(self.syndrome_skills)
        helper.discovered_cues = dict(self.discovered_cues)
        helper.next_bid = self.next_bid
        helper.next_sid = self.next_sid
        helper._revealed_cids = set(self._revealed_cids)
        ev = helper.apply_reflection_updates(data, lexicon, step=step, max_playbook=max_playbook)
        self.playbook = helper.playbook
        self.syndrome_skills = helper.syndrome_skills
        self.discovered_cues = helper.discovered_cues
        self.next_bid = helper.next_bid
        self.next_sid = helper.next_sid
        return ev

    def export_readable_lffy_skills(self) -> dict:
        """Export the explicit 4-Stage Hierarchical Li-Fa-Fang-Yao Skill Library in doctor-readable JSON."""
        by_kind = collections.Counter(c.kind for c in self.grad_cards)
        li_skills = []
        for idx, node in enumerate(self.li_nodes):
            if idx >= self.W_li_h.shape[0]:
                break
            vec = self.W_li_h[idx]
            pos = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(-vec)[:10] if vec[i] >= 0.05}
            neg = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(vec)[:6] if vec[i] <= -0.05}
            if pos or neg:
                li_skills.append({
                    "li_node": node,
                    "empirical_prevalence": round(float(self.mean_li[idx]), 3) if self.mean_li.size else 0.0,
                    "positive_herbs": pos,
                    "negative_herbs": neg,
                })

        fa_skills = []
        for idx, (fa_name, cats, _) in enumerate(CANONICAL_FA_SPECS):
            vec = self.W_fa_h[idx]
            pos = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(-vec)[:10] if vec[i] >= 0.05}
            neg = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(vec)[:6] if vec[i] <= -0.05}
            if pos or neg:
                fa_skills.append({
                    "fa_node": fa_name,
                    "pharmacology_categories": list(cats),
                    "empirical_prevalence": round(float(self.mean_fa[idx]), 3) if self.mean_fa.size else 0.0,
                    "positive_herbs": pos,
                    "negative_herbs": neg,
                })

        inv_v_sg = {j: feat for feat, j in self.v_sg.items()}
        n_sg = len(self.v_sg)
        card_exports = []
        for idx, card in enumerate(self.grad_cards):
            d = card.to_dict()
            if idx < self.W_fang_h.shape[0]:
                vec = self.W_fang_h[idx]
                d["learned_herb_weights"] = {
                    self.vocab[int(i)]: round(float(vec[i]), 3)
                    for i in np.argsort(-vec)[:10]
                    if vec[i] >= 0.05
                }
            if n_sg > 0 and idx < self.W_fang_txt.shape[1] and self.W_fang_txt.shape[0] >= n_sg:
                r_col = self.W_fang_txt[:n_sg, idx]
                d["routing_positive_signs"] = {
                    inv_v_sg[int(i)]: round(float(r_col[i]), 4)
                    for i in np.argsort(-r_col)[:12]
                    if r_col[i] >= 0.04 and int(i) in inv_v_sg
                }
                d["routing_contraindications"] = {
                    inv_v_sg[int(i)]: round(float(r_col[i]), 4)
                    for i in np.argsort(r_col)[:8]
                    if r_col[i] <= -0.04 and int(i) in inv_v_sg
                }
            card_exports.append(d)

        jj_exports = []
        # Export highest-specificity discriminative clinical Jia-Jian rules (by L2 magnitude * log support)
        ranked_jj = sorted(
            self.W_jj.items(),
            key=lambda kv: (-float(np.linalg.norm(kv[1])) * math.log(self.jj_counts.get(kv[0], 1) + 1.5), kv[0]),
        )
        for s_name, vec in ranked_jj[:600]:
            pos = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(-vec)[:8] if vec[i] >= 0.06}
            neg = {self.vocab[int(i)]: round(float(vec[i]), 3) for i in np.argsort(vec)[:5] if vec[i] <= -0.06}
            if pos or neg:
                jj_exports.append({
                    "clinical_sign": s_name,
                    "n_cases": self.jj_counts.get(s_name, 0),
                    "add_herbs": pos,
                    "subtract_herbs": neg,
                })

        return {
            "architecture": "H-LFFY (Explicit 4-Stage Hierarchical Li-Fa-Fang-Yao Autonomous Skill Graph)",
            "n_revealed_cases": self.n_cases,
            "summary_counts": {
                "active_playbook_bullets": sum(b.status == "active" for b in self.playbook.values()),
                "learned_clinical_signs": len(self.learned_signs_list),
                "li_pathogenesis_nodes": len(li_skills),
                "fa_principle_nodes": len(fa_skills),
                "graduated_formula_syndrome_cards": len(self.grad_cards),
                "formula_cards_by_scale": dict(by_kind),
                "formula_cards_by_verification": dict(
                    collections.Counter(c.verification_status or "unspecified" for c in self.grad_cards)
                ),
                "pure_jiajian_residual_skills": len(self.W_jj),
                "habit_substitution_skills": len(self.w_sub),
            },
            "system2_playbook": [b.to_dict() for b in self.playbook.values() if b.status == "active"],
            "discovered_cues": dict(self.discovered_cues),
            "stage0_learned_clinical_signs_sample": self.learned_signs_list[:150],
            "stage0_learned_clinical_signs": list(self.learned_signs_list),
            "stage1_li_pathogenesis_skills": li_skills,
            "stage2_fa_principle_skills": fa_skills,
            "stage3_formula_syndrome_cards": card_exports,
            "stage4_jiajian_residual_skills_top400": jj_exports,
            "self_calibration": {
                "ep_weight_oof": round(float(self.ep_weight), 3),
                "w_confirm_fang_synergy": round(float(self.w_confirm), 4),
                "w_tier": [[round(float(x), 3) for x in row] for row in self.w_tier],
                "w_role": [round(float(x), 3) for x in self.w_role],
            },
        }

    def to_dict(self) -> dict:
        return {
            "format": "hlffy_v5",
            "vocab": self.vocab,
            "hparams": {
                "max_learned_signs": self.max_learned_signs,
                "min_sign_df": self.min_sign_df,
                "max_named_cards": self.max_named_cards,
                "macro_clusters": self.macro_clusters,
                "max_micro_clusters": self.max_micro_clusters,
                "phase1_epochs": self.phase1_epochs,
                "phase2_epochs": self.phase2_epochs,
                "lr": self.lr,
                "l2": self.l2,
                "episodic_k": self.episodic_k,
                "episodic_power": self.episodic_power,
                "episodic_floor_ratio": self.episodic_floor_ratio,
                "li_mode": self.li_mode,
                "seed": self.seed,
            },
            "li_nodes": list(self.li_nodes),
            "n_cases": self.n_cases,
            "consolidated_n": self._consolidated_n,
            "next_bid": self.next_bid,
            "next_sid": self.next_sid,
            "playbook": {k: v.to_dict() for k, v in self.playbook.items()},
            "syndrome_skills": {k: v.to_dict() for k, v in self.syndrome_skills.items()},
            "discovered_cues": dict(self.discovered_cues),
            "grad_cards": [c.to_dict() for c in self.grad_cards],
            "learned_signs_count": len(self.learned_signs_list),
            "bias": [round(float(x), 5) for x in self.bias],
            "w_tier": [[round(float(x), 5) for x in row] for row in self.w_tier],
            "w_role": [round(float(x), 5) for x in self.w_role],
            "w_confirm": round(float(self.w_confirm), 5),
            "ep_weight": round(float(self.ep_weight), 4),
            "episodes": [
                {k: v for k, v in ep.items() if k != "delib_obj"}
                for ep in self.episodes
            ],
        }

    @classmethod
    def from_dict(cls, data: dict, kb=None) -> HLFFYMemory:
        """Restore from either an `hlffy_v5` checkpoint OR a `DualSkillMemory` (v4) checkpoint."""
        if data.get("format") != "hlffy_v5" and "w_concept" in data:
            dual_mem = DualSkillMemory.from_dict(data)
            return cls.from_dual_memory(dual_mem, kb)
        mem = cls(data["vocab"], **data.get("hparams", {}))
        if "li_nodes" in data and isinstance(data["li_nodes"], list):
            mem.li_nodes = [str(x) for x in data["li_nodes"]]
        mem.n_cases = int(data.get("n_cases", 0))
        mem.next_bid = int(data.get("next_bid", 1))
        mem.next_sid = int(data.get("next_sid", 1))
        mem.playbook = {k: PlaybookBullet.from_dict(v) for k, v in data.get("playbook", {}).items()}
        mem.syndrome_skills = {k: SyndromeSkill.from_dict(v) for k, v in data.get("syndrome_skills", {}).items()}
        mem.discovered_cues = dict(data.get("discovered_cues", {}))
        mem.grad_cards = [FormulaSyndromeCard.from_dict(c) for c in data.get("grad_cards", [])]
        mem.fid_to_gidx = {c.fid: idx for idx, c in enumerate(mem.grad_cards)}
        if "bias" in data:
            mem.bias = np.array(data["bias"], dtype=np.float64)
        if "w_tier" in data:
            mem.w_tier = np.array(data["w_tier"], dtype=np.float64)
        if "w_role" in data:
            mem.w_role = np.array(data["w_role"], dtype=np.float64)
        mem.w_confirm = float(data.get("w_confirm", 0.35))
        mem.ep_weight = float(data.get("ep_weight", 0.35))
        mem.episodes = []
        mem._revealed_cids = set()
        for ep in data.get("episodes", []):
            ep_c = copy.deepcopy(ep)
            ep_c["delib_obj"] = DeliberativeOutput.from_dict(ep_c["delib"])
            mem.episodes.append(ep_c)
            mem._revealed_cids.add(ep_c["cid"])
        target_cn = int(data.get("consolidated_n", 0))
        if kb is not None and len(mem.episodes) >= 4 and target_cn > 0:
            if target_cn == len(mem.episodes):
                mem.consolidate_hierarchy(kb)
            else:
                # Re-consolidate up to target_cn, then replay remaining online warm steps!
                full_eps = mem.episodes
                mem.episodes = full_eps[:target_cn]
                mem.n_cases = target_cn
                mem.consolidate_hierarchy(kb)
                for ep in full_eps[target_cn:]:
                    mem.episodes.append(ep)
                    mem.n_cases = len(mem.episodes)
                    if ep["gold_idx"]:
                        y = np.zeros(mem.H, dtype=np.float64)
                        y[ep["gold_idx"]] = 1.0
                        reg_i, pslots = extract_proposal_slots(ep["text"], ep["delib_obj"], kb, mem.h2i)
                        lg = mem.bias.copy()
                        for hi, t5, sb3, ri, _ in pslots:
                            lg[hi] += mem.w_tier[reg_i, t5] + mem.w_self_herb[reg_i, hi, sb3] + (mem.w_role[ri] if ri >= 0 else 0.0)
                        err = y - _sigmoid(lg)
                        mem.bias += 0.04 * (err - 0.001 * (mem.bias + 3.8))
                        for hi, t5, sb3, _, _ in pslots:
                            mem.w_self_herb[reg_i, hi, sb3] += 0.04 * (err[hi] - 0.05 * mem.w_self_herb[reg_i, hi, sb3])
        return mem

    @classmethod
    def from_dual_memory(cls, dual_mem: DualSkillMemory, kb=None, **hparams) -> HLFFYMemory:
        """Upgrade any revealed-episode DualSkillMemory checkpoint into a full 4-Stage HLFFYMemory."""
        mem = cls(dual_mem.vocab, seed=dual_mem.seed, **hparams)
        mem.playbook = copy.deepcopy(dual_mem.playbook)
        mem.syndrome_skills = copy.deepcopy(dual_mem.syndrome_skills)
        mem.discovered_cues = dict(dual_mem.discovered_cues)
        mem.next_bid = dual_mem.next_bid
        mem.next_sid = dual_mem.next_sid
        mem.episodes = copy.deepcopy(dual_mem.episodes)
        for ep in mem.episodes:
            if "delib_obj" not in ep:
                ep["delib_obj"] = DeliberativeOutput.from_dict(ep["delib"])
        mem._revealed_cids = {ep["cid"] for ep in mem.episodes}
        mem.n_cases = len(mem.episodes)
        if kb is not None and mem.n_cases >= 4:
            mem.consolidate_hierarchy(kb)
        return mem

    def save(self, path: str | Path) -> None:
        save_json(path, self.to_dict())


class HLFFYAgent:
    """Hierarchical Li-Fa-Fang-Yao Autonomous Clinical Agent (supports `1call` & `dual` consultation modes)."""

    def __init__(
        self,
        kb,
        llm,
        memory: HLFFYMemory,
        *,
        consult_mode: str = "1call",
        use_system2_skills: bool = True,
        use_system1_exec: bool = True,
        max_playbook: int = 6,
        top_k: int = 10,
    ):
        if consult_mode not in {"1call", "dual"}:
            raise ValueError(f"consult_mode must be '1call' or 'dual' (got {consult_mode!r})")
        self.kb = kb
        self.llm = llm
        self.memory = memory
        self.consult_mode = consult_mode
        self.use_system2_skills = bool(use_system2_skills)
        self.use_system1_exec = bool(use_system1_exec)
        self.max_playbook = int(max_playbook)
        self.top_k = int(top_k)
        self._vocab_text = "、".join(kb.lexicon.labels)
        self._is_mock = hasattr(llm, "calls")
        if self._is_mock:
            install_mock_handlers(llm)

    def predict(
        self,
        case,
        *,
        memory_snapshot: HLFFYMemory | None = None,
        precomputed_d1: DeliberativeOutput | None = None,
    ) -> dict:
        """Strictly label-blind prediction (NEVER accesses case.herbs!)."""
        mem = memory_snapshot or self.memory
        pb_cards = mem.retrieve_playbook(max_playbook=self.max_playbook) if self.use_system2_skills else []
        pb_views = [b.prompt_view() for b in pb_cards]
        pb_ids = [b.bid for b in pb_cards]
        tkey = getattr(case, "text_key", "") or text_key(case.text)

        # Track 1: Zero-Anchor Independent Deliberation (d1)
        if precomputed_d1 is not None:
            d1 = precomputed_d1
        else:
            payload1: dict = {"case_text": case.text}
            if self._is_mock:
                payload1["vocabulary"] = self.kb.lexicon.labels
            if pb_views:
                payload1["playbook"] = pb_views
            req1 = prompts.build_deliberate_messages(payload1, None if self._is_mock else self._vocab_text)
            cog_sig = digest({"pb": [b.to_dict() for b in pb_cards], "syn": []})[:12]
            resp1 = self.llm.chat_json(req1, temperature=0.0, sample_key=f"{tkey[:16]}:dp_delib:{cog_sig}", task="deliberate")
            d1 = parse_deliberative_output(resp1, self.kb)

        # Track 2 (Optional Orthogonal LFFY-Card Consultation): confidence-gated d2
        d2: DeliberativeOutput | None = None
        cons_herbs: list[str] = []
        fit_level = "mismatch"
        adopted_fids: list[str] = []
        consult_packet: dict | None = None

        if self.consult_mode == "dual" and self.use_system2_skills:
            consult_packet = mem.make_consultation_packet(case.text, self.kb)
            if consult_packet is not None:
                payload2: dict = {
                    "case_text": case.text,
                    "playbook": pb_views,
                    "lffy_consultation": consult_packet,
                }
                if self._is_mock:
                    payload2["vocabulary"] = self.kb.lexicon.labels
                req2 = prompts.build_lffy_consult_messages(payload2, None if self._is_mock else self._vocab_text)
                c_sig = digest(consult_packet)[:10]
                resp2 = self.llm.chat_json(
                    req2,
                    temperature=0.0,
                    sample_key=f"{tkey[:16]}:hlffy_consult:{c_sig}",
                    task="deliberate_dual_lffy",
                )
                d2 = parse_deliberative_output(resp2, self.kb)
                if resp2.ok and isinstance(resp2.data, dict):
                    raw_fl = str(resp2.data.get("consultation_fit", "mismatch")).strip().lower()
                    if raw_fl in {"high", "partial", "mismatch"}:
                        fit_level = raw_fl
                    adopted_fids = [str(x).strip() for x in (resp2.data.get("adopted_cards") or []) if isinstance(x, str)][:4]
                    raw_ch = [str(x).strip() for x in (resp2.data.get("consulted_herbs") or []) if isinstance(x, str)]
                    cons_herbs, _ = self.kb.lexicon.normalize_list(raw_ch)

        eff_raw_herbs = (
            cons_herbs[:10]
            if (self.consult_mode == "dual" and fit_level in {"high", "partial"} and len(cons_herbs) >= 3)
            else (d1.herbs if d1.ok else [])
        )

        if self.use_system1_exec:
            final_herbs, trace = mem.predict_with_trace(
                case.text,
                d1,
                self.kb,
                d2=d2,
                consulted_herbs=cons_herbs,
                fit_level=fit_level,
                adopted_fids=adopted_fids,
                consultation_fired=(consult_packet is not None),
                playbook_ids=pb_ids,
                top_k=self.top_k,
                exclude_cid=case.cid,
            )
        else:
            final_herbs = []
            blocked = []
            for h in eff_raw_herbs:
                if self.kb.safety.violations(final_herbs + [h]):
                    blocked.append(h)
                    continue
                final_herbs.append(h)
                if len(final_herbs) >= self.top_k:
                    break
            trace = LFFYAuditTrace(
                playbook_ids=pb_ids,
                consultation_audit={
                    "fired": consult_packet is not None,
                    "fit_level": fit_level,
                    "adopted_cards": adopted_fids,
                    "consulted_herbs": cons_herbs[:8],
                },
                safety_blocked=blocked,
            )

        return {
            "case": case.public(),
            "text_key": tkey,
            "consult_mode": self.consult_mode,
            "deliberative": d1.to_dict(),
            "consultation_packet": consult_packet,
            "consultation_delib": d2.to_dict() if d2 is not None else None,
            "consultation_fit": fit_level,
            "adopted_cards": adopted_fids,
            "consulted_herbs": cons_herbs,
            "raw_herbs": eff_raw_herbs,
            "d1_raw_herbs": d1.herbs if d1.ok else [],
            "final_herbs": final_herbs,
            "trace": trace.to_dict(),
            "fired_playbook_ids": pb_ids,
        }

    def reflect_and_evolve(self, step: int, *, recent_window: int = 50) -> dict:
        audit = self.memory.reflection_audit_summary(recent_window=recent_window, max_hard=8)
        req = prompts.build_reflect_messages(audit)
        resp = self.llm.chat_json(req, temperature=0.0, sample_key=f"hlffy_reflect:step_{step:06d}", task="reflect_evolve")
        if not resp.ok or not isinstance(resp.data, dict):
            return {"status": "reflect_failed", "error": resp.error}
        events = self.memory.apply_reflection_updates(resp.data, self.kb.lexicon, step=step, max_playbook=self.max_playbook)
        return {"status": "reflected", "events": events}


class HLFFYStreamRunner:
    """Strictly causal, pre-reveal-persisted prequential evolution runner for H-LFFY."""

    def __init__(
        self,
        kb,
        llm,
        train_cases: list,
        run_dir: str | Path,
        *,
        memory_kwargs: dict | None = None,
        consult_mode: str = "1call",
        batch_size: int = 25,
        consolidate_every: int = 50,
        reflect_every: int = 100,
        workers: int = 4,
        use_system2_skills: bool = True,
        use_system1_exec: bool = True,
        snapshots: tuple[int, ...] = (50, 100, 150, 250, 500, 1000, 2000, 3000, 3556, 4500, 6000),
    ):
        _check_ids(train_cases)
        if any(c.split != "train" for c in train_cases):
            raise ValueError("HLFFYStreamRunner accepts ONLY train cases")
        self.kb = kb
        self.llm = llm
        self.cases = list(train_cases)
        self.root = Path(run_dir)
        self.consult_mode = consult_mode
        self.batch_size = max(1, int(batch_size))
        self.consolidate_every = max(1, int(consolidate_every))
        self.reflect_every = int(reflect_every)
        self.workers = 1 if hasattr(llm, "calls") else max(1, int(workers))
        self.use_system2_skills = bool(use_system2_skills)
        self.use_system1_exec = bool(use_system1_exec)
        self.snapshots = set(snapshots)
        self._mem_kwargs = dict(memory_kwargs or {})

        with _dir_lock(self.root):
            state_path = self.root / "state.json"
            if not state_path.exists():
                mem = HLFFYMemory(kb.lexicon.labels, **self._mem_kwargs)
                save_json(state_path, {
                    "next_index": 0,
                    "memory": mem.to_dict(),
                    "results": [],
                    "reflections": [],
                })
            self._restore()

    def _restore(self) -> None:
        self.state = read_json(self.root / "state.json")
        self.memory = HLFFYMemory.from_dict(self.state["memory"], self.kb)
        self.agent = HLFFYAgent(
            self.kb,
            self.llm,
            self.memory,
            consult_mode=self.consult_mode,
            use_system2_skills=self.use_system2_skills,
            use_system1_exec=self.use_system1_exec,
        )

    def run(self, *, stop_after: int | None = None, verbose: bool = True) -> dict:
        stop = len(self.cases) if stop_after is None else min(stop_after, len(self.cases))
        t0 = time.monotonic()
        with _dir_lock(self.root):
            self._restore()
            cursor = int(self.state["next_index"])
            if verbose:
                print(f"[hlffy] start run={self.root} mode={self.consult_mode} cursor={cursor}->{stop} workers={self.workers}", flush=True)

            while cursor < stop:
                next_end = min(stop, cursor + self.batch_size)
                for boundary in (self.consolidate_every, self.reflect_every):
                    if boundary and boundary > 0:
                        b_step = ((cursor // boundary) + 1) * boundary
                        if b_step < next_end:
                            next_end = b_step
                for snap in sorted(self.snapshots):
                    if cursor < snap < next_end:
                        next_end = snap

                batch = self.cases[cursor:next_end]
                try:
                    snap_mem = copy.deepcopy(self.memory)
                    snap_sig = digest({
                        "cursor": cursor,
                        "n_cases": snap_mem.n_cases,
                        "cn": snap_mem._consolidated_n,
                        "pb": len(snap_mem.playbook),
                        "cards": len(snap_mem.grad_cards),
                        "mode": self.consult_mode,
                    })[:16]

                    def run_one(case):
                        rpath = self.root / "rollouts" / f"{case.cid}.json"
                        if rpath.exists():
                            saved = read_json(rpath)
                            if saved.get("snap_sig") == snap_sig and saved.get("case") == case.public():
                                return saved
                        ro = self.agent.predict(case, memory_snapshot=snap_mem)
                        ro["snap_sig"] = snap_sig
                        save_json(rpath, ro)
                        return ro

                    if self.workers > 1 and len(batch) > 1:
                        with ThreadPoolExecutor(max_workers=self.workers) as pool:
                            rollouts = list(pool.map(run_one, batch))
                    else:
                        rollouts = [run_one(c) for c in batch]

                    # Access case.herbs ONLY AFTER all batch rollouts are persisted to disk!
                    batch_rows = []
                    reflections = list(self.state.get("reflections", []))
                    for offset, (case, ro) in enumerate(zip(batch, rollouts)):
                        gold = list(case.herbs)
                        delib = DeliberativeOutput.from_dict(ro["deliberative"])
                        raw_m = score_prediction(ro["raw_herbs"], gold, self.kb)
                        fin_m = score_prediction(ro["final_herbs"], gold, self.kb)
                        self.memory.update_online(
                            case,
                            delib,
                            gold,
                            ro["final_herbs"],
                            self.kb,
                            fired_playbook_ids=ro.get("fired_playbook_ids", ()),
                        )
                        abs_step = cursor + offset + 1
                        need_consolidate = (abs_step % self.consolidate_every == 0) or (abs_step == stop)
                        if self.use_system2_skills and self.reflect_every > 0 and abs_step % self.reflect_every == 0:
                            ref_ev = self.agent.reflect_and_evolve(abs_step, recent_window=self.reflect_every)
                            reflections.append({"step": abs_step, **ref_ev})
                            if ref_ev.get("events", {}).get("cues"):
                                need_consolidate = True
                        if need_consolidate:
                            self.memory.consolidate_hierarchy(self.kb)

                        batch_rows.append({
                            "step": abs_step,
                            "cid": case.cid,
                            "raw_p@5": raw_m["p@5"],
                            "raw_r@5": raw_m["r@5"],
                            "final": fin_m,
                            "n_formula_cards": len(self.memory.grad_cards),
                            "n_learned_signs": len(self.memory.learned_signs_list),
                            "n_playbook": sum(b.status == "active" for b in self.memory.playbook.values()),
                        })

                    committed = {
                        "next_index": next_end,
                        "memory": self.memory.to_dict(),
                        "results": self.state["results"] + batch_rows,
                        "reflections": reflections,
                    }
                    save_json(self.root / "state.json", committed)
                    self.state = committed
                    save_json(self.root / "skills_lffy_readable.json", self.memory.export_readable_lffy_skills())

                    if next_end in self.snapshots:
                        self.memory.save(self.root / "snapshots" / f"memory_{next_end:06d}.json")

                    cursor = next_end
                    if verbose:
                        rec_raw = sum(r["raw_p@5"] for r in batch_rows) / len(batch_rows)
                        rec_fin = sum(r["final"]["p@5"] for r in batch_rows) / len(batch_rows)
                        cum_fin = sum(r["final"]["p@5"] for r in self.state["results"]) / len(self.state["results"])
                        print(
                            f"[hlffy] {cursor}/{stop} | batch raw_P@5={rec_raw*100:.2f}% -> final_P@5={rec_fin*100:.2f}% "
                            f"| cum_P@5={cum_fin*100:.2f}% | cards={batch_rows[-1]['n_formula_cards']} "
                            f"signs={batch_rows[-1]['n_learned_signs']} | {time.monotonic()-t0:.1f}s",
                            flush=True,
                        )
                except BaseException:
                    self._restore()
                    raise

            summary = {
                "completed": self.state["next_index"],
                "consult_mode": self.consult_mode,
                "n_formula_cards": len(self.memory.grad_cards),
                "n_learned_signs": len(self.memory.learned_signs_list),
                "raw_p@5": round(sum(r["raw_p@5"] for r in self.state["results"]) / max(1, len(self.state["results"])), 4),
                "final": summarize_metrics([r["final"] for r in self.state["results"]]),
                "usage": self.llm.usage_snapshot(),
            }
            save_json(self.root / "metrics.json", summary)
            return summary


def evaluate_hlffy_frozen(
    kb,
    llm,
    memory: HLFFYMemory,
    eval_cases: list,
    out_dir: str | Path,
    *,
    consult_mode: str = "1call",
    reuse_d1_rollouts: str | Path | None = None,
    workers: int = 4,
    use_system2_skills: bool = True,
    use_system1_exec: bool = True,
    top20: set[str] | None = None,
    verbose: bool = True,
) -> dict:
    """Strictly frozen, zero-leakage evaluation of an HLFFYMemory checkpoint."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ro_dir = out / "rollouts"
    ro_dir.mkdir(parents=True, exist_ok=True)

    eval_cids = {c.cid for c in eval_cases}
    leaked = eval_cids & memory._revealed_cids
    if leaked:
        raise ValueError(f"eval CIDs overlap revealed training memory: {sorted(leaked)[:5]}")

    mem_frozen = copy.deepcopy(memory)
    if not mem_frozen._ready and mem_frozen.n_cases >= 4:
        mem_frozen.consolidate_hierarchy(kb)

    d1_cache_dir: Path | None = None
    if reuse_d1_rollouts:
        p = Path(reuse_d1_rollouts)
        d1_cache_dir = (p / "rollouts") if (p / "rollouts").is_dir() else p

    agent = HLFFYAgent(
        kb,
        llm,
        mem_frozen,
        consult_mode=consult_mode,
        use_system2_skills=use_system2_skills,
        use_system1_exec=use_system1_exec,
    )
    eff_w = 1 if hasattr(llm, "calls") else max(1, int(workers))
    t0 = time.monotonic()

    # Pre-reveal: persist ALL predictions to disk BEFORE reading case.herbs!
    def run_case(case):
        rpath = ro_dir / f"{case.cid}.json"
        if rpath.exists():
            saved = read_json(rpath)
            if saved.get("case") == case.public() and saved.get("consult_mode") == consult_mode:
                return saved
        pre_d1: DeliberativeOutput | None = None
        if d1_cache_dir is not None:
            d1_file = d1_cache_dir / f"{case.cid}.json"
            if d1_file.exists():
                prev = read_json(d1_file)
                if prev.get("case") == case.public() and "deliberative" in prev:
                    pre_d1 = DeliberativeOutput.from_dict(prev["deliberative"])
        ro = agent.predict(case, precomputed_d1=pre_d1)
        save_json(rpath, ro)
        return ro

    if eff_w > 1 and len(eval_cases) > 1:
        with ThreadPoolExecutor(max_workers=eff_w) as pool:
            rollouts = []
            for idx, ro in enumerate(pool.map(run_case, eval_cases), 1):
                rollouts.append(ro)
                if verbose and (idx % 50 == 0 or idx == len(eval_cases)):
                    print(f"[hlffy:{consult_mode}:eval] {idx}/{len(eval_cases)} ({time.monotonic()-t0:.1f}s)", flush=True)
    else:
        rollouts = [run_case(c) for c in eval_cases]

    # Post-reveal scoring ONLY AFTER all rollouts are persisted to disk!
    raw_by_cid: dict[str, dict] = {}
    d1_raw_by_cid: dict[str, dict] = {}
    fin_by_cid: dict[str, dict] = {}
    fit_counts: collections.Counter[str] = collections.Counter()
    consult_fired = 0
    raw_safe_hits = 0
    d1_raw_safe_hits = 0
    fin_raw_safe_hits = 0
    for case, ro in zip(eval_cases, rollouts):
        gold = list(case.herbs)
        if ro.get("consultation_packet") is not None:
            consult_fired += 1
        fit_counts[str(ro.get("consultation_fit", "mismatch"))] += 1
        raw_h = list(ro["raw_herbs"])
        d1_h = list(ro.get("d1_raw_herbs", raw_h))
        if not kb.safety.violations(raw_h):
            raw_safe_hits += 1
        if not kb.safety.violations(d1_h):
            d1_raw_safe_hits += 1
        # True pre-filter safety for H-LFFY: predict_with_trace records every incompatibility
        # blocked inside top_k before emitting final_herbs.
        if not ((ro.get("trace") or {}).get("safety_blocked")):
            fin_raw_safe_hits += 1
        raw_by_cid[case.cid] = score_prediction(raw_h, gold, kb, top20=top20)
        d1_raw_by_cid[case.cid] = score_prediction(d1_h, gold, kb, top20=top20)
        fin_by_cid[case.cid] = score_prediction(ro["final_herbs"], gold, kb, top20=top20)

    denom = max(1, len(eval_cases))
    d1_raw_summ = summarize_metrics(list(d1_raw_by_cid.values()))
    d1_raw_summ["raw_safety"] = round(d1_raw_safe_hits / denom, 4)
    raw_summ = summarize_metrics(list(raw_by_cid.values()))
    raw_summ["raw_safety"] = round(raw_safe_hits / denom, 4)
    fin_summ = summarize_metrics(list(fin_by_cid.values()))
    fin_summ["raw_safety"] = round(fin_raw_safe_hits / denom, 4)

    res = {
        "n_cases": len(eval_cases),
        "n_train_cases": mem_frozen.n_cases,
        "n_formula_cards": len(mem_frozen.grad_cards),
        "n_learned_signs": len(mem_frozen.learned_signs_list),
        "consult_mode": consult_mode,
        "consultation_fired": consult_fired,
        "consultation_fit_counts": dict(fit_counts),
        "use_system2_skills": use_system2_skills,
        "use_system1_exec": use_system1_exec,
        "d1_raw_summary": d1_raw_summ,
        "raw_summary": raw_summ,
        "final_summary": fin_summ,
        "d1_raw_per_case": d1_raw_by_cid,
        "raw_per_case": raw_by_cid,
        "final_per_case": fin_by_cid,
        "usage": llm.usage_snapshot(),
    }
    save_json(out / "results.json", res)
    return res


_GENERIC_SYMBOLIC_TRIGGERS: frozenset[str] = frozenset({
    "现代药典", "历代古方", "通用", "极简", "简短", "中等", "详述",
})


def make_symbolic_card_packet(readable_skills: dict, case_text: str, kb) -> dict | None:
    """Zero-weight pure symbolic LFFY consultation packet matched SOLELY from `skills_lffy_readable.json`.

    Uses ZERO System-1 numeric matrices, ZERO embeddings, and ZERO training precedents—proving that
    autonomously induced `FormulaSyndromeCard`s transfer across distinct LLM backbones purely as
    human-readable symbolic clinical skills with positive triggers & differential contraindications.
    """
    cards_raw = readable_skills.get("stage3_formula_syndrome_cards") or []
    jj_raw = readable_skills.get("stage4_jiajian_residual_skills_top400") or []
    if not cards_raw and not jj_raw:
        return None

    learned_sample = set(
        readable_skills.get("stage0_learned_clinical_signs")
        or readable_skills.get("stage0_learned_clinical_signs_sample")
        or []
    )
    cues = dict(readable_skills.get("discovered_cues") or {})
    signs, _, _ = extract_hlffy_features(case_text, None, kb, learned_sample, cues)
    signs_set = set(signs)
    style = kb.clinical_style(case_text) if hasattr(kb, "clinical_style") else "历代古方"

    has_heat_cue = any(k in case_text for k in ("热", "火", "渴", "烦", "黄痰", "痰黄", "咽痛", "赤", "毒", "骨蒸"))
    has_cold_def_cue = any(k in case_text for k in ("受冷", "风寒", "恶寒", "畏寒", "肢冷", "气血两亏", "虚弱", "阳虚"))

    trig_df: collections.Counter[str] = collections.Counter()
    card_terms_list: list[list[str]] = []
    for c in cards_raw:
        terms: list[str] = []
        for t in (c.get("triggers") or []):
            ts = str(t).strip()
            if ts and ts not in _GENERIC_SYMBOLIC_TRIGGERS and ts not in terms:
                terms.append(ts)
        card_terms_list.append(terms)
        for ts in set(terms):
            trig_df[ts] += 1

    n_cards = max(1, len(cards_raw))
    has_routing_sigs = any(bool(c.get("routing_positive_signs")) for c in cards_raw)
    scored_cards: list[tuple[float, dict]] = []
    for c, terms in zip(cards_raw, card_terms_list):
        fa_str = str(c.get("fa", ""))
        # Strict TCM cold/heat differential polarity guard
        if ("清热" in fa_str) and has_cold_def_cue and not has_heat_cue:
            continue
        if ("温里" in fa_str) and has_heat_cue and not has_cold_def_cue:
            continue

        pos_sigs = c.get("routing_positive_signs") or {}
        neg_sigs = c.get("routing_contraindications") or {}
        # Mandatory primary-trigger verification: at least one discriminative card trigger must match!
        trig_hits = 0
        for ts in terms:
            if trig_df[ts] / n_cards >= 0.45:
                continue
            if (
                (len(ts) >= 2 and ts in case_text)
                or f"症:{ts}" in signs_set
                or f"自悟症:{ts}" in signs_set
                or f"特征:{ts}" in signs_set
                or f"人群:{ts}" in signs_set
                or ts in signs_set
            ):
                trig_hits += 1
        if terms and trig_hits == 0:
            continue

        if pos_sigs:
            pos_hits = [w for sg, w in pos_sigs.items() if sg in signs_set and not sg.startswith(("文风:", "详略:"))]
            reg_w = sum(float(w) for sg, w in pos_sigs.items() if sg in signs_set and sg.startswith("文风:"))
            neg_w = sum(abs(float(w)) for sg, w in neg_sigs.items() if sg in signs_set)
            if not pos_hits:
                continue
            raw_net = sum(float(w) for w in pos_hits) + 0.35 * reg_w - 0.90 * neg_w
            if raw_net < 0.14:
                continue
            oof = float(c.get("oof_p5", 0.25))
            total = raw_net * (0.80 + 0.65 * oof)
        else:
            hit_score = 0.0
            specific_hits = 0
            for ts in terms:
                matched = (
                    (len(ts) >= 2 and ts in case_text)
                    or f"症:{ts}" in signs_set
                    or f"自悟症:{ts}" in signs_set
                    or f"特征:{ts}" in signs_set
                    or f"人群:{ts}" in signs_set
                )
                if matched:
                    df_ratio = trig_df[ts] / n_cards
                    idf = math.log((n_cards + 2.0) / (trig_df[ts] + 1.0)) + 0.5
                    hit_score += idf
                    if df_ratio < 0.35:
                        specific_hits += 1
            if specific_hits == 0:
                continue
            oof = float(c.get("oof_p5", 0.25))
            lift = max(0.0, oof - float(c.get("baseline_p5", 0.10)))
            total = hit_score * (0.75 + 0.70 * oof + 0.45 * lift) / math.sqrt(1.5 + 0.35 * len(terms))
            if total < 0.75:
                continue

        scored_cards.append((round(total, 6), c))

    scored_cards.sort(key=lambda x: (-x[0], str(x[1].get("fid", ""))))
    min_top_gate = 0.28 if has_routing_sigs else 0.90
    if not scored_cards or scored_cards[0][0] < min_top_gate:
        top_cards_full = []
    else:
        top_cut = 0.55 * scored_cards[0][0]
        top_cards_full = [c for sc, c in scored_cards[:3] if sc >= top_cut]
    top_card_views = [FormulaSyndromeCard.from_dict(c).consultation_view() for c in top_cards_full]

    # Match explicit clinical signs in exported symbolic Jia-Jian rules (excluding pure register/length/conjunction tags)
    canon_set = set(kb.lexicon.labels)
    herb_sym_scores: collections.Counter[str] = collections.Counter()
    matched_jj_signs = 0
    for item in jj_raw:
        cs = str(item.get("clinical_sign", ""))
        if not cs or cs.startswith(("文风:", "详略:")):
            continue
        if cs in signs_set:
            matched_jj_signs += 1
            for h, w in (item.get("add_herbs") or {}).items():
                if h in canon_set:
                    herb_sym_scores[h] += float(w)
            for h, w in (item.get("subtract_herbs") or {}).items():
                if h in canon_set:
                    herb_sym_scores[h] -= 0.85 * float(abs(w))

    emp_herbs = [
        h for h, sc in sorted(herb_sym_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        if sc >= 0.24
    ][:5]

    if not top_card_views:
        return None

    inferred_li: list[str] = []
    inferred_fa: list[str] = []
    for c in top_cards_full:
        li_s = str(c.get("li", "")).strip()
        fa_s = str(c.get("fa", "")).strip()
        if li_s and li_s not in inferred_li:
            inferred_li.append(li_s)
        if fa_s and fa_s not in inferred_fa:
            inferred_fa.append(fa_s)

    scale_div = 0.55 if has_routing_sigs else 2.6
    conf = min(0.95, round(scored_cards[0][0] / scale_div, 2))
    return {
        "detected_register": style,
        "confidence": conf,
        "inferred_li": inferred_li[:3],
        "inferred_fa": inferred_fa[:3],
        "matched_formula_cards": top_card_views,
        "empirical_jiajian": emp_herbs,
    }


def evaluate_symbolic_card_transfer(
    kb,
    llm,
    readable_skills: dict,
    eval_cases: list,
    out_dir: str | Path,
    *,
    workers: int = 4,
    top_k: int = 10,
    top20: set[str] | None = None,
    verbose: bool = True,
) -> dict:
    """Evaluate zero-weight pure symbolic LFFY skill-card transfer onto a frozen target LLM (1.00 Call/Case).

    Runs BOTH:
      1) `zero_shot_1call`: Target LLM alone (1 call/case, zero skills);
      2) `symbolic_transfer_1call`: Target LLM reading ONLY `skills_lffy_readable.json` symbolic cards & playbook
         (1 call/case, ZERO System-1 matrices, ZERO precedent cases, ZERO weight updates).
    All rollouts are persisted to disk prior to accessing `case.herbs`.
    """
    out = Path(out_dir)
    ro_zero_dir = out / "zero_shot_rollouts"
    ro_sym_dir = out / "symbolic_transfer_rollouts"
    ro_zero_dir.mkdir(parents=True, exist_ok=True)
    ro_sym_dir.mkdir(parents=True, exist_ok=True)

    is_mock = hasattr(llm, "calls")
    if is_mock:
        install_mock_handlers(llm)
    vocab_text = None if is_mock else "、".join(kb.lexicon.labels)
    eff_w = 1 if is_mock else max(1, int(workers))

    pb_raw = readable_skills.get("system2_playbook") or []
    pb_views = [
        {"id": str(b.get("bid", "")), "category": str(b.get("category", "")), "rule": str(b.get("text", ""))}
        for b in pb_raw[:6]
        if isinstance(b, dict) and b.get("text")
    ]
    skills_sig = digest({
        "n_cards": len(readable_skills.get("stage3_formula_syndrome_cards") or []),
        "pb": pb_views,
    })[:10]

    canon_set = set(kb.lexicon.labels)

    def _safe_top_k(herbs: list[str]) -> list[str]:
        chosen: list[str] = []
        for h in herbs:
            if h in canon_set and h not in chosen and not kb.safety.violations(chosen + [h]):
                chosen.append(h)
                if len(chosen) >= top_k:
                    break
        return chosen

    def run_zero(case):
        rpath = ro_zero_dir / f"{case.cid}.json"
        if rpath.exists():
            saved = read_json(rpath)
            if saved.get("case") == case.public():
                return saved
        tkey = getattr(case, "text_key", "") or text_key(case.text)
        pl: dict = {"case_text": case.text}
        if is_mock:
            pl["vocabulary"] = kb.lexicon.labels
        resp = llm.chat_json(
            prompts.build_deliberate_messages(pl, vocab_text),
            temperature=0.0,
            sample_key=f"{tkey[:16]}:sym_zero:delib",
            task="deliberate",
        )
        d = parse_deliberative_output(resp, kb)
        herbs = _safe_top_k(d.herbs if d.ok else [])
        ro = {"case": case.public(), "deliberative": d.to_dict(), "herbs": herbs}
        save_json(rpath, ro)
        return ro

    def run_sym(case):
        rpath = ro_sym_dir / f"{case.cid}.json"
        if rpath.exists():
            saved = read_json(rpath)
            if saved.get("case") == case.public() and saved.get("skills_sig") == skills_sig:
                return saved
        tkey = getattr(case, "text_key", "") or text_key(case.text)
        packet = make_symbolic_card_packet(readable_skills, case.text, kb)
        fit_level = "mismatch"
        adopted_fids: list[str] = []
        cons_herbs: list[str] = []
        if packet is not None:
            pl: dict = {"case_text": case.text, "playbook": pb_views, "lffy_consultation": packet}
            if is_mock:
                pl["vocabulary"] = kb.lexicon.labels
            p_sig = digest(packet)[:10]
            resp = llm.chat_json(
                prompts.build_lffy_consult_messages(pl, vocab_text),
                temperature=0.0,
                sample_key=f"{tkey[:16]}:sym_xfer:{skills_sig}:{p_sig}",
                task="deliberate_dual_lffy",
            )
            d = parse_deliberative_output(resp, kb)
            if resp.ok and isinstance(resp.data, dict):
                raw_fl = str(resp.data.get("consultation_fit", "mismatch")).strip().lower()
                if raw_fl in {"high", "partial", "mismatch"}:
                    fit_level = raw_fl
                adopted_fids = [str(x).strip() for x in (resp.data.get("adopted_cards") or []) if isinstance(x, str)][:4]
                raw_ch = [str(x).strip() for x in (resp.data.get("consulted_herbs") or []) if isinstance(x, str)]
                cons_herbs, _ = kb.lexicon.normalize_list(raw_ch)
            d_herbs = d.herbs if d.ok else []
            # Strictly LLM-only 1-Call output (ZERO direct external card/jiajian herb voting outside LLM!)
            if fit_level in {"high", "partial"} and len(cons_herbs) >= 3:
                merged = list(cons_herbs) + [h for h in d_herbs if h not in cons_herbs]
            else:
                merged = d_herbs or cons_herbs
        else:
            pl = {"case_text": case.text}
            if pb_views:
                pl["playbook"] = pb_views
            if is_mock:
                pl["vocabulary"] = kb.lexicon.labels
            resp = llm.chat_json(
                prompts.build_deliberate_messages(pl, vocab_text),
                temperature=0.0,
                sample_key=f"{tkey[:16]}:sym_xfer_pb:{skills_sig}",
                task="deliberate",
            )
            d = parse_deliberative_output(resp, kb)
            merged = d.herbs if d.ok else []

        herbs = _safe_top_k(merged)
        ro = {
            "case": case.public(),
            "skills_sig": skills_sig,
            "symbolic_packet": packet,
            "consultation_fit": fit_level,
            "adopted_cards": adopted_fids,
            "consulted_herbs": cons_herbs,
            "deliberative": d.to_dict(),
            "herbs": herbs,
        }
        save_json(rpath, ro)
        return ro

    t0 = time.monotonic()
    if eff_w > 1 and len(eval_cases) > 1:
        with ThreadPoolExecutor(max_workers=eff_w) as pool:
            zero_ros = list(pool.map(run_zero, eval_cases))
            sym_ros = list(pool.map(run_sym, eval_cases))
    else:
        zero_ros = [run_zero(c) for c in eval_cases]
        sym_ros = [run_sym(c) for c in eval_cases]

    if verbose:
        print(f"[hlffy:symbolic_transfer] rollouts persisted n={len(eval_cases)} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Read case.herbs ONLY AFTER both rollout sets are persisted to disk!
    zero_pc: dict[str, dict] = {}
    sym_pc: dict[str, dict] = {}
    ortho_pc: dict[str, dict] = {}
    card_assisted_pc: dict[str, dict] = {}
    fired = 0
    fit_cnt: collections.Counter[str] = collections.Counter()
    for case, rz, rs in zip(eval_cases, zero_ros, sym_ros):
        gold = list(case.herbs)
        pkt = rs.get("symbolic_packet")
        if pkt is not None:
            fired += 1
        fl = str(rs.get("consultation_fit", "mismatch"))
        fit_cnt[fl] += 1
        z_herbs = list(rz.get("herbs") or [])
        s_herbs = list(rs.get("herbs") or [])

        # Primary Orthogonal 2-Track Pure-LLM Fusion: ONLY Track-1 zero-shot + Track-2 card-audited LLM outputs
        # (ZERO external card/jiajian herb voting outside the frozen target LLM!)
        if pkt is not None and fl in {"high", "partial"}:
            w_s = 1.0 if fl == "high" else 0.5
            rrf_pure: dict[str, float] = {}
            for rnk, h in enumerate(z_herbs):
                rrf_pure[h] = rrf_pure.get(h, 0.0) + 1.0 / (3.0 + rnk)
            for rnk, h in enumerate(s_herbs):
                rrf_pure[h] = rrf_pure.get(h, 0.0) + w_s / (3.0 + rnk)
            o_herbs = _safe_top_k([h for h, _ in sorted(rrf_pure.items(), key=lambda kv: (-kv[1], kv[0]))])

            # Auxiliary card-assisted fusion (explicitly separated from pure-LLM transfer)
            rrf_aux = dict(rrf_pure)
            conf_v = float(pkt.get("confidence", 0.5))
            for cv in (pkt.get("matched_formula_cards") or [])[:2]:
                for rnk, h in enumerate((cv.get("jun_chen") or [])[:5]):
                    rrf_aux[h] = rrf_aux.get(h, 0.0) + 0.20 * conf_v / (3.0 + rnk)
            ca_herbs = _safe_top_k([h for h, _ in sorted(rrf_aux.items(), key=lambda kv: (-kv[1], kv[0]))])
        else:
            o_herbs = z_herbs
            ca_herbs = z_herbs

        zero_pc[case.cid] = score_prediction(z_herbs, gold, kb, top20=top20)
        sym_pc[case.cid] = score_prediction(s_herbs, gold, kb, top20=top20)
        ortho_pc[case.cid] = score_prediction(o_herbs, gold, kb, top20=top20)
        card_assisted_pc[case.cid] = score_prediction(ca_herbs, gold, kb, top20=top20)

    res = {
        "n_cases": len(eval_cases),
        "n_transferred_cards": len(readable_skills.get("stage3_formula_syndrome_cards") or []),
        "n_transferred_playbook": len(pb_views),
        "symbolic_packets_fired": fired,
        "consultation_fit_counts": dict(fit_cnt),
        "zero_shot_summary": summarize_metrics(list(zero_pc.values())),
        "symbolic_transfer_summary": summarize_metrics(list(sym_pc.values())),
        "orthogonal_symbolic_summary": summarize_metrics(list(ortho_pc.values())),
        "card_assisted_orthogonal_summary": summarize_metrics(list(card_assisted_pc.values())),
        "zero_shot_per_case": zero_pc,
        "symbolic_transfer_per_case": sym_pc,
        "orthogonal_symbolic_per_case": ortho_pc,
        "card_assisted_orthogonal_per_case": card_assisted_pc,
        "usage": llm.usage_snapshot(),
    }
    save_json(out / "transfer_results.json", res)
    return res
