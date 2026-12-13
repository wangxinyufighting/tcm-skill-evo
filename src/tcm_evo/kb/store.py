from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from pathlib import Path
from types import MappingProxyType

import numpy as np
from rank_bm25 import BM25Plus
from sklearn.feature_extraction.text import TfidfVectorizer

from ..data.lexicon import HerbLexicon, IncompatibilityChecker
from ..io import digest
from .external import ExternalTCMKB
from .semantic import FrozenSemanticEncoder

RELATION_FILES = ("herb_symptom_db_knowledge.txt", "herb_symptom_knowledge.txt",
                  "symptom_herb_db_knowledge.txt", "symptom_herb_knowledge.txt",
                  "symptom_herb_tcm_mesh.txt", "symptom_herb_tcm_mesh_long.txt")
KG_FILES = ("entitymapping.txt", "relationmapping.txt", "kg_final_two_hop.txt")
FORBIDDEN_KG = {"symPair-5.txt", "herbPair-40.txt", "train.txt", "test.txt", "kg_final_one_hop.txt"}
KG_STOPWORDS = frozenset({
    "用于", "主治", "治疗", "以及", "引起", "所致", "伴有", "症见", "临床", "表现",
    "功能", "以上", "以下", "各种", "一般", "患者", "症状", "可以", "或者", "不同",
    "同时", "如果", "由于", "导致", "出现", "发生", "具有", "作用", "效果", "显著",
    "良好", "明显", "轻度", "重度", "慢性", "急性", "反复", "持续", "加重", "缓解",
    "部位", "局部", "全身",
})
PREG_CAUTION_RE = re.compile(r"妊娠|孕妇|胎动|胎漏|胎寒|滑胎|恶阻|子肿|产前")
PED_CAUTION_RE = re.compile(r"小儿|婴儿|幼儿|儿童|初生|新生儿|奶积|鹅口疮|惊风|疳积")
CLINICAL_SINGLE_CHAR = frozenset({"喘", "哮", "咳", "呕", "泻", "痢", "疟", "痫", "淋", "肿", "痹", "痿", "疸", "厥", "痰"})
FALLBACK_SINGLE_CHAR = frozenset({
    "咳", "喘", "哮", "痰", "呕", "吐", "泻", "痢", "淋", "疝", "痹", "痿",
    "痫", "狂", "疟", "黄", "肿", "疮", "痈", "疽", "癣", "痒", "痛", "热",
    "寒", "燥", "湿", "风", "毒", "瘀", "虚",
})
MODERN_STYLE_RE = re.compile(
    r"^(?:用于|主治|功能主治)|支气管炎|肺炎|感冒|哮喘|慢性胃炎|胃溃疡|肠炎|肝炎|胆囊炎|"
    r"高血压|冠心病|糖尿病|贫血|神经衰弱|肾炎|前列腺炎|咽炎|扁桃体炎|鼻炎|结膜炎|关节炎|皮炎"
)
TCM_CLINICAL_CUES = frozenset({
    "产后", "小儿", "妊娠", "妇人", "老年", "虚劳", "劳嗽", "肺痨", "肺痈", "肺痿", "支饮", "痰饮", "悬饮", "溢饮", "水饮",
    "湿温", "伤寒", "温病", "时疫", "疫痧", "温疫", "感冒", "外感", "风寒", "风热", "风冷", "风湿", "寒湿", "湿热", "燥热",
    "风痰", "痰热", "痰湿", "燥痰", "痰浊", "顽痰", "肺热", "肺虚", "肺寒", "肺燥", "上焦", "中焦", "下焦",
    "气血两亏", "气血两虚", "脾胃虚弱", "脾肺虚弱", "中气虚弱", "肝肾阴虚", "脾肾阳虚", "肾气虚",
    "脾虚", "肾虚", "肺脾", "肝郁", "肝胃", "肝火", "胃火", "心火", "气滞", "气郁", "七情", "血瘀", "瘀血",
    "气虚", "血虚", "阴虚", "阳虚", "虚寒", "虚热", "内热",
    "咯血", "咳血", "吐血", "衄血", "鼻衄", "痰中带血", "便血", "尿血", "下血", "血痢", "泻痢", "泄泻", "久泻", "五更泻",
    "痢疾", "赤痢", "白痢", "便溏", "大便溏", "便秘", "大便干", "大便", "小便不利", "癃闭", "遗尿", "尿频", "消渴",
    "盗汗", "自汗", "汗出", "无汗", "恶寒", "恶风", "发热", "壮热", "身热", "高热", "低热", "寒热", "寒热往来", "骨蒸", "潮热", "痧麻",
    "咽痛", "咽干", "咽喉", "烂喉", "喉痹", "喉风", "乳蛾", "失音", "口疮", "牙痛", "齿痛", "口臭", "口渴", "口干", "烦渴",
    "心烦", "心悸", "怔忡", "惊悸", "失眠", "不寐", "健忘", "烦躁", "谵妄", "谵语", "癫狂", "痫证", "神昏", "昏迷", "厥逆",
    "痉证", "抽搐", "角弓反张", "口眼歪斜", "胸闷", "胸满", "胸痹", "痞满", "胀满", "腹胀", "鼓胀", "胸膈", "胁痛",
    "胃痛", "胃脘痛", "心腹痛", "腹痛", "积聚", "癥瘕", "噎膈", "冷疝", "寒疝", "疝气", "奔豚",
    "浮肿", "水肿", "肿胀", "水停", "脚气", "脚弱", "鹤膝风", "脱肛", "痔疮", "肠风", "脏毒",
    "食少", "纳呆", "不思饮食", "饮食不下", "消化不良", "食积", "伤食", "呕吐", "呕逆", "干呕", "恶心", "嗳气", "呃逆", "吞酸", "嘈杂", "反胃", "霍乱",
    "头晕", "头痛", "偏头痛", "头风", "眩晕", "鼻塞", "鼻渊", "多涕", "目赤", "目昏", "翳膜", "迎风流泪", "雀目", "耳鸣", "耳聋",
    "中风", "半身不遂", "痹痛", "风湿痹", "历节", "痛风", "腰痛", "背痛", "肢痛", "麻木", "痿证", "骨痿", "筋挛",
    "久咳", "暴咳", "干咳", "咳嗽", "咳逆", "咳喘", "哮喘", "气喘", "喘急", "喘促", "喘满", "痰喘", "短气", "少气", "气促", "痰多", "黄痰", "涎沫", "痰涎", "梅核",
    "黄疸", "阳黄", "阴黄", "淋证", "热淋", "石淋", "膏淋", "劳淋", "遗精", "滑精", "阳痿", "早泄", "疟疾",
    "慢惊", "急惊", "惊风", "疳积", "疳疾", "积滞", "夜啼", "鹅口疮", "麻疹", "痘疹", "水痘", "痄腮", "顿咳", "百日咳", "佝偻", "胎毒",
    "崩漏", "崩中", "带下", "白带", "赤白带", "月经", "月经不调", "痛经", "闭经", "经闭",
    "恶阻", "胎动", "胎动不安", "胎漏", "滑胎", "胎寒", "子肿", "恶露", "血晕", "儿枕痛", "乳汁不下", "乳痈", "乳癖", "阴挺", "阴痒",
    "瘰疬", "痰核", "瘿瘤", "乳岩", "疮疡", "疮毒", "痈疽", "发背", "痈肿", "肿毒", "疔疮", "疖肿",
    "丹毒", "缠腰火丹", "湿疹", "瘾疹", "风疹", "疥癣", "顽癣", "白癜风", "脱发", "烫伤", "烧伤",
    "跌打", "跌打损伤", "金疮", "骨折", "扭伤", "蛇咬", "虫咬", "中毒", "蛊毒",
    "支气管炎", "肺炎", "慢性胃炎", "胃溃疡", "肠炎", "肝炎", "胆囊炎", "高血压", "冠心病", "糖尿病", "贫血",
    "神经衰弱", "肾炎", "前列腺炎", "咽炎", "扁桃体炎", "鼻炎", "结膜炎", "关节炎", "颈椎病", "盆腔炎", "附件炎", "乳腺增生", "皮炎",
})


def read_kg_file(path: str | Path) -> str:
    path = Path(path)
    if path.name not in KG_FILES:
        raise ValueError(f"KG file not whitelisted: {path.name}")
    if path.is_symlink() and path.resolve().name not in KG_FILES:
        raise ValueError("KG symlink points outside the filename whitelist")
    return path.read_text(encoding="utf-8-sig")


class TCMKnowledgeBase:
    def __init__(self, lexicon: HerbLexicon, safety: IncompatibilityChecker | None = None,
                 herb_symptoms: dict | None = None, categories: dict | None = None,
                 descriptions: dict | None = None, symptom_syndromes: dict | None = None,
                 syndrome_herbs: dict | None = None, syndrome_principles: dict | None = None,
                 sources: dict | None = None, *,
                 herb_nature: dict | None = None, herb_flavor: dict | None = None,
                 herb_meridian: dict | None = None, herb_caution: dict | None = None,
                 syndrome_profiles: list[tuple[str, str]] | None = None,
                 kg_sym_herbs: dict | None = None, kg_syndrome_symptoms: dict | None = None,
                 herb_functions: dict | None = None,
                 external_kb: ExternalTCMKB | None = None,
                 semantic_encoder: FrozenSemanticEncoder | None = None):
        self.lexicon = lexicon
        self.safety = safety or IncompatibilityChecker({}, lexicon)
        self.external_kb = external_kb
        self.semantic = semantic_encoder if (semantic_encoder is not None and getattr(semantic_encoder, "available", False)) else None
        self.herb_symptoms = MappingProxyType({h: frozenset(v) for h, v in (herb_symptoms or {}).items()})
        self.categories = MappingProxyType({h: frozenset(v) for h, v in (categories or {}).items()})
        self.descriptions = MappingProxyType(dict(descriptions or {}))
        self.symptom_syndromes = MappingProxyType({s: frozenset(v) for s, v in (symptom_syndromes or {}).items()})
        self.syndrome_herbs = MappingProxyType({s: frozenset(v) for s, v in (syndrome_herbs or {}).items()})
        self.syndrome_principles = MappingProxyType({s: frozenset(v) for s, v in (syndrome_principles or {}).items()})
        self.herb_nature = MappingProxyType({h: frozenset(v) for h, v in (herb_nature or {}).items()})
        self.herb_flavor = MappingProxyType({h: frozenset(v) for h, v in (herb_flavor or {}).items()})
        self.herb_meridian = MappingProxyType({h: frozenset(v) for h, v in (herb_meridian or {}).items()})
        self.herb_caution = MappingProxyType({h: frozenset(v) for h, v in (herb_caution or {}).items()})
        self.herb_functions = MappingProxyType({h: frozenset(v) for h, v in (herb_functions or {}).items()})
        self.kg_sym_herbs = MappingProxyType({s: frozenset(v) for s, v in (kg_sym_herbs or {}).items()})
        self.kg_syndrome_symptoms = MappingProxyType({s: frozenset(v) for s, v in (kg_syndrome_symptoms or {}).items()})
        self.syndrome_profiles = tuple(syndrome_profiles or ())
        symptoms = set(self.symptom_syndromes)
        symptoms.update(s for values in self.herb_symptoms.values() for s in values)
        filtered = {s for s in symptoms if len(s) >= 2 or s in CLINICAL_SINGLE_CHAR}
        self.term_re = re.compile("|".join(map(re.escape, sorted(filtered, key=lambda s: (-len(s), s))))) if filtered else None
        cue_vocab = filtered | TCM_CLINICAL_CUES
        self.cue_re = re.compile("|".join(map(re.escape, sorted(cue_vocab, key=lambda s: (-len(s), s))))) if cue_vocab else None
        ont_vocab = set(TCM_CLINICAL_CUES) | {s for s in filtered if 2 <= len(s) <= 6}
        for s in list(ont_vocab):
            if len(s) == 4 and re.fullmatch(r"[\u4e00-\u9fff]{4}", s):
                ont_vocab.add(s[:2])
                ont_vocab.add(s[2:])
        self.ont_re = re.compile("|".join(map(re.escape, sorted(ont_vocab, key=lambda s: (-len(s), s))))) if ont_vocab else None
        # External TCM-KG + TCM-MeSH expanded Chinese clinical ontology (2..5 chars, strictly external!)
        kg_ont_raw = set(TCM_CLINICAL_CUES)
        for src in (self.kg_sym_herbs, self.symptom_syndromes, self.kg_syndrome_symptoms):
            for term in src:
                if 2 <= len(term) <= 5:
                    kg_ont_raw.add(term)
        for syms in self.kg_syndrome_symptoms.values():
            for term in syms:
                if 2 <= len(term) <= 5:
                    kg_ont_raw.add(term)
        if self.external_kb is not None:
            for term in self.external_kb.ontology_terms():
                if 2 <= len(term) <= 6:
                    kg_ont_raw.add(term)
        kg_ont_vocab = set()
        for term in kg_ont_raw:
            if 2 <= len(term) <= 6 and re.fullmatch(r"[\u4e00-\u9fff]+", term):
                kg_ont_vocab.add(term)
                if len(term) == 4:
                    kg_ont_vocab.add(term[:2])
                    kg_ont_vocab.add(term[2:])
        kg_ont_vocab -= KG_STOPWORDS
        self._kg_ont_vocab = frozenset(kg_ont_vocab)
        self.kg_ont_re = (
            re.compile("|".join(map(re.escape, sorted(kg_ont_vocab, key=lambda s: (-len(s), s)))))
            if kg_ont_vocab else None
        )
        self.sources = MappingProxyType(dict(sources or {}))
        # Category descriptions are another read-only source of symptom evidence.
        symptom_herbs: dict[str, set[str]] = defaultdict(set)
        for herb, terms in self.herb_symptoms.items():
            for term in terms:
                if len(term) >= 2 or term in CLINICAL_SINGLE_CHAR:
                    symptom_herbs[term].add(herb)
        for term, hs in self.kg_sym_herbs.items():
            if len(term) >= 2 or term in CLINICAL_SINGLE_CHAR:
                symptom_herbs[term].update(hs)
        for herb, desc in self.descriptions.items():
            for term in self.match_symptoms(desc):
                symptom_herbs[term].add(herb)
        self.symptom_herbs = MappingProxyType({s: frozenset(v) for s, v in symptom_herbs.items()})
        # Monograph TF-IDF index over herbs with rich descriptions (read-only PTM herb_category + KG 功能/主治).
        self._mono_herbs = [h for h in self.lexicon.labels if self.descriptions.get(h, "").strip()]
        if len(self._mono_herbs) >= 5:
            mono_docs = [" ".join([self.descriptions.get(h, ""), *sorted(self.herb_symptoms.get(h, ())),
                                   *sorted(self.categories.get(h, ()))]) for h in self._mono_herbs]
            self._mono_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
            self._mono_mat = self._mono_vec.fit_transform(mono_docs)
        else:
            self._mono_vec = None
            self._mono_mat = None
        # Syndrome-profile TF-IDF index from read-only symptoms.csv.
        if len(self.syndrome_profiles) >= 5:
            self._syn_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), sublinear_tf=True, min_df=1)
            self._syn_mat = self._syn_vec.fit_transform([txt for _, txt in self.syndrome_profiles])
        else:
            self._syn_vec = None
            self._syn_mat = None
        # BM25 index over external TCM-KG syndrome profiles (syndrome -> 治法 / 中药).
        kg_syn_names, kg_syn_docs = [], []
        for syn, syms in sorted(self.kg_syndrome_symptoms.items()):
            if syn not in self.syndrome_principles and syn not in self.syndrome_herbs:
                continue
            toks = [t for t in sorted(syms) if len(t) >= 2] + [syn]
            if toks:
                kg_syn_names.append(syn)
                kg_syn_docs.append(toks)
        self._kg_syn_names = tuple(kg_syn_names)
        self._kg_syn_sets = tuple(set(d) for d in kg_syn_docs)
        self._kg_syn_bm25 = BM25Plus(kg_syn_docs) if len(kg_syn_docs) >= 3 else None

    @classmethod
    def load(cls, ptm_dir: str | Path, lexicon: HerbLexicon,
             safety: IncompatibilityChecker, kg_dir: str | Path | None = None,
             *, external_kb_path: str | Path | None = None,
             external_clean_mode: str = "ultra",
             use_frozen_semantic: bool = False) -> TCMKnowledgeBase:
        root = Path(ptm_dir)
        h2s, cats, s2sy, sy2h, sy2p = (defaultdict(set) for _ in range(5))
        h_nat, h_fla, h_mer, h_cau, h_fun = (defaultdict(set) for _ in range(5))
        kg_s2h, kg_sy2s = defaultdict(set), defaultdict(set)
        descriptions, sources = {}, {}
        syndrome_profiles: list[tuple[str, str]] = []

        def read(path):
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            return path.read_text(encoding="utf-8-sig")

        for name in RELATION_FILES:
            path = root / name
            if not path.exists():
                continue
            for line in read(path).splitlines():
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                head, tail = parts[0].strip(), parts[1].split()
                if name.startswith("herb_"):
                    for herb in lexicon.normalize(head):
                        h2s[herb].update(s for s in tail if s)
                        for s in tail:
                            if len(s) >= 2:
                                kg_s2h[s].add(herb)
                else:
                    for herb in lexicon.normalize_list(tail)[0]:
                        h2s[herb].add(head)
                        if len(head) >= 2:
                            kg_s2h[head].add(herb)
        for path in sorted((root / "herb_category").glob("*/*.txt")):
            text = read(path).strip()
            for herb in lexicon.normalize(path.stem):
                cats[herb].add(path.parent.name.replace("（中药）", ""))
                descriptions[herb] = descriptions.get(herb, "") + " " + text
        path = root / "symptom_category.txt"
        if path.exists():
            for line in read(path).splitlines():
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    s2sy[parts[0].strip()].update(parts[1].split())
        sym_csv = root / "symptoms.csv"
        if sym_csv.exists():
            text = read(sym_csv)
            reader = csv.reader(text.splitlines())
            next(reader, None)
            for row in reader:
                if len(row) >= 3:
                    sym, syn, detail = row[0].strip(), row[1].strip(), row[2].strip()
                    if syn and detail:
                        syndrome_profiles.append((syn, f"{sym} {syn} {detail}"))
                        if sym:
                            s2sy[sym].add(syn)
        if kg_dir:
            kg_root = Path(kg_dir)
            forbidden = sorted(name for name in FORBIDDEN_KG if (kg_root / name).exists())
            if forbidden:
                raise ValueError(f"unsafe KG directory contains forbidden files: {forbidden}; use a separate whitelist-only directory")
            contents = {}
            for name in KG_FILES:
                contents[name] = read_kg_file(kg_root / name)
                sources[str(kg_root / name)] = hashlib.sha256((kg_root / name).read_bytes()).hexdigest()

            def mapping(text):
                result = {}
                for line in text.splitlines():
                    parts = line.rsplit("\t", 1)
                    if len(parts) == 2:
                        result[int(parts[1])] = parts[0].strip()
                return result

            entities, relations = mapping(contents[KG_FILES[0]]), mapping(contents[KG_FILES[1]])
            for line in contents[KG_FILES[2]].splitlines():
                if not line.strip():
                    continue
                head, relation, tail = map(int, line.split())
                if head not in entities or tail not in entities or relation not in relations:
                    raise ValueError("KG triple references an unknown entity/relation")
                a, r, b = entities[head], relations[relation], entities[tail]
                if r == "证候":
                    s2sy[a].add(b)
                    kg_sy2s[b].add(a)
                elif r == "症状":
                    s2sy[b].add(a)
                    kg_sy2s[a].add(b)
                elif r == "中药":
                    norm_h = lexicon.normalize(b)
                    sy2h[a].update(norm_h)
                    if len(a) >= 2:
                        kg_s2h[a].update(norm_h)
                elif r == "治法":
                    sy2p[a].add(b)
                elif r == "主治":
                    for herb in lexicon.normalize(a):
                        descriptions[herb] = descriptions.get(herb, "") + " " + b
                        if len(b) >= 2:
                            kg_s2h[b].add(herb)
                elif r == "功能":
                    for herb in lexicon.normalize(a):
                        descriptions[herb] = descriptions.get(herb, "") + " " + b
                        h_fun[herb].add(b)
                elif r == "药性":
                    for herb in lexicon.normalize(a):
                        h_nat[herb].add(b)
                elif r == "药味":
                    for herb in lexicon.normalize(a):
                        h_fla[herb].add(b)
                elif r == "归经":
                    for herb in lexicon.normalize(a):
                        h_mer[herb].add(b)
                elif r in {"注意", "毒性"}:
                    for herb in lexicon.normalize(a):
                        h_cau[herb].add(b)
                elif r == "部位":
                    for herb in lexicon.normalize(a):
                        if len(b) >= 2:
                            kg_s2h[b].add(herb)
        sem_enc = FrozenSemanticEncoder() if use_frozen_semantic else None
        if sem_enc is not None and not sem_enc.available:
            sem_enc = None
        ext_kb = None
        if external_kb_path:
            ext_path = Path(external_kb_path)
            if ext_path.exists():
                ext_kb = ExternalTCMKB.load(ext_path, clean_mode=external_clean_mode, semantic_encoder=sem_enc)
                sources[str(ext_path)] = ext_kb.signature()
        return cls(lexicon, safety, h2s, cats, descriptions, s2sy, sy2h, sy2p, sources,
                   herb_nature=h_nat, herb_flavor=h_fla, herb_meridian=h_mer,
                   herb_caution=h_cau, syndrome_profiles=syndrome_profiles,
                   kg_sym_herbs=kg_s2h, kg_syndrome_symptoms=kg_sy2s, herb_functions=h_fun,
                   external_kb=ext_kb, semantic_encoder=sem_enc)

    def signature(self) -> str:
        return digest({"sources": dict(self.sources), "lexicon": self.lexicon.surface,
                       "safety": self.safety.rules,
                       "herb_symptoms": {h: sorted(v) for h, v in self.herb_symptoms.items()},
                       "categories": {h: sorted(v) for h, v in self.categories.items()},
                       "descriptions": dict(self.descriptions),
                       "symptom_syndromes": {s: sorted(v) for s, v in self.symptom_syndromes.items()},
                       "syndrome_herbs": {s: sorted(v) for s, v in self.syndrome_herbs.items()},
                       "syndrome_principles": {s: sorted(v) for s, v in self.syndrome_principles.items()},
                       "herb_nature": {h: sorted(v) for h, v in self.herb_nature.items()},
                       "herb_meridian": {h: sorted(v) for h, v in self.herb_meridian.items()},
                       "n_syndrome_profiles": len(self.syndrome_profiles),
                       "n_kg_syndromes": len(self.kg_syndrome_symptoms),
                       "n_kg_sym_herbs": len(self.kg_sym_herbs),
                       "external_kb": self.external_kb.signature() if self.external_kb is not None else ""})

    def herb_property_tag(self, herb: str) -> str:
        """Concise KG property annotation: 药性|归经|功效类别."""
        nat = "/".join(sorted(self.herb_nature.get(herb, ()))[:1])
        mer = "/".join(sorted(self.herb_meridian.get(herb, ()))[:2])
        cat = "/".join(sorted(self.categories.get(herb, ()))[:1])
        parts = [x for x in (nat, mer, cat) if x]
        return f"{herb}({'|'.join(parts)})" if parts else herb

    def herb_profile(self, herb: str) -> dict:
        profile = {"categories": sorted(self.categories.get(herb, ())),
                   "description": self.descriptions.get(herb, "").strip()[:140]}
        if herb in self.herb_nature:
            profile["nature"] = sorted(self.herb_nature[herb])
        if herb in self.herb_flavor:
            profile["flavor"] = sorted(self.herb_flavor[herb])
        if herb in self.herb_meridian:
            profile["meridian"] = sorted(self.herb_meridian[herb])
        return profile

    def monograph_scores(self, text: str) -> dict[str, float]:
        if self._mono_vec is None or self._mono_mat is None or not text.strip():
            return {}
        sims = (self._mono_mat @ self._mono_vec.transform([text]).T).toarray().ravel()
        return {h: float(s) for h, s in zip(self._mono_herbs, sims) if s > 0.0}

    def top_monograph_herbs(self, text: str, limit: int = 12) -> list[dict]:
        scores = self.monograph_scores(text)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]
        return [{"herb": h, "score": round(s, 3), "categories": sorted(self.categories.get(h, ()))}
                for h, s in ranked]

    def match_symptoms(self, text: str) -> list[str]:
        if self.term_re is None:
            return []
        matches = []
        for clause in re.split(r"[，,。；;！!？?\n]", text):
            for match in self.term_re.finditer(clause):
                prefix = clause[max(0, match.start() - 5):match.start()]
                if re.search(r"(?:无|不|未见|否认|没有|不伴)(?:明显)?$", prefix):
                    continue
                term = match.group()
                if term not in matches:
                    matches.append(term)
        return matches

    @staticmethod
    def clinical_style(text: str) -> str:
        return "现代药典" if MODERN_STYLE_RE.search(text or "") else "历代古方"

    def match_ontology_cues(self, text: str) -> list[str]:
        """Match read-only TCM clinical ontology concepts with negation guard and single-char fallback."""
        matches: list[str] = []
        if self.ont_re is not None:
            for clause in re.split(r"[，,。；;！!？?\n、]", text):
                for match in self.ont_re.finditer(clause):
                    prefix = clause[max(0, match.start() - 4):match.start()]
                    if re.search(r"(?:无|不|未见|否认|没有|不伴)(?:明显)?$", prefix):
                        continue
                    term = match.group()
                    if term not in matches:
                        matches.append(term)
        for term in self.match_symptoms(text) + self.match_cues(text):
            if term not in matches:
                matches.append(term)
        covered = "".join(matches)
        for ch in sorted(FALLBACK_SINGLE_CHAR):
            if ch in text and ch not in covered:
                matches.append(ch)
        return matches

    def match_kg_ontology(self, text: str) -> list[str]:
        """Match expanded external TCM-KG + TCM-MeSH Chinese clinical concepts with negation guard."""
        matches: list[str] = []
        seen: set[str] = set()
        if self.kg_ont_re is not None:
            for clause in re.split(r"[，,。；;！!？?\n、]", text):
                for match in self.kg_ont_re.finditer(clause):
                    prefix = clause[max(0, match.start() - 4):match.start()]
                    if re.search(r"(?:无|不|未见|否认|没有|不伴)(?:明显)?$", prefix):
                        continue
                    term = match.group()
                    if term not in seen:
                        seen.add(term)
                        matches.append(term)
                    if len(term) == 4:
                        for sub in (term[:2], term[2:]):
                            if sub in self._kg_ont_vocab and sub not in seen:
                                seen.add(sub)
                                matches.append(sub)
        for term in self.match_ontology_cues(text):
            if term not in seen and term not in KG_STOPWORDS:
                seen.add(term)
                matches.append(term)
        return matches

    def kg_context(self, text: str, cues: list[str] | None = None) -> dict:
        """Structured external TCM-KG 2-hop diagnostic reasoning context (症→证→治法→推荐药 + 禁忌预警)."""
        cues = list(cues) if cues is not None else self.match_kg_ontology(text)
        kg_syndromes: list[dict] = []
        if self._kg_syn_bm25 is not None and cues:
            cue_set = set(cues)
            raw_scores = self._kg_syn_bm25.get_scores(cues)
            scores = [float(raw_scores[i]) if (cue_set & self._kg_syn_sets[i]) else 0.0 for i in range(len(self._kg_syn_names))]
            ranked_idx = sorted(range(len(self._kg_syn_names)), key=lambda i: (-scores[i], self._kg_syn_names[i]))[:4]
            for idx in ranked_idx:
                if scores[idx] <= 0.5:
                    break
                sn = self._kg_syn_names[idx]
                kg_syndromes.append({
                    "syndrome": sn,
                    "principles": sorted(self.syndrome_principles.get(sn, ()))[:3],
                    "kg_herbs": sorted(self.syndrome_herbs.get(sn, ()))[:6],
                })
        h_cov: dict[str, int] = defaultdict(int)
        for term in cues:
            w = 2 if len(term) >= 2 else 1
            for h in self.kg_sym_herbs.get(term, ()):
                h_cov[h] += w
        kg_supported = [h for h, _ in sorted(h_cov.items(), key=lambda kv: (-kv[1], kv[0]))[:16]]
        cautions: list[str] = []
        if PREG_CAUTION_RE.search(text):
            preg_ban = sorted(h for h, cs in self.herb_caution.items() if any("孕妇" in x for x in cs))
            if preg_ban:
                cautions.append(f"妊娠期注意规避KG标注孕妇禁用/慎用药：{'、'.join(preg_ban[:12])}")
        if PED_CAUTION_RE.search(text):
            ped_ban = sorted(h for h, cs in self.herb_caution.items() if any("儿童" in x or "小儿" in x for x in cs))
            if ped_ban:
                cautions.append(f"小儿慎用KG标注药：{'、'.join(ped_ban[:8])}")
        out = {
            "matched_cues": cues[:12],
            "kg_syndromes": kg_syndromes,
            "kg_supported_herbs": kg_supported,
            "cautions": cautions,
        }
        if self.external_kb is not None:
            gb_diag = self.external_kb.match_gb(text, limit=3)
            if gb_diag:
                out["gb_diagnosis"] = [
                    {"kind": g["kind"], "name": g["name"], "desc": g["desc"][:100]}
                    for g in gb_diag
                ]
        return out

    def external_context(self, text: str, prompt_limit: int = 3, *, query_expansion: str | None = None) -> dict:
        """Query the optional zero-leakage ExternalTCMKB for GB standards, authoritative formulas & monographs."""
        if self.external_kb is None:
            return {"gb_diagnosis": [], "formula_scores": {}, "formula_top_lex_sim": 0.0,
                    "readable_formulas": [], "monograph_scores": {}, "external_pairs": []}
        style = self.clinical_style(text)
        gb_diag = self.external_kb.match_gb(text, limit=4)
        fm = self.external_kb.match_formulas(
            text, top_k=45, prompt_limit=prompt_limit, style=style, query_expansion=query_expansion,
        )
        mono = self.external_kb.match_monographs(text, limit=30)
        top_herbs = list(fm["scores"])[:8]
        ext_pairs = self.external_kb.classical_pairs_for(top_herbs, limit=4) if top_herbs else []
        return {
            "gb_diagnosis": gb_diag,
            "formula_scores": fm["scores"],
            "formula_top_lex_sim": float(fm.get("top_lex_sim", 0.0)),
            "readable_formulas": fm["readable_formulas"],
            "monograph_scores": mono,
            "external_pairs": ext_pairs,
        }

    def match_cues(self, text: str) -> list[str]:
        if self.cue_re is None:
            return []
        matches = []
        for clause in re.split(r"[，,。；;！!？?\n]", text):
            for match in self.cue_re.finditer(clause):
                prefix = clause[max(0, match.start() - 5):match.start()]
                if re.search(r"(?:无|不|未见|否认|没有|不伴)(?:明显)?$", prefix):
                    continue
                term = match.group()
                if len(term) >= 2 and term not in matches:
                    matches.append(term)
        return matches

    def candidates(self, text: str, limit: int = 8) -> list[dict]:
        matched = self.match_symptoms(text)
        by_syndrome: dict[str, list[str]] = defaultdict(list)
        syn_scores: dict[str, float] = defaultdict(float)
        for symptom in matched:
            w = 1.0 if len(symptom) >= 2 else 0.4
            for syndrome in self.symptom_syndromes.get(symptom, ()):
                by_syndrome[syndrome].append(symptom)
                syn_scores[syndrome] += w
        if self._syn_vec is not None and self._syn_mat is not None and text.strip():
            sims = (self._syn_mat @ self._syn_vec.transform([text]).T).toarray().ravel()
            top_idx = np.argsort(-sims)[:max(limit, 8)]
            for idx in top_idx:
                sim = float(sims[idx])
                if sim < 0.08:
                    break
                syn = self.syndrome_profiles[int(idx)][0]
                syn_scores[syn] += 2.5 * sim
        ranked = sorted(syn_scores, key=lambda s: (-syn_scores[s], -len(by_syndrome[s]), s))[:limit]
        return [{"syndrome": s, "symptoms": by_syndrome.get(s, []),
                 "principles": sorted(self.syndrome_principles.get(s, ())),
                 "herbs": sorted(self.syndrome_herbs.get(s, ()))} for s in ranked]

    def evidence(self, text: str, max_syndromes: int = 8) -> dict:
        symptoms = self.match_symptoms(text)
        direct = {s: sorted(self.symptom_herbs.get(s, ())) for s in symptoms}
        paths = []
        seen_paths = set()
        for item in self.candidates(text, limit=max_syndromes):
            syndrome = item["syndrome"]
            for symptom in item["symptoms"]:
                for herb in item["herbs"]:
                    triple = (symptom, syndrome, herb)
                    if triple not in seen_paths:
                        seen_paths.add(triple)
                        paths.append([symptom, syndrome, herb])
        mono = self.monograph_scores(text)
        mono_top = sorted(mono.values(), reverse=True)[:10]
        mono_scale = (sum(mono_top) / len(mono_top)) if mono_top else 0.0
        return {"symptoms": symptoms, "direct": direct, "paths": paths,
                "mono_scores": mono, "mono_scale": mono_scale,
                "sym_available": any(direct.values()),
                "mono_available": mono_scale > 0.02,
                "kg_available": bool(paths)}
