from __future__ import annotations

import re

from .schema import DeliberativeOutput

# Domain-general TCM clinical facet schemas spanning all 10 clinical specialties (internal,
# respiratory, digestive, pediatrics, gynecology, dermatology/surgery, ENT, neurology, etc.).
# These represent universal medical taxonomy buckets, NOT dataset-specific herb rules.
CLINICAL_FACETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Population facets
    ("人群:小儿", ("小儿", "婴儿", "幼儿", "初生", "新生儿", "孩儿", "百日咳", "顿咳", "疳积", "疳疾", "惊风", "慢惊", "急惊", "痘疹", "麻疹", "奶积", "夜啼", "鹅口疮")),
    ("人群:妇人经带", ("妇人", "女子", "月经", "经闭", "闭经", "痛经", "崩漏", "崩中", "带下", "白带", "赤白带", "阴痒", "阴挺", "经水")),
    ("人群:产后", ("产后", "恶露", "血晕", "儿枕痛", "乳汁不下", "乳痈")),
    ("人群:妊娠", ("妊娠", "孕妇", "胎动", "胎漏", "胎前", "胎寒", "滑胎", "恶阻", "子肿", "子嗽", "安胎")),
    ("人群:老年虚劳", ("老年", "老人", "高年", "虚劳", "劳嗽", "骨蒸", "潮热", "盗汗", "肺痿", "肺痨", "羸瘦", "虚损", "精血")),
    # Course & acuity
    ("病程:久病慢性", ("久咳", "久嗽", "多年", "长年", "老痰", "宿痰", "久喘", "慢性", "日久", "连年", "经年", "积年", "久泻", "久痢", "久痛", "宿疾", "顽固")),
    ("病程:新感外袭", ("暴咳", "新咳", "感寒", "伤寒", "外感", "风寒", "恶寒", "无汗", "感冒", "发热", "初起", "伤风", "时疫", "温病", "表证")),
    # Respiratory & chest
    ("特征:失音咽喉", ("失音", "音哑", "声哑", "语声不出", "咽痛", "咽干", "咽喉", "喉痹", "喉风", "乳蛾", "喉痒", "嘶哑", "咽炎", "扁桃体")),
    ("特征:出血证", ("咳血", "咯血", "吐血", "唾血", "痰中带血", "衄血", "鼻衄", "便血", "尿血", "下血", "崩漏", "带血", "血痰", "血痢")),
    ("特征:脓毒肺痈", ("肺痈", "吐脓", "脓血", "腥臭", "咳吐脓", "臭痰", "痈疽", "痈肿", "肿毒", "疮毒", "疔疮", "发背", "无名肿毒", "溃烂")),
    ("特征:浮肿水饮", ("浮肿", "水肿", "肿满", "水饮", "支饮", "悬饮", "溢饮", "小便不利", "不得卧", "倚息", "坐卧不得", "鼓胀", "水停", "腹水")),
    ("特征:痰涎壅盛", ("痰多", "黄痰", "痰黄", "稠痰", "浓痰", "顽痰", "胶痰", "痰涎", "涎沫", "痰鸣", "痰核", "瘰疬", "白痰", "稀痰", "吐痰")),
    ("特征:喘促气短", ("气喘", "喘促", "喘急", "喘逆", "上气", "气短", "短气", "哮喘", "哮", "不得睡卧", "喘满", "痰喘", "呼吸困难")),
    # Digestive & middle jiao
    ("特征:呕吐纳呆", ("呕吐", "作呕", "恶心", "反胃", "干呕", "食少", "纳呆", "不思饮食", "食积", "伤食", "消化不良", "嗳气", "呃逆", "吞酸", "嘈杂")),
    ("特征:腹胀痞痛", ("腹胀", "胀满", "痞满", "胸膈", "胸满", "胸闷", "胸痹", "胃痛", "胃脘痛", "腹痛", "心腹痛", "胁痛", "积聚", "癥瘕", "疝气", "寒疝")),
    ("特征:泄泻痢疾", ("泄泻", "便溏", "大便溏", "下利", "痢疾", "赤痢", "白痢", "血痢", "泻痢", "五更泻", "霍乱", "肠炎")),
    ("特征:便秘燥结", ("便秘", "大便干", "大便难", "大便不通", "燥结", "宿便")),
    # Thermal / polarity / sweat
    ("特征:热盛烦渴", ("口渴", "口干", "烦渴", "烦热", "身热", "壮热", "高热", "肺热", "痰热", "实热", "内热", "潮热", "骨蒸", "心烦", "热毒", "火毒", "口疮", "牙痛")),
    ("特征:寒象畏冷", ("恶寒", "畏寒", "寒饮", "风冷", "寒痰", "背冷", "冷汗", "冷痛", "四肢冷", "厥冷", "清涕", "虚寒", "阳虚", "形寒")),
    ("特征:汗出异常", ("盗汗", "自汗", "汗出", "大汗", "冷汗", "无汗")),
    # Mind / neurology / head / sensory
    ("特征:头晕头痛", ("头晕", "头痛", "偏头痛", "头风", "眩晕", "头昏", "目眩", "鼻塞", "鼻渊", "多涕")),
    ("特征:失眠心悸", ("失眠", "不寐", "惊悸", "心悸", "怔忡", "健忘", "烦躁", "谵妄", "谵语", "癫狂", "痫证", "神昏", "昏迷")),
    ("特征:中风抽搐", ("中风", "半身不遂", "口眼歪斜", "抽搐", "痉证", "角弓反张", "惊风", "拘挛", "筋挛", "麻木")),
    ("特征:目耳五官", ("目赤", "目昏", "青盲", "翳膜", "迎风流泪", "雀目", "耳鸣", "耳聋", "耳痛")),
    # Musculoskeletal / skin / urinary / trauma
    ("特征:痹痛腰膝", ("痹痛", "风湿", "历节", "痛风", "腰痛", "背痛", "肢痛", "关节", "骨痿", "痿证", "脚气", "脚弱", "鹤膝风")),
    ("特征:皮肤疮癣", ("湿疹", "瘾疹", "风疹", "疥癣", "顽癣", "疮疡", "丹毒", "瘙痒", "痒", "痔疮", "脱肛", "烫伤", "烧伤")),
    ("特征:外伤跌打", ("跌打", "金疮", "骨折", "扭伤", "打扑", "折伤", "瘀肿", "蛇咬", "虫咬")),
    ("特征:淋浊黄疸", ("淋证", "热淋", "石淋", "膏淋", "小便赤", "尿频", "遗尿", "癃闭", "消渴", "黄疸", "阳黄", "阴黄", "遗精", "阳痿")),
    ("特征:寒热往来", ("寒热往来", "疟疾", "往来寒热", "少阳")),
)

# Standardized TCM pathogenesis & treatment-principle tags parsed from System-2 output
PATHOGENESIS_VOCAB: tuple[str, ...] = (
    "风寒", "风热", "风燥", "风湿", "风痰", "寒湿", "湿热", "燥热", "暑湿",
    "痰热", "痰湿", "痰浊", "痰饮", "寒饮", "寒痰", "燥痰", "水饮", "水湿", "痰瘀",
    "肺热", "肺寒", "肺燥", "肺虚", "肺气虚", "肺阴虚", "脾虚", "脾胃虚弱", "肾虚",
    "肾阳虚", "肾阴虚", "肝郁", "肝火", "肝阳上亢", "肝肾阴虚", "心火", "心血虚", "胃火", "胃寒",
    "气虚", "血虚", "阴虚", "阳虚", "气血两虚", "气滞", "血瘀", "瘀血", "食积", "热毒", "火毒",
    "肺痈", "表实", "表虚", "寒热错杂", "上热下寒", "正虚邪恋", "虫积", "外伤",
    "宣肺", "清肺", "润肺", "温肺", "敛肺", "补肺", "化痰", "涤痰", "燥湿", "利湿", "利水",
    "降气", "平喘", "止咳", "凉血", "止血", "活血", "化瘀", "补血", "健脾", "补肾", "益气",
    "养阴", "温阳", "温中", "解表", "散寒", "疏风", "清热", "泻火", "解毒", "消食", "行气",
    "疏肝", "平肝", "熄风", "安神", "开窍", "固涩", "通下", "软坚", "止痛", "祛风除湿",
)


def clean_formula_name(raw: str) -> str:
    if not raw:
        return ""
    s = re.sub(r"[《》「」『』（）()\[\]]", "", raw).strip()
    s = re.sub(r"(?:加减|合方|化裁|类方|出入|随症加减|合.+)$", "", s).strip()
    if 2 <= len(s) <= 8 and re.fullmatch(r"[\u4e00-\u9fff]+", s):
        return s
    return ""


def extract_clinical_concepts(
    text: str,
    delib: DeliberativeOutput | None,
    kb,
    discovered_cues: dict[str, str] | None = None,
    *,
    include_llm_concepts: bool = True,
    include_conjunctions: bool = True,
) -> list[str]:
    """Extract ONLY human-readable TCM clinical concepts (ZERO raw character n-grams!).

    Combines:
      1) Clinical register & detail level (文风 / 详略)
      2) Universal clinical facets (人群 / 病程 / 特征)
      3) Read-only TCM ontology concepts (症: from PTM + clean TCM-KG)
      4) Agent-discovered clinical cue phrases (自悟词: learned via slow reflection)
      5) Agent System-2 diagnostic perception (辨证 / 方骨 / 备选)
      6) Meaningful 2-concept conjunctions (facet x facet, register x facet)
    """
    concepts: set[str] = set()
    raw_text = text or ""

    # 1. Clinical register & text detail level
    style = kb.clinical_style(raw_text) if hasattr(kb, "clinical_style") else "历代古方"
    if delib is not None and delib.ok and delib.register in {"历代古方", "现代药典"}:
        # Combine deterministic style cue with System-2 register perception
        concepts.add(f"文风:{style}")
        if delib.register != style:
            concepts.add(f"自判文风:{delib.register}")
    else:
        concepts.add(f"文风:{style}")

    clean_len = len(re.sub(r"[\W_]+", "", raw_text))
    if clean_len < 12:
        concepts.add("详略:极简")
    elif clean_len < 24:
        concepts.add("详略:简短")
    elif clean_len <= 48:
        concepts.add("详略:中等")
    else:
        concepts.add("详略:详述")

    # 2. Universal TCM clinical facets
    active_facets: list[str] = []
    for facet_name, keywords in CLINICAL_FACETS:
        if any(kw in raw_text for kw in keywords):
            concepts.add(facet_name)
            active_facets.append(facet_name)

    # 3. Read-only TCM ontology concepts (negation-guarded symptom/term concepts)
    ont_terms: list[str] = []
    if hasattr(kb, "match_kg_ontology"):
        ont_terms = kb.match_kg_ontology(raw_text)
    elif hasattr(kb, "match_cues"):
        ont_terms = kb.match_cues(raw_text)
    elif hasattr(kb, "match_symptoms"):
        ont_terms = kb.match_symptoms(raw_text)
    for term in ont_terms:
        if len(term) >= 2 or term in {"喘", "哮", "咳", "呕", "泻", "痢", "淋", "肿", "痹", "痿", "疸", "痰", "血"}:
            concepts.add(f"症:{term}")

    # 4. Agent-discovered clinical cue phrases (autonomously learned by Reflector)
    if discovered_cues:
        for cue in discovered_cues:
            if cue and 2 <= len(cue) <= 6 and cue in raw_text:
                concepts.add(f"自悟词:{cue}")

    # 5. Agent System-2 diagnostic perception (syndrome / pathogenesis / principle / formula)
    if include_llm_concepts and delib is not None and delib.ok:
        if delib.population and delib.population != "通用":
            concepts.add(f"自判人群:{delib.population}")
        for tag in delib.pathogenesis_tags:
            t = str(tag).strip()
            if 2 <= len(t) <= 8:
                concepts.add(f"辨证:{t}")
        diag_blob = f"{delib.syndrome} {delib.principle} {delib.formula}"
        for tag in PATHOGENESIS_VOCAB:
            if tag in diag_blob:
                concepts.add(f"辨证:{tag}")
        fm = clean_formula_name(delib.formula)
        if fm:
            concepts.add(f"方骨:{fm}")
        if delib.alt_syndrome:
            for tag in PATHOGENESIS_VOCAB:
                if tag in delib.alt_syndrome:
                    concepts.add(f"备选:{tag}")

    # 6. Multi-cue clinical conjunctions (compositional syndrome-differentiation interactions)
    if include_conjunctions:
        # Pairwise facet conjunctions + register x facet
        base_conj = [f"文风:{style}"] + sorted(active_facets)[:6]
        for i in range(len(base_conj)):
            for j in range(i + 1, len(base_conj)):
                concepts.add(f"{base_conj[i]}∧{base_conj[j]}")
        # Top distinct 2-char+ non-overlapping symptom pairs (avoid substring self-pairs & explosion)
        multi_syms = [t for t in ont_terms if len(t) >= 2][:6]
        for i in range(len(multi_syms)):
            for j in range(i + 1, len(multi_syms)):
                a, b = sorted((multi_syms[i], multi_syms[j]))
                if a in b or b in a:
                    continue
                concepts.add(f"复症:{a}∧{b}")

    return sorted(concepts)
