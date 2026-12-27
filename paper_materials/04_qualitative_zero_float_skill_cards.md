# Qualitative Examples of Zero-Float Role-Separated Pure-Symbolic Skill Cards (`2026-12-27`)

> Extracted verbatim from archived blind-test skill libraries (programmatically verified by `assert_zero_floats` — **zero float weights, zero log-odds tables, zero manual editing**).

## 1. Western Clinical Differential Diagnosis — `DDXPlus` (`49` Cards = `31.2 KB` = `157.8×` True Byte Compression)

```json
[
  {
    "co_differentials": [
      "Bronchitis",
      "Bronchiectasis",
      "Pneumonia",
      "Anemia",
      "Guillain-Barré syndrome",
      "Pulmonary embolism",
      "PSVT",
      "Acute dystonic reactions"
    ],
    "disease": "Acute COPD exacerbation / infection",
    "id": "C01",
    "primary_anchors": [
      "Recent/Hx: one or several flare ups of chronic obstructive pulmonary disease (COPD) in the past year",
      "Work in the mining sector",
      "Work in construction",
      "Hx: gastroesophageal reflux",
      "Work in agriculture"
    ],
    "primary_exclusions": [
      "Has pain",
      "Pain radiates to: nowhere"
    ],
    "primary_prerequisites": [
      "Hx: gastroesophageal reflux",
      "A wheezing sound when you exhale",
      "Recent/Hx: one or several flare ups of chronic obstructive pulmonary disease (COPD) in the past year"
    ]
  },
  {
    "co_differentials": [
      "Possible NSTEMI / STEMI",
      "Unstable angina",
      "Stable angina",
      "Viral pharyngitis",
      "Bronchitis",
      "Chagas",
      "Tuberculosis",
      "Epiglottitis"
    ],
    "disease": "Acute laryngitis",
    "id": "C03",
    "primary_anchors": [
      "The tone of your voice has become deeper, softer or hoarse",
      "Pain site: trachea",
      "Pain site: under the jaw",
      "Pain site: palace",
      "Recent/Hx: a cold in the last 2 weeks"
    ],
    "primary_exclusions": [
      "Shortness of breath or difficulty breathing in a significant way",
      "Pain quality: sharp"
    ],
    "primary_prerequisites": [
      "The tone of your voice has become deeper, softer or hoarse",
      "Pain quality: burning",
      "Pain radiates to: nowhere"
    ]
  },
  {
    "co_differentials": [
      "GERD",
      "Sarcoidosis",
      "Pancreatic neoplasm",
      "Acute dystonic reactions",
      "PSVT",
      "Atrial fibrillation",
      "Possible NSTEMI / STEMI",
      "Anemia"
    ],
    "disease": "Boerhaave",
    "id": "C11",
    "primary_anchors": [
      "Have you vomited several times or have you made several efforts to vomit",
      "Pain quality: heartbreaking",
      "Have you recently thrown up blood or something resembling coffee beans",
      "Pain quality: sickening",
      "Pain quality: violent"
    ],
    "primary_exclusions": [
      "A cough",
      "Pain quality: sensitive"
    ],
    "primary_prerequisites": [
      "Have you vomited several times or have you made several efforts to vomit",
      "Pain quality: sickening",
      "Feeling nauseous or do you feel like vomiting"
    ]
  }
]
```

## 2. TCM Bounded Specialty — `KECHUAN` 咳喘 (`31` Cards = `8.9 KB` = `78.3×` True Byte Compression)

```json
[
  {
    "core_herbs": [
      "天竺黄",
      "朱砂",
      "麝香",
      "僵蚕",
      "牛黄",
      "胆南星",
      "冰片"
    ],
    "id": "S01",
    "jun_herbs": [
      "天竺黄",
      "朱砂",
      "麝香"
    ],
    "primary_anchors": [
      "惊风",
      "抽搐",
      "急慢惊",
      "小儿急",
      "搐搦",
      "涎壅"
    ],
    "primary_exclusions": [],
    "primary_prerequisites": [],
    "syndrome_label": "惊风·抽搐·急慢惊"
  },
  {
    "core_herbs": [
      "款冬花",
      "紫菀",
      "川贝母",
      "杏仁",
      "甘草",
      "桑白皮",
      "人参"
    ],
    "id": "S02",
    "jun_herbs": [
      "款冬花",
      "紫菀",
      "川贝母"
    ],
    "primary_anchors": [
      "肺气",
      "咳嗽喘"
    ],
    "primary_exclusions": [],
    "primary_prerequisites": [],
    "syndrome_label": "肺气·咳嗽喘"
  },
  {
    "core_herbs": [
      "当归",
      "白芍",
      "熟地黄",
      "甘草",
      "白术",
      "人参",
      "茯苓"
    ],
    "id": "S03",
    "jun_herbs": [
      "当归",
      "白芍",
      "熟地黄"
    ],
    "primary_anchors": [
      "自汗",
      "产后",
      "虚损",
      "虚劳",
      "盗汗",
      "四肢"
    ],
    "primary_exclusions": [],
    "primary_prerequisites": [],
    "syndrome_label": "自汗·产后·虚损"
  }
]
```

## 3. TCM Open-Tail 10-Specialty — `PTM-FULL` (`57` Cards = `16.5 KB` = `31.4×` True Byte Compression)

```json
[
  {
    "core_herbs": [
      "没药",
      "乳香",
      "血竭"
    ],
    "id": "S01",
    "jun_herbs": [
      "没药",
      "乳香",
      "血竭"
    ],
    "primary_anchors": [
      "无名肿",
      "肿毒",
      "瘰疬",
      "发背",
      "痈疽"
    ],
    "primary_exclusions": [],
    "primary_prerequisites": [],
    "syndrome_label": "无名肿·肿毒·瘰疬"
  },
  {
    "core_herbs": [
      "全蝎",
      "天麻",
      "僵蚕",
      "防风",
      "白附子",
      "天南星",
      "羌活"
    ],
    "id": "S02",
    "jun_herbs": [
      "全蝎",
      "天麻",
      "僵蚕"
    ],
    "primary_anchors": [
      "半身不遂",
      "口噤",
      "口眼",
      "伤风",
      "惊风"
    ],
    "primary_exclusions": [],
    "primary_prerequisites": [],
    "syndrome_label": "半身不遂·口噤·口眼"
  },
  {
    "core_herbs": [
      "石膏",
      "知母",
      "葛根",
      "甘草"
    ],
    "id": "S03",
    "jun_herbs": [
      "石膏",
      "知母",
      "葛根"
    ],
    "primary_anchors": [
      "烦渴",
      "口干",
      "烦躁",
      "烦闷"
    ],
    "primary_exclusions": [],
    "primary_prerequisites": [],
    "syndrome_label": "烦渴·口干·烦躁"
  }
]
```
