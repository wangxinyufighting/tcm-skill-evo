# Qualitative Examples of Autonomously Evolved, OOF-Verified Pure-JSON Skill Cards

> Extracted directly from archived JSON skill libraries (zero manual editing) for paper figures, case studies, and clinician audit sections.

## 1. Western Clinical Differential Diagnosis (`DDXPlus`, NeurIPS 2022 — 48 Cards vs 4,000 Raw Patients = 83.3× Compression)

Notice the explicit triad that powers the `+17.24pp DDF1` gain over `Case_RAG`: **Pathognomonic Positive Cues** + **Mandatory Expected Cues (Absence Rule-Out)** + **Contraindications (Presence Rule-Out)**.

```json
[
  {
    "cid": "C01",
    "disease": "Acute COPD exacerbation / infection",
    "n_primary": 62,
    "n_ddx": 233,
    "oof_f1": 0.6254,
    "pathognomonic_cues": [
      {
        "finding": "Have you noticed a wheezing sound when you exhale",
        "lift": "20.1x",
        "rate": "65%"
      },
      {
        "finding": "Have you had one or several flare ups of chronic obstructive pulmonary disease (COPD) in the past year",
        "lift": "1626.4x",
        "rate": "22%"
      },
      {
        "finding": "Do you have a chronic obstructive pulmonary disease (COPD)",
        "lift": "16.4x",
        "rate": "54%"
      },
      {
        "finding": "Do you have a cough that produces colored or more abundant sputum than usual",
        "lift": "12.1x",
        "rate": "60%"
      },
      {
        "finding": "Do you work in the mining sector",
        "lift": "1207.7x",
        "rate": "16%"
      }
    ],
    "mandatory_cues": [
      {
        "finding": "Have you traveled out of the country in the last 4 weeks: N",
        "rate": "99%"
      },
      {
        "finding": "Are you experiencing shortness of breath or difficulty breathing in a significant way",
        "rate": "87%"
      },
      {
        "finding": "Do you have a cough",
        "rate": "71%"
      }
    ],
    "contraindications": [
      {
        "finding": "Age: pediatric(<18)",
        "rate_vs_bg": "0% vs 20%"
      },
      {
        "finding": "Do you feel pain somewhere: forehead",
        "rate_vs_bg": "0% vs 16%"
      },
      {
        "finding": "Characterize your pain: heavy",
        "rate_vs_bg": "0% vs 15%"
      },
      {
        "finding": "Characterize your pain: tedious",
        "rate_vs_bg": "0% vs 13%"
      }
    ],
    "differential_confusers": [
      {
        "confuser": "Bronchospasm / acute asthma exacerbation",
        "favoring_this_card": [
          "Do you work in the mining sector",
          "Have you had one or several flare ups of chronic obstructive pulmonary disease (COPD) in the past year"
        ]
      },
      {
        "confuser": "Bronchiectasis",
        "favoring_this_card": [
          "Do you have a known severe food allergy",
          "Where is the affected region located: mouth"
        ]
      }
    ]
  },
  {
    "cid": "C02",
    "disease": "Acute dystonic reactions",
    "n_primary": 96,
    "n_ddx": 1523,
    "oof_f1": 0.8197,
    "pathognomonic_cues": [
      {
        "finding": "Are you experiencing shortness of breath or difficulty breathing in a significant way",
        "lift": "51.9x",
        "rate": "97%"
      },
      {
        "finding": "Do you feel pain somewhere: side of the chest(L)",
        "lift": "3.8x",
        "rate": "19%"
      },
      {
        "finding": "Have you noticed a wheezing sound when you exhale",
        "lift": "3.4x",
        "rate": "12%"
      }
    ],
    "mandatory_cues": [
      {
        "finding": "Are you experiencing shortness of breath or difficulty breathing in a significant way",
        "rate": "97%"
      }
    ],
    "contraindications": [
      {
        "finding": "Do you attend or work in a daycare",
        "rate_vs_bg": "0% vs 15%"
      },
      {
        "finding": "Do you live with 4 or more people",
        "rate_vs_bg": "0% vs 15%"
      },
      {
        "finding": "Do you feel pain somewhere: cheek(R)",
        "rate_vs_bg": "0% vs 12%"
      },
      {
        "finding": "Do you feel pain somewhere: cheek(L)",
        "rate_vs_bg": "0% vs 12%"
      }
    ],
    "differential_confusers": [
      {
        "confuser": "Guillain-Barré syndrome",
        "favoring_this_card": [
          "Have you started or taken any antipsychotic medication within the last 7 days",
          "Have you been treated in hospital recently for nausea, agitation, intoxication or aggressive behavior and received medication via an intravenous or intramuscular route"
        ]
      },
      {
        "confuser": "Atrial fibrillation",
        "favoring_this_card": [
          "Have you been treated in hospital recently for nausea, agitation, intoxication or aggressive behavior and received medication via an intravenous or intramuscular route",
          "Have you started or taken any antipsychotic medication within the last 7 days"
        ]
      }
    ]
  },
  {
    "cid": "C03",
    "disease": "Acute laryngitis",
    "n_primary": 99,
    "n_ddx": 514,
    "oof_f1": 0.7495,
    "pathognomonic_cues": [
      {
        "finding": "Have you noticed that the tone of your voice has become deeper, softer or hoarse",
        "lift": "1740.1x",
        "rate": "25%"
      },
      {
        "finding": "Do you feel pain somewhere: pharynx",
        "lift": "24.3x",
        "rate": "56%"
      },
      {
        "finding": "Do you feel pain somewhere: tonsil(R)",
        "lift": "23.0x",
        "rate": "47%"
      },
      {
        "finding": "Do you feel pain somewhere: palace",
        "lift": "23.7x",
        "rate": "45%"
      },
      {
        "finding": "Do you feel pain somewhere: thyroid cartilage",
        "lift": "24.2x",
        "rate": "41%"
      }
    ],
    "mandatory_cues": [
      {
        "finding": "Do you have pain somewhere, related to your reason for consulting",
        "rate": "97%"
      },
      {
        "finding": "Have you traveled out of the country in the last 4 weeks: N",
        "rate": "96%"
      },
      {
        "finding": "Does the pain radiate to another location: nowhere",
        "rate": "73%"
      }
    ],
    "contraindications": [
      {
        "finding": "Characterize your pain: tugging",
        "rate_vs_bg": "0% vs 12%"
      },
      {
        "finding": "Do you have swelling in one or more areas of your body",
        "rate_vs_bg": "0% vs 11%"
      },
      {
        "finding": "Characterize your pain: a cramp",
        "rate_vs_bg": "0% vs 10%"
      },
      {
        "finding": "Do you feel lightheaded and dizzy or do you feel like you are about to faint",
        "rate_vs_bg": "0% vs 9%"
      }
    ],
    "differential_confusers": [
      {
        "confuser": "Viral pharyngitis",
        "favoring_this_card": [
          "Have you noticed that the tone of your voice has become deeper, softer or hoarse",
          "Do you feel pain somewhere: trachea"
        ]
      },
      {
        "confuser": "Bronchitis",
        "favoring_this_card": [
          "Have you noticed that the tone of your voice has become deeper, softer or hoarse",
          "Do you have pain that improves when you lean forward"
        ]
      }
    ]
  }
]
```

## 2. Classical TCM Prescribing (`PTM-FULL`, Zero-Memory `E4 v5` — 162 Formula Cards + Stage-4 `±` Residual Skills)

### 2.1 Stage-3 Graduated `FormulaSyndromeCard`s
```json
[
  {
    "fid": "F001",
    "name": "经典方证·二陈汤",
    "verification_status": "verified_classic",
    "n_cases": 131,
    "oof_p5": 0.3292,
    "baseline_p5": 0.1131,
    "li": "归经在肺",
    "fa": "化痰止咳平喘",
    "triggers": [
      "咳嗽",
      "痰",
      "呕吐纳呆",
      "呕吐"
    ],
    "jun_herbs": [
      "半夏",
      "杏仁"
    ],
    "chen_herbs": [
      "陈皮",
      "茯苓"
    ],
    "routing_contraindications": {
      "文风:历代古方∧特征:热盛烦渴": -0.1049,
      "症:风": -0.1186,
      "症根:乳": -0.1036,
      "症根:痛": -0.1193
    }
  },
  {
    "fid": "F002",
    "name": "经典方证·保和丸",
    "verification_status": "verified_classic",
    "n_cases": 83,
    "oof_p5": 0.4293,
    "baseline_p5": 0.0631,
    "li": "自悟·食积",
    "fa": "理气行滞",
    "triggers": [
      "呕吐纳呆",
      "腹胀痞痛",
      "腹胀",
      "胀满"
    ],
    "jun_herbs": [
      "山楂",
      "厚朴"
    ],
    "chen_herbs": [
      "陈皮",
      "砂仁",
      "神曲"
    ],
    "routing_contraindications": {
      "复症:呕吐∧头痛": -0.0865,
      "复症:恶心∧腹痛": -0.1025,
      "特征:喘促气短∧病程:新感外袭": -0.0884,
      "症:过多": -0.0862
    }
  },
  {
    "fid": "F003",
    "name": "经典方证·黄连解毒汤",
    "verification_status": "verified_classic",
    "n_cases": 65,
    "oof_p5": 0.2812,
    "baseline_p5": 0.0749,
    "li": "药性寒凉",
    "fa": "清热泻火",
    "triggers": [
      "热盛烦渴",
      "烦躁",
      "热毒",
      "疮"
    ],
    "jun_herbs": [
      "黄芩",
      "大黄"
    ],
    "chen_herbs": [
      "升麻",
      "犀角",
      "黄连"
    ],
    "routing_contraindications": {
      "复症:伤寒∧头痛": -0.1237,
      "症:寒": -0.1025,
      "症:痰": -0.1302,
      "症根:喘": -0.1045
    }
  }
]
```

### 2.2 Stage-4 `随症加减` Positive/Negative Residual Skills (`+add_herbs` / `-subtract_herbs`)
```json
[
  {
    "add_herbs": {
      "侧柏叶": 0.479,
      "百合": 0.61,
      "荷叶": 0.448,
      "蒲黄": 1.269,
      "藕节": 0.581,
      "蜂蜜": 0.721,
      "血余炭": 0.442,
      "阿胶": 0.935
    },
    "clinical_sign": "症:吐血",
    "n_cases": 128,
    "subtract_herbs": {
      "升麻": -0.411,
      "大黄": -0.522,
      "防风": -0.417,
      "黄芩": -0.519,
      "黄连": -0.497
    }
  },
  {
    "add_herbs": {
      "侧柏叶": 0.477,
      "百合": 0.607,
      "荷叶": 0.446,
      "蒲黄": 1.265,
      "藕节": 0.579,
      "蜂蜜": 0.719,
      "血余炭": 0.441,
      "阿胶": 0.927
    },
    "clinical_sign": "自悟症:吐血",
    "n_cases": 129,
    "subtract_herbs": {
      "升麻": -0.41,
      "大黄": -0.521,
      "防风": -0.418,
      "黄芩": -0.52,
      "黄连": -0.497
    }
  },
  {
    "add_herbs": {
      "侧柏叶": 0.427,
      "地榆": 0.415,
      "百合": 0.394,
      "蒲黄": 0.999,
      "藕节": 0.446,
      "蜂蜜": 0.565,
      "血余炭": 0.499,
      "阿胶": 0.771
    },
    "clinical_sign": "特征:出血证",
    "n_cases": 227,
    "subtract_herbs": {
      "升麻": -0.282,
      "大黄": -0.552,
      "羌活": -0.325,
      "苍术": -0.285,
      "防风": -0.379
    }
  },
  {
    "add_herbs": {
      "半夏": 0.434,
      "川贝母": 0.681,
      "杏仁": 0.42,
      "桑白皮": 0.646,
      "款冬花": 0.619,
      "紫菀": 0.51,
      "葶苈子": 0.498,
      "阿胶": 0.408
    },
    "clinical_sign": "症:咳嗽",
    "n_cases": 345,
    "subtract_herbs": {
      "木香": -0.26,
      "槟榔": -0.215,
      "沉香": -0.218,
      "麝香": -0.243,
      "黄芪": -0.249
    }
  }
]
```

## 3. Modern Hospital Outpatient EMRs (`Gancao-EMR`, `Qwen2.5-7B-Instruct`)

```json
[
  {
    "fid": "F001",
    "name": "经典方证·二陈汤",
    "n_cases": 409,
    "oof_p5": 0.5304,
    "baseline_p5": 0.1978,
    "li": "归经脾胃",
    "fa": "发汗解表",
    "triggers": [
      "咳嗽",
      "痰涎壅盛",
      "咽部",
      "难咯"
    ],
    "jun_herbs": [
      "半夏",
      "桔梗"
    ],
    "chen_herbs": [
      "黄芩",
      "辛夷",
      "厚朴"
    ]
  },
  {
    "fid": "F002",
    "name": "经典方证·归脾汤",
    "n_cases": 293,
    "oof_p5": 0.3808,
    "baseline_p5": 0.1992,
    "li": "归经脾胃",
    "fa": "发汗解表",
    "triggers": [
      "失眠心悸",
      "神疲",
      "心悸",
      "乏力"
    ],
    "jun_herbs": [
      "白术",
      "党参"
    ],
    "chen_herbs": [
      "干姜",
      "大枣"
    ]
  },
  {
    "fid": "F003",
    "name": "经典方证·六味地黄汤",
    "n_cases": 205,
    "oof_p5": 0.2706,
    "baseline_p5": 0.1127,
    "li": "归经脾胃",
    "fa": "发汗解表",
    "triggers": [
      "晨起",
      "病史",
      "汗出异常",
      "热盛烦渴"
    ],
    "jun_herbs": [
      "山药",
      "麦冬"
    ],
    "chen_herbs": [
      "女贞子"
    ]
  }
]
```

## 4. Western Rare-Disease Phenotype Diagnosis (`RareBench` — 68 Cards vs 785 Raw Patients = 11.5× Compression)

```json
[
  {
    "cid": "D001",
    "disease": "Phenylketonuria",
    "n_cases": 95,
    "oof_hit@5": 1.0,
    "pathognomonic_phenotypes": [
      {
        "lift": 7.39,
        "phenotype": "Hyperphenylalaninemia",
        "prob": 0.995,
        "rate": "99%",
        "weight": 0.6656
      },
      {
        "lift": 6.67,
        "phenotype": "Hypertyrosinemia",
        "prob": 0.797,
        "rate": "80%",
        "weight": 0.5108
      },
      {
        "lift": 4.51,
        "phenotype": "Abnormality of prenatal development or birth",
        "prob": 0.568,
        "rate": "57%",
        "weight": 0.3049
      },
      {
        "lift": 2.35,
        "phenotype": "Neonatal death",
        "prob": 0.693,
        "rate": "69%",
        "weight": 0.2635
      },
      {
        "lift": 4.37,
        "phenotype": "Death in early adulthood",
        "prob": 0.255,
        "rate": "26%",
        "weight": 0.1349
      }
    ],
    "differential_confusers": [
      {
        "confuser": "Tyrosinemia I",
        "favoring_this_card": [
          "Hyperphenylalaninemia",
          "Abnormality of prenatal development or birth",
          "Hypertyrosinemia"
        ],
        "overlap": 0.4
      },
      {
        "confuser": "Medium chain acyl-CoA dehydrogenase deficiency",
        "favoring_this_card": [
          "Hyperphenylalaninemia",
          "Hypertyrosinemia",
          "Death in early adulthood"
        ],
        "overlap": 0.36
      }
    ]
  },
  {
    "cid": "D002",
    "disease": "Methylmalonic acidemia",
    "n_cases": 28,
    "oof_hit@5": 1.0,
    "pathognomonic_phenotypes": [
      {
        "lift": 25.73,
        "phenotype": "Methylmalonic aciduria",
        "prob": 0.948,
        "rate": "95%",
        "weight": 0.6817
      },
      {
        "lift": 23.75,
        "phenotype": "Methylmalonic acidemia",
        "prob": 0.362,
        "rate": "36%",
        "weight": 0.2542
      },
      {
        "lift": 7.07,
        "phenotype": "Abnormal circulating carnitine concentration",
        "prob": 0.431,
        "rate": "43%",
        "weight": 0.1969
      },
      {
        "lift": 25.44,
        "phenotype": "Decreased methylmalonyl-CoA mutase activity",
        "prob": 0.259,
        "rate": "26%",
        "weight": 0.1853
      },
      {
        "lift": 4.1,
        "phenotype": "Hyperammonemia",
        "prob": 0.5,
        "rate": "50%",
        "weight": 0.1782
      }
    ],
    "differential_confusers": [
      {
        "confuser": "Vitamin B12-unresponsive methylmalonic acidemia",
        "favoring_this_card": [
          "Hyperhomocystinemia",
          "Death in childhood"
        ],
        "overlap": 0.93
      },
      {
        "confuser": "Methylmalonic acidemia with homocystinuria, type cblC",
        "favoring_this_card": [
          "Methylmalonic aciduria",
          "Methylmalonic acidemia",
          "Decreased methylmalonyl-CoA mutase activity"
        ],
        "overlap": 0.37
      }
    ]
  }
]
```
