from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from tcmskill.evo_v8 import (
    FrozenSkillConfig,
    check_gepa_environment,
    load_finer_benchmark,
    load_ledgar_benchmark,
    load_medcalc_benchmark,
    load_tcmsd_benchmark,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-API preflight audit & sample Skill SOP export for evo_v8.")
    ap.add_argument("--out", type=Path, default=Path("runs/evo_v8_preflight"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = FrozenSkillConfig()
    report: dict[str, object] = {
        "frozen_config": cfg.to_dict(),
        "gepa_env": check_gepa_environment(),
        "benchmarks": {},
    }

    # 1. TCM-SD
    if Path("data/external/TCM-SD/train.json").exists():
        tcm = load_tcmsd_benchmark()
        report["benchmarks"]["tcm_sd"] = {
            "n_skills": len(tcm["spec"].seed_library.skills),
            "train_seen_syns": len(tcm["train_seen_syns"]),
            "dev_unseen_syns": len(tcm["dev_unseen_syns"]),
            "test_unseen_syns_reserved": len(tcm["test_unseen_syns_reserved"]),
            "cross_disease_held_lcds": len(tcm["cross_disease_held_lcds"]),
            "invertibility": tcm["spec"].invertibility,
        }
        (args.out / "sample_sop_tcm_sd.md").write_text(
            tcm["spec"].seed_library.skills["tcm_nat_毒"].to_markdown() + "\n",
            encoding="utf-8",
        )

    # 2. MedCalc-Bench-v1.2
    if Path("data/external/MedCalc-Bench-v1.2/train_data_11_18_final.csv").exists():
        mc = load_medcalc_benchmark()
        report["benchmarks"]["medcalc"] = {
            "n_shared_var_skills": len(mc["shared_vars"]),
            "calc_set_a": len(mc["calc_set_a"]),
            "calc_set_b": len(mc["calc_set_b"]),
            "max_note_chars_untruncated": mc["max_note_chars"],
            "invertibility": mc["spec"].invertibility,
        }
        sample_sid = next(iter(sorted(mc["spec"].seed_library.skills.keys())))
        (args.out / "sample_sop_medcalc.md").write_text(
            mc["spec"].seed_library.skills[sample_sid].to_markdown() + "\n",
            encoding="utf-8",
        )

    # 3. LEDGAR
    if Path("data/external/LexGLUE/ledgar/val.parquet").exists():
        lg = load_ledgar_benchmark()
        report["benchmarks"]["ledgar"] = {
            "n_skills": len(lg["label_names"]),
            "n_train": len(lg["train_rows"]),
            "n_val": len(lg["val_rows"]),
            "n_val_hard_no_label_cue": len(lg["hard_val_indices"]),
            "max_val_chars_untruncated": lg["max_val_chars"],
            "invertibility": lg["spec"].invertibility,
        }
        sample_sid = next(iter(sorted(lg["spec"].seed_library.skills.keys())))
        (args.out / "sample_sop_ledgar.md").write_text(
            lg["spec"].seed_library.skills[sample_sid].to_markdown() + "\n",
            encoding="utf-8",
        )

    # 4. FiNER (ACE Home Turf)
    try:
        fn = load_finer_benchmark()
        report["benchmarks"]["finer"] = {"status": "ready", "n_tags": len(fn["tags"])}
    except FileNotFoundError as exc:
        report["benchmarks"]["finer"] = {"status": "not_downloaded", "note": str(exc)}

    out_json = args.out / "preflight_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
