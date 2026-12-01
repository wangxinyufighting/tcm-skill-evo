# Repository Guidelines

## Project Overview

`tcm-skill-evo` (`tcmskill`) is a research framework for **self-evolving prescribing-skill memory in Traditional Chinese Medicine (TCM) herb recommendation** on the PTM dataset (33,765 aligned prescriptions). LLM weights stay frozen; learning happens by evolving structured or narrative skill libraries over a prequential clinical case stream (*predict prescription before ground-truth reveal $\rightarrow$ score after reveal $\rightarrow$ reflect, validate, and update skill memory*).

The repository maintains multiple protocol generations side by side to preserve checkpoint hash compatibility:
- **v9 (`skill-library-v9.3`, `src/tcmskill/skilllib/`)**: Disease-block skill card library (`SkillCard`) with pre-reveal reading/ranking (`Reader`), 8-slot rollout (`Rollout`), 3-check post-reveal review (`Reviewer`), and periodic card organization (`Organizer`).
- **v8 (`set-evolution-v8` & Foundation, `src/tcmskill/sets/`, `src/tcmskill/foundation/`)**: Multi-prescription set generation ($K \le 3$ distinct treatment-principle candidates) with on-demand knowledge queries, paired A/B drop-one stop-loss (`Ledger`), and skill document curation (`curator.py`).
- **v6–v7 (`knowledge-evolution-v7`, `src/tcmskill/knowledge*.py`)**: Multi-view evidence packets (`relation`, `syndrome`, `case`, `integrated`), label-blind semantic routing (`SkillRouter`), working-skill exploration, and 3-tier skill lifecycle (`hypothesis` $\rightarrow$ `pending` $\rightarrow$ `formal`).
- **v1–v5 (`src/tcmskill/*.py`)**: Structured Li–Fa–Fang–Yao skill induction (`SkillMethod`, `OfflineBuilder`), heuristic/learned post-hoc decision layers (`decision.py`, `learned.py`), and group-contrast gated `SkillBook` evolution (`skillbook.py`).

---

## Architecture & Data Flow

```
Raw PTM (data/raw/PTM) + kb/{herb_aliases.json, incompatibility.json, tcm_kg/}
  │
  ▼  scripts/prepare_data.py ──► tcmskill.data.prepare() + herbs.HerbLexicon (FMM + alias normalization)
Processed Dataset: data/processed/{cases.jsonl, splits.json, herb_info.json, meta.json}
  │
  ▼  tcmskill.data.Resources (Cases, HerbLexicon, HerbInfo, IncompatibilityChecker, TF-IDF index)
  ├──► [v9 Skill Library] (src/tcmskill/skilllib/)
  │      blocks.split_block() ──► Reader.retrieve() & Reader.plan() (seeds S0..S2, cards, drafts D1..)
  │      ──► Rollout.run() (8 slots: T=0 base + T=0.7 resamples _r1.._r3) ──► flush rollouts/<cid>.json
  │      ──► Reveal GT & score (f1@1, f1@out, f1@3, category_f1, merged_ndcg)
  │      ──► Reviewer.run() (3 programmatic checks: 新增/并入/修订/建立鉴别) + Organizer.run()
  │
  ├──► [v8 Set Evolution & Foundation] (src/tcmskill/sets/, src/tcmskill/foundation/)
  │      CaseLibrary + Categories (30 efficacy classes) + Knowledge/FormulaKG tool queries
  │      ──► Agent (_draft ──► tool lookup ──► _final ──► _alt K-1 alternatives)
  │      ──► Paired A/B drop-one sampling ──► Reveal GT ──► Curator (skills/<doc>/v<n>.md) + Ledger stop-loss
  │
  ├──► [v7 Knowledge Evolution] (src/tcmskill/knowledge*.py)
  │      KnowledgeBase + KnowledgeRetriever (4 evidence views) ──► SkillRouter (label-blind quote check)
  │      ──► KnowledgePolicy + Exploration/Practice trials ──► KnowledgeJudge (F1 + knowledge tiebreak)
  │      ──► SkillLibraries (hypothesis H* ──► pending ──► held-out gate/confirm ──► formal R*)
  │
  └──► [v1–v5 Core & Decision Layers] (src/tcmskill/{methods,offline,decision,learned,skillbook}.py)
         SeenStore + SkillRetriever ──► Prescriber ──► CreditAssigner/Reflector/Inducer/Verifier/Governor
         Post-hoc fusion: PrecedentIndex + KNNVoter + HistGradientBoosting/LogisticRegression (select_topk)
```

### Key Architectural Invariants
1. **Protocol Hashing & Legacy File Immutability**:
   - `src/tcmskill/knowledge_evolution.py` hashes 13 top-level files (`knowledge*.py`, `skillbook.py`, `textindex.py`, `herbs.py`, `llm.py`, `mock.py`) plus `configs/default.yaml` into `protocol.json`.
   - **NEVER edit `configs/default.yaml` or `src/tcmskill/mock.py` when adding options or mock handlers for v8/v9 or new subsystems**, or existing `knowledge-evolution-v7` runs will refuse to resume/evaluate (`ValueError: implementation changed since training`). Put new configs in separate YAML files (e.g., `configs/skilllib.yaml`) or module `DEFAULTS`, and attach mock handlers dynamically onto `MockLLM` at runtime (see `src/tcmskill/skilllib/mockllm.py:install()`).
2. **Pre-Reveal Disk Persistence (Zero Gold Leakage)**:
   - All streaming runners (`run_skill_library.py`, `evolve_sets.py`, `evolve_knowledge.py`, `run_method.py`) **must flush plans and candidate prescriptions to disk before reading `case.herbs`**.
   - Only revealed `train` cases may enter retrieval indices (`if case.split != "train": raise ValueError(...)`). Retrieval always excludes the current case ID (`{case.cid}`).
3. **External KG Whitelist**:
   - `src/tcmskill/skilllib/kg.py` (`KG`) and `src/tcmskill/sets/resources.py` (`FormulaKG`) enforce a strict filename whitelist (`entitymapping.txt`, `relationmapping.txt`, `kg_final_two_hop.txt`) and raise `ValueError` if co-occurrence or split files (`symPair-5.txt`, `herbPair-40.txt`, `train.txt`, `test.txt`, `kg_final_one_hop.txt`) are present or requested.

---

## Key Directories

- `src/tcmskill/`: Main package root (v1–v7 modules and shared infrastructure).
  - `src/tcmskill/skilllib/`: v9.3 disease-block skill card library (`blocks.py`, `card.py`, `kg.py`, `reader.py`, `rollout.py`, `scoring.py`, `review.py`, `organize.py`, `stream.py`, `prompts.py`, `mockllm.py`).
  - `src/tcmskill/sets/`: v8 multi-prescription set evolution (`principle.py`, `resources.py`, `agent.py`, `curator.py`, `ledger.py`, `stream.py`, `baselines_sets.py`).
  - `src/tcmskill/foundation/`: v8 citation-free foundation policy, candidate herb tables, and signal-vs-noise diagnostics (`retrieval.py`, `policy.py`, `judge.py`, `signal.py`, `strategies.py`).
- `configs/`: YAML configurations (`default.yaml`, `skilllib.yaml`, `blocks.yaml`, `methods.yaml`).
- `scripts/`: Direct CLI entry points (all import `scripts/_bootstrap.py` to inject `src/` into `sys.path` and `chdir` to repo root).
- `tests/`: Offline, deterministic `pytest` suite (`test_core.py`, `test_llm.py`, `test_output_protocol.py`, `test_knowledge*.py`, `test_foundation.py`, `test_sets.py`, `test_skilllib_*.py`).
- `kb/`: Checked-in domain lexicons (`herb_aliases.json`, `incompatibility.json`) and optional external KG (`kb/tcm_kg/`).
- `data/`: `data/raw/PTM` (cloned raw dataset), `data/processed/` (cleaned `cases.jsonl`, `splits.json`, `herb_info.json`), `data/blocks/` (disease-block split JSONs). Gitignored.
- `runs/`: Checkpoints, experiment outputs, and SQLite LLM caches (`runs/llm_cache*.sqlite`). Gitignored.
- `docs/`: Architecture and protocol specifications (`v9_skill_library.md`, `v8_set_evolution.md`, `foundation_v8.md`, `knowledge_exploration_v7.md`).

---

## Development Commands

### Install & Data Setup
```bash
python -m pip install -r requirements.txt
# Optional editable install (scripts and tests self-bootstrap sys.path):
python -m pip install -e ".[api,test]"

# Download raw PTM dataset and build data/processed/ (FMM + alias normalization):
bash scripts/download_ptm.sh
python scripts/prepare_data.py
```

### Test & Lint
```bash
# Run full test suite (strictly offline, uses MockLLM / MockTransport):
python -m pytest -q tests

# Run targeted test files:
python -m pytest -q tests/test_skilllib_units.py tests/test_skilllib_stream.py
python -m pytest -q tests/test_sets.py tests/test_foundation.py
python -m pytest -q tests/test_knowledge.py tests/test_knowledge_audit.py

# Lint with ruff:
ruff check src tests scripts
```

### Run Workflows (Mock Smoke Tests & Real Runs)
Always supply an explicit `--run_name` (or `--run` / `--out`) because default model names containing `/` (e.g., `workbuddy-ai/hy4flash-free`) otherwise create nested subdirectories under `runs/`.

```bash
# --- v9.3 Disease-Block Skill Library ---
python scripts/make_block.py --list
python scripts/make_block.py --block 咳喘 --out data/blocks/咳喘.json
python scripts/run_skill_library.py --llm mock --run_name sl_mock --set skilllib.n_stream=40
python scripts/run_skill_library.py --llm openai_compatible --run_name sl_kechuan --set skilllib.n_stream=200
python scripts/eval_skill_library.py --run_dir runs/sl_kechuan --split val
python scripts/export_skill_review.py --run_dir runs/sl_kechuan --n 60 --out review/sl_kechuan

# --- v8 Set Evolution & Foundation ---
python scripts/eval_foundation.py --out runs/foundation_mock --llm mock --n 20
python scripts/evolve_sets.py --run runs/sets_mock --llm mock --n_stream 64 --batch 16
python scripts/eval_sets.py --split val --n 500 --out runs/sets2_m1_val --set llm.workers=8

# --- v7 Knowledge Evolution ---
python scripts/evolve_knowledge.py inspect --cid tr00001 --out runs/inspect_tr00001
python scripts/evolve_knowledge.py train --llm mock --run_name ke_mock --max_steps 2
python scripts/evolve_knowledge.py diagnose --run_dir runs/ke_mock

# --- v1–v5 Methods, Baselines & Cross-Run Evaluation ---
python scripts/run_baselines.py --methods freq,knn,knn_kw --n_test 500
python scripts/run_method.py --method ours --llm mock --n_train 300 --n_test 100 --run_name ours_mock
python scripts/evaluate.py --split val --compare runs/run_a runs/run_b
```

---

## Code Conventions & Common Patterns

- **Typing & Imports**: Every module starts with `from __future__ import annotations` and uses Python 3.10+ union syntax (`str | None`, `list[dict]`). In `scripts/*.py`, `import _bootstrap  # noqa: F401` must precede `tcmskill` imports.
- **Data Models**: Standard library `@dataclass` with explicit `to_dict()` / `from_dict()` serialization methods (no Pydantic).
- **Configuration (`Cfg`)**: `src/tcmskill/config.py` defines `Cfg(dict)` supporting recursive dot access (`cfg.llm.model`) and path lookup (`cfg.get_path("a.b.c")`). Convert to plain dicts via `to_plain(cfg)` before JSON serialization. CLI overrides use `--set key.subkey=val` (parsed via `yaml.safe_load`).
- **Error Handling (Transport vs. Parse Failures)**:
  - **Transport/API failures** (`res.request_failed == True`, `LLMRequestError`, `LLMTransportError`, `FatalLLMError`) **must never be scored as `F1 = 0`**. Callers either retry failed batch items or roll back uncommitted window/case checkpoints so re-running the command resumes cleanly.
  - **Model output/schema errors** from a completed HTTP response (`invalid_json`, `empty_prescription`, `too_many_herbs`) record `ok=False` and score `0.0`.
  - Truncated responses (`finish_reason == "length"`) or `json_repair` outputs (`json_status == "repaired"`) are rejected when `accept_repaired_json: false` and retried with a conciseness hint in `DeepSeekLLM.chat_json`.
- **Concurrency & Caching**:
  - Parallel LLM calls use `llm.map(fn, items, desc=..., workers=...)` backed by `ThreadPoolExecutor` (preserving input order) and thread-locked `SQLiteCache` + `UsageTracker`.
  - Because `DeepSeekLLM._key()` hashes `(OUTPUT_PROTOCOL_VERSION, base_url, model, messages, max_tokens, temperature, ...)` without `meta`, generating multiple stochastic samples of the identical prompt requires separate `DeepSeekLLM` instances with distinct SQLite cache files (e.g., `runs/llm_cache_r1.sqlite`, `_r2`, `_r3` via `tcmskill.skilllib.stream.Samplers`).
- **State Management & Atomic Checkpointing**:
  - Always persist state via atomic temp-file write + `os.replace` (`utils.save_json`, `knowledge_evolution.atomic_json`).
  - `skilllib` rotates `library.json` to `library.prev.json` and records `lib_version` in `state.json` to roll back cleanly if an interruption occurs mid-case.

---

## Important Files

- `src/tcmskill/config.py`: `Cfg` container, `load_config`, `--set` dot-path override parser.
- `src/tcmskill/data.py`: `Case`, `Resources`, raw-to-processed PTM DP alignment (`align_ptm`), citation stripping (`clean_desc`).
- `src/tcmskill/herbs.py`: `fmm` tokenizer, `HerbLexicon` (canonical herb normalization & alias mapping), `HerbInfo` (30 efficacy categories), `IncompatibilityChecker` (十八反/十九畏).
- `src/tcmskill/llm.py`: `DeepSeekLLM`, `SQLiteCache`, `UsageTracker`, `parse_json_with_status`, `OUTPUT_PROTOCOL_VERSION = 2`.
- `src/tcmskill/mock.py`: `MockLLM` offline deterministic backend (`--llm mock`) and token estimator. *(Hash-locked by v7; extend via runtime monkey-patching in subpackages.)*
- `src/tcmskill/skilllib/stream.py`: v9.3 `StreamRunner` per-case prequential loop (`Reader` $\rightarrow$ `Rollout` $\rightarrow$ `reveal` $\rightarrow$ `Reviewer` $\rightarrow$ `Organizer`) and `evaluate_split`.
- `src/tcmskill/sets/stream.py`: v8 `StreamRunner` batch loop with paired A/B drop-one sampling, `Curator`, and `Ledger` stop-loss rollback.
- `src/tcmskill/knowledge_evolution.py`: v7 `KnowledgeEvolver`, `validate_config`, and SHA-256 `protocol.json` implementation lock.
- `configs/default.yaml` & `configs/skilllib.yaml`: Base configuration and v9 skill-library configuration overlay.

---

## Runtime/Tooling Preferences

- **Python Runtime**: Python `>=3.10` (developed and tested on CPython 3.11).
- **Package Manager**: `pip` with `requirements.txt` / `pyproject.toml` (`setuptools>=61` backend).
- **Core Dependencies**: `numpy>=1.24`, `scipy>=1.10`, `scikit-learn>=1.3`, `pyyaml>=6.0`, `matplotlib>=3.7`. Optional: `openai>=1.40` (falls back to `urllib.request` if absent), `json_repair>=0.25`, `pytest>=7`.
- **Environment Variables**: `DEEPSEEK_API_KEY` (read via `cfg.llm.api_key_env`; not needed when `--llm mock`). Default `openai_compatible` endpoint in `configs/default.yaml` targets local proxy `http://127.0.0.1:3425/v1`.
- **`.gitignore` Test Whitelist Constraint**: `.gitignore` ignores `tests/*` and explicitly whitelists tracked test files with `!tests/test_*.py` lines. **When creating a new test file in `tests/`, you must add `!tests/<filename>.py` to `.gitignore`**.

---

## Testing & QA

- **Framework**: `pytest` (`python -m pytest -q tests`). There is no `conftest.py`; each test file prepends `src/` to `sys.path`, and several `test_knowledge_*.py` / `test_skilllib_stream.py` modules import fixtures (`setup`, `write_kg`) directly from sibling test files in `tests/`.
- **Offline & Deterministic Requirement**: Tests must never make live network requests or depend on `DEEPSEEK_API_KEY`. Use:
  - `MockLLM` (`--llm mock` / `cfg.llm.provider = "mock"`) or `monkeypatch.setattr(llm, "_h_<task>", fn)` for pipeline tests.
  - `httpx.MockTransport` (`tests/test_llm.py`) or `ScriptedLLM(DeepSeekLLM)` (`tests/test_output_protocol.py`) for wire/protocol tests.
- **Dataset Gating**: Unit tests run without external data using synthetic `SimpleNamespace` objects or `tmp_path` fixtures. Integration/stream tests that require `data/processed/cases.jsonl` must guard with:
  ```python
  HAS_DATA = (ROOT / "data" / "processed" / "cases.jsonl").exists()
  needs_data = pytest.mark.skipif(not HAS_DATA, reason="run scripts/prepare_data.py first")
  ```
- **Mandatory QA Checks for New Evolution Loops**:
  1. **Gold-Label Blindness**: Verify via counterfactual mutation of `case.herbs` that pre-reveal plans and prompts are byte-for-byte invariant, and wrap `Case` (`GuardCase` / `NoGold`) to assert `.herbs` is only accessed after rollout artifacts exist on disk.
  2. **Split & Self-Retrieval Isolation**: Assert non-`train` splits raise `ValueError` if added to memory and current `case.cid` never appears in retrieved neighbors.
  3. **Crash & Resume Equivalence**: Verify that interrupting a stream run mid-way and resuming produces the exact same final state/library JSON as an uninterrupted run.
