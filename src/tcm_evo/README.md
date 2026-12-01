# KD-CSE

Implementation of `docs/design_contrastive_skill_evo.md` in a new, independent
`tcm_evo` package. It does not import `tcmskill` or modify legacy protocols.
This is a research pipeline, not a clinical prescribing system.

## Quick Start

Run commands from the repository root. Existing dependencies in `requirements.txt`
are sufficient; no API key or network is needed for the default mock backend.

```bash
python -m pytest -q tests/tcm_evo
python scripts/run_evo.py --run_name kd_cse_mock --llm mock --n_stream 120 \
  --set 'data.block_terms=[咳嗽,咳逆,咳血,喘,哮,肺痿,肺痈]' \
  --set data.n_train=120 --set data.n_val=30 --set data.n_test=50
python scripts/eval_evo.py --run_dir runs/kd_cse_mock --out runs/kd_cse_mock_test \
  --split test --blind_review 50
python scripts/export_paper.py --results runs/kd_cse_mock_test \
  --train_runs runs/kd_cse_mock --out reports/kd_cse_mock
```

`--n_stream` is a cumulative stopping point, not a new data split. Re-running the
same command resumes committed work. Omit it to finish the configured stream.
`data.n_train/n_val/n_test=0` means no size cap; `data.block_terms=[]` selects all
disease groups. `--prepare_only` writes a label-free split manifest without running
inference. `--set data.cases=null` reads raw PTM directly and creates new case IDs.

For live inference, explicitly use `--llm openai_compatible` and configure
`llm.base_url`, `llm.model`, and `llm.api_key_env`. Token and cost accounting persists
in SQLite. Cost estimates are zero until the two per-million-token prices are set.
No live training or paid inference is triggered by tests or by default commands.

## Knowledge Inputs

PTM knowledge is read only from the five whitelisted herb/symptom files,
`herb_category/*/*.txt`, and `symptom_category.txt`. Cooccurrence files are never read.
Optional external KG loading requires a **separate, clean directory** containing:

```text
entitymapping.txt
relationmapping.txt
kg_final_two_hop.txt
```

Set `kb.kg_dir` to that directory. Loading fails if it contains `train.txt`,
`test.txt`, `symPair-5.txt`, `herbPair-40.txt`, or `kg_final_one_hop.txt`.
The repository's current `kb/tcm_kg` contains these forbidden files, so the default
config leaves external KG disabled rather than silently accepting that directory.
For the full KG experiment, explicitly provide the sanitized directory. Without
KG paths, scoring falls back to herb/symptom evidence; without either source the
case's effective KB weight is zero. Source hashes are recorded in `protocol.json`.

## Protocol Decisions

- All splits are rebuilt by normalized `text_key`, not inherited from the old
  PTM train/test assignment. Groups are shuffled with a fixed seed, then assigned
  to train/val/test and capped. The same text never crosses a split. Compare
  methods using exactly the same split manifest.
- Original herb strings are FMM-tokenized after removing processing notes.
  Rows left with no canonical herbs or no symptom text are excluded and listed
  in `dataset_manifest.json` under `sources.excluded_cases`. There is no silent
  fallback to the old substring-derived labels or to herbs mentioned only in notes.
- Plans, all candidate prescriptions, prompts, and **label-blind output selection**
  are atomically persisted before the streaming runner first reads current gold.
  `F1@1` is never an oracle selection; `best_of_n` is explicitly an upper bound.
- Skill retrieval uses character TF-IDF cosine similarity plus syndrome/trigger
  matching. Differential/parallel neighbors receive the second competition slot
  before another unrelated high-ranking card. This is lexical semantic retrieval,
  not a pretrained embedding model. Slot limits remain fixed at `n_paths`.
- The S0 slot has neither skills, KB evidence, rules nor retrieved cases. Pure-Skill
  hides case RAG from every prediction prompt. Historical same-text references are
  read only after current prediction persistence and before adding the current case.
- Knowledge channel availability depends on the **case evidence**, not on whether
  a particular candidate scored zero. Unsupported candidates cannot turn off the
  KB penalty by having no matched herbs.
- Soft-F1 uses maximum-weight one-to-one matching: exact herb = 1, shared efficacy
  category = 0.5. Cat-F1 compares category sets. NDCG@5 uses decreasing graded
  relevance from original herb order; this is only a proxy for unannotated
  monarch/minister roles, not a claim of clinically verified rank labels.
- New contraindication pairs and invalid model outputs are always Type-S, before
  alternative/noise handling. A different forbidden pair is new even if the total
  conflict count matches the reference. Safety is a rule-violation metric only.
- Alternative-protected uses do not enter negative version statistics. Identity
  replacement is downgraded to a new card. Differential links require an observed
  trigger distinction. Slow consolidation requires at least two source case IDs
  and repeated good-pool support for each core herb. Merge rollback restores
  merged source-card statuses and removes links introduced by the failed merge.
- `state.json` is the only commit record and embeds the complete graph, revealed
  history, baseline memory, consolidation window, and metrics. `library.json` is a
  repairable projection. On interruption, uncommitted state is discarded and a
  matching persisted rollout is reused. Single-writer advisory locking prevents
  concurrent training writers (POSIX/macOS/Linux).
- Implementation, configuration, data and KB hashes are locked on resume. A changed
  protocol requires a new run directory. Use `--n_stream` rather than changing
  `data.n_train` when stopping and resuming one experiment.

## Evaluation And Baselines

`eval_evo.py` reads the graph from the committed checkpoint, does not update any
skill statistics/history, and rejects training IDs/texts. `test_unseen` contains the
whole test split under strict group isolation; rich/ambiguous subsets are additionally
reported. Held-out multi-reference scores use only references in the evaluated split,
after all its predictions have been persisted. Empty subsets are omitted numerically
and rendered as `--`, not zero.

For cross-model transfer, use a new `--out` and override only inference settings:

```bash
python scripts/eval_evo.py --run_dir runs/source_model --out runs/target_model_test \
  --llm openai_compatible --set llm.model=target-model
```

Training `--method` choices are `kd_cse`, `s0`, `case_rag`, `copy_top3`, `resample`,
`reflexion`, `expel`, and `naive_contrastive`. Reflexion/ExpeL/naive contrastive are
explicit **task-adapted controls**, not official reproductions: recent failure rules,
flat cross-case rules, and pure-F1 contrast rules respectively. They never build a
skill graph or use KB scoring for their updates. Resample uses prescription-medoid
self-consistency without gold labels; set `explorer.n_paths=3` for Resample-3.

The paper exporter produces main/stratified LaTeX tables, optional ablation tables,
paired bootstrap confidence intervals and centered two-sided p-values, diversity
plots, and learning curves from **actual frozen validation checkpoints**. Set
`evaluation.val_every=40` before training to collect those checkpoints. It does not
substitute training F1 for validation F1. Expert exports separate blinded card forms
from the private ID/version key. Mock tables are visibly marked `MOCK` and are not
research results. Full run artifacts retain individual review/rollback case studies.

## Ablations

Each ablation must start a new run with the same data settings and seed.

| Variant | Overrides |
| --- | --- |
| Hybrid | `explorer.use_case_rag=true` |
| Unstructured exploration | `explorer.structured=false` (keeps skill competition) |
| Gold-F1 only | `evaluator.kb_weight=0`, `evaluator.gold_weights=[1,0,0,0]` |
| No KB scoring | `evaluator.kb_weight=0` |
| No gold calibration | `evaluator.gold_calibration=false` |
| No noise bucket | `evaluator.noise_max_diff=0` (disables both noise rules) |
| No multi-reference shield | `evaluator.multiref_shield=false` |
| No links/identity guard | `evolver.differential_links=false` |
| No cross-case consolidation/rollback | `evolver.cross_case=false`, `evolver.rollback=false` |

Tests cover counterfactual prompt/artifact identity, reveal ordering, split/history
isolation, safety/bucket boundaries, strict JSON/caching, identity/alternative guards,
merge rollback, immutable evaluation, and byte-identical recovery at four transaction
boundaries and during transport failures in prediction, review and consolidation.
