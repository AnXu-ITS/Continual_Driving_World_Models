# Continual Driving World Models

[中文](README.md) · [Research status](EAAI/PROJECT_STATUS.md) · [Data availability](docs/DATA_AVAILABILITY.md)

Target venue: **Engineering Applications of Artificial Intelligence (EAAI)**. This is an engineering-oriented critical survey with bounded empirical diagnostics. Working title: *Continual Learning for World Models in Autonomous Driving: Deployment, Adaptation, and Post-update Verification*.

The organizing question is how to validate retained capability, decision utility, and deployment constraints after a driving world model is updated. The synthesis connects **update object, deployment location, retention target, and verification interface** across academic mechanisms, industrial systems, and controlled experiments.

| Resource | Contents |
|---|---|
| [Literature index](docs/LITERATURE_INDEX.md) / [portable CSV](catalog/literature.csv) | 171 registered items, 146 ledger records, 151 extracted texts; 170 PDFs retained locally. These are different denominators, not a systematic-review inclusion count. |
| [Evidence notes](research/evidence/README.md) | Original assessments and extraction provenance; no new full-text-review claim from migration. |
| [Industry synthesis](EAAI/industry/writing_corpus/SURVEY_ANALYSIS.md) | Deployment roles, algorithm mechanisms, retention questions and limitations. |
| [Claim index](catalog/claims.csv) / [JSONL](EAAI/industry/writing_corpus/claims.jsonl) | 93 traceable claims, 42 archived material records and 66 overlapping source/check records. |
| [Experiments](research/Experiment/README.md) | E1/E2 tables, E3/E4 delivered versions and audits, E5 v1 results and v2 stop evidence. |
| [HIL development](hil_v1/README.md) | Host simulation and single-target development; independent dual-target preformal integration remains incomplete. |
| [Archive](archive/README.md) | Byte-preserved pre-EAAI GitHub content with path mapping. |

E1/E2 retain their historical acceptance within a local controlled setting. E3 supports offline cross-city prediction with provenance/licensing gaps. **E4 v1 is NOT_ACCEPTED** because age0 is missing and checkpoints were saved early; E4 v2 remains an unexecuted design. E5 v1 uses 23 deployment seed bundles sharing one base model. **E5 v2 is NO_GO_FORMAL** after Gate B failure. HIL v1 is **PREFORMAL_INCOMPLETE**, not a completed formal dual-target study. See the [machine-readable status](catalog/research_status.json) for evidence paths.

```bash
python scripts/build_catalog.py --check
python scripts/verify_repository.py
python -m pip install -r requirements-validation.txt
python scripts/recompute_e12_summary.py
python tools/test_e4_acceptance_contract.py
python -m pytest hil_v1/tests/test_guard.py -q
```

These commands validate catalog consistency, retained file hashes, aggregate E1/E2 statistics and software contracts. They do not train models, replay all raw trajectories, access hardware or reproduce corporate systems. Large checkpoints, raw streams, original third-party PDFs and vendor software are not distributed in this Git checkout; availability and hashes are recorded in [assets.json](catalog/assets.json).

The release was organized on 2026-10-22. Industry evidence retains its 2026-10-16 verification date. Original materials remain in their source language. Repository visibility remains private; third-party materials retain their original rights and access conditions. There is no blanket license grant for the corpus or datasets.
