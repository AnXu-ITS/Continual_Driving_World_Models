<p align="center">
  <img src="docs/cover.png" alt="Continual World Models for Autonomous Driving" width="100%">
</p>

<p align="center">
  <a href="#overview"><b>English</b></a> · <a href="README.md"><b>中文</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Target-IEEE%20T--IV-3b82f6" alt="Target: IEEE T-IV">
  <img src="https://img.shields.io/badge/Type-Narrative%20Survey-38bdf8" alt="Type: Narrative Survey">
  <img src="https://img.shields.io/badge/Status-Proposal%20%2B%20Evidence%20%2B%20Experiment-f59e0b" alt="Status">
  <img src="https://img.shields.io/badge/Repo-Private-ef4444" alt="Private repo">
</p>

# Continual Learning for World Models in Autonomous Driving (Research Project)

> **Continual Learning for World Models in Autonomous Driving: A Narrative Survey**
> Target venue: **IEEE Transactions on Vehicular Technology (TVT)** · Article type: **single narrative survey**

This project is organized around one core question: **when driving conditions and the behavior of the driving system keep changing, how should an autonomous-driving world model update its predictive knowledge, retain the knowledge that is still valid, and provide evidence that its decisions remain usable after the update?**

It is **not** a survey of continual world models across all domains, and it does not require delivering a new algorithm. Instead, it takes autonomous driving as the primary subject, treats continual learning as the analytical lens running through the whole paper, and selectively imports transferable world-model designs from other fields.

---

## Overview

World models give autonomous driving a unified predictive interface for scene forecasting, planning, policy learning, and simulation. Once deployed, however, they face mismatch caused by new environments, new policies, vehicle-dynamics drift, and changes in interaction behavior. This project studies how to localize those changes, which part of the world model should be updated, which existing capabilities should be retained, and how the update affects driving decisions and simulation trustworthiness.

The paper follows a driving-problem chain:

> **What mismatch do new environments/policies introduce → which part of the world model should be updated → which existing capabilities should still be retained → how does the update affect driving decisions and simulation credibility → how to validate the change under resource constraints.**

### Research questions (RQ1–RQ4)

| ID | Question | What it answers |
|---|---|---|
| RQ1 | What changes in driving require the model to learn? | Observation change, vehicle-dynamics change, interaction-behavior change, goal change, and distribution shift induced by policy updates |
| RQ2 | Which predictive knowledge should be updated and retained? | Parameters, representations, dynamic modules, memory, temporal abstraction, and the model–policy interface |
| RQ3 | Which cross-domain mechanisms are worth transferring? | Transferable modules, driving interfaces, conflicting assumptions, and validation conditions |
| RQ4 | What evidence shows an update actually helps? | New-domain adaptation, retention in prior scenarios, closed-loop driving, independent evaluation, and cumulative resource cost |

### Intended contributions (C1–C3)

- **C1 — Driving-problem-oriented conceptual synthesis**: distinguishes inference, one-shot adaptation, continual learning, and policy learning.
- **C2 — Transfer-conditioned design synthesis**: describes transferable predictive units, driving interfaces, failing assumptions, and evidence gaps rather than merely listing cross-domain methods.
- **C3 — Time-indexed evidence and evaluation synthesis**: links new-domain adaptation, still-relevant historical knowledge, closed-loop results, simulator versions, and cumulative resource cost.

---

## Repository layout

```
.
├── README.md                                     # Chinese README (default GitHub landing page)
├── README.en.md                                  # English README (this file)
├── docs/
│   └── cover.png                                 # Project cover image
├── TIV_Continual_Driving_World_Models_Narrative_Proposal.md   # Main proposal (v2.0)
├── TIV_Evidence_Synthesis_and_Driving_Experiment_Plan.md      # Evidence synthesis + experiment design
├── Selected_Papers_Survey_v2.xlsx                # Selected study units
│
├── evidence/                                     # Literature evidence corpus (134 study units)
│   ├── _INDEX.md                                 #   master index
│   ├── _SCHEMA.md                                #   record spec + grading rubric
│   ├── _LEDGER_CORRECTIONS.md                    #   coding corrections
│   ├── evidence_ledger.csv                       #   filterable ledger
│   ├── independent_evaluation_recoding.csv       #   independent-evaluation recoding
│   ├── _worklist_ab.json / _worklist_cd.json     #   worklists
│   ├── _md/                                      #   per-paper source-text representations
│   └── A01.md … D08.md                           #   per-paper close-reading notes
│
├── Experiment/                                   # Controlled case study (toy + SUMO)
│   ├── README.md                                 #   quick start
│   ├── EXPERIMENT_PLAN.md                        #   experiment design
│   ├── requirements.txt                          #   Python dependencies
│   ├── config/                                   #   parameters + SUMO scenario files
│   ├── src/                                      #   env / model / training / eval / pipeline
│   ├── scripts/                                  #   run & plot scripts
│   ├── tests/                                    #   smoke tests
│   ├── results/                                  #   result JSON + paper figures
│   ├── development_v0/ · development_v1/         #   archived development snapshots
│   └── *.md                                      #   audit / repair / readiness reports
│
├── process/                                      # Evidence-building & coverage-audit scripts
│   ├── *.py                                      #   build_*_index / prep_* / fix_* / merge_*
│   ├── TIV_WM_Literature_Coverage_Audit.md/.xlsx #   literature coverage audit
│   ├── Selected_Papers_Survey.xlsx               #   earlier selection table
│   ├── To_Download_List.md                       #   download list
│   └── _*.json                                   #   intermediate artifacts
│
└── Survey_paper/                                 # Manuscript directory (reserved, empty)
```

> **Note on README files:** `README.md` is the Chinese version (the default GitHub landing page); `README.en.md` is this English version. The two link to each other at the top.

---

## Key documents

| Document | Contents |
|---|---|
| [`TIV_Continual_Driving_World_Models_Narrative_Proposal.md`](TIV_Continual_Driving_World_Models_Narrative_Proposal.md) | Main proposal: positioning, scope boundaries, narrative thread, review method, eight-chapter structure, and verified seed sources |
| [`TIV_Evidence_Synthesis_and_Driving_Experiment_Plan.md`](TIV_Evidence_Synthesis_and_Driving_Experiment_Plan.md) | Evidence-synthesis conclusions, coding revisions, article thread, and single-experiment design |
| [`Experiment/EXPERIMENT_PLAN.md`](Experiment/EXPERIMENT_PLAN.md) | Full controlled-case design (scenario, four-arm comparison, evaluation, discipline) |
| [`Experiment/README.md`](Experiment/README.md) | Experiment quick start, layout, and status |

---

## Evidence corpus (`evidence/`)

The corpus organizes 134 study units into four inclusion groups and records close-reading evidence per paper using a unified template, with a filterable `evidence_ledger.csv`.

| Group | Meaning | Typical use |
|---|---|---|
| **A** | Direct driving evidence: adaptation / forgetting / retention / continual update / related failure of driving WMs | Establish the main facts and disputes |
| **B** | Driving technical foundations: not validated for continual learning, but whose representation / physics decomposition / action interface / evaluation directly affects continual adaptation | Explain update targets and transferable interfaces |
| **C** | Cross-domain transferable designs: concrete predictive mechanisms that can answer a specific driving question | Compare candidate mechanisms and transfer barriers |
| **D** | Necessary background & adjacent evidence: continual-learning foundations, continual driving perception, neighboring surveys, evaluation protocols | Definitions, scope comparison, evaluation borrowing |

Each note records `knowledge_changed` (what is updated) and `persistence_or_reset` (persistent across stages vs. reset per episode), to strictly separate **inference, one-shot adaptation, continual learning, and policy learning**. See [`evidence/_SCHEMA.md`](evidence/_SCHEMA.md) for the spec.

---

## Controlled experiment (`Experiment/`)

The experiment is the survey's **optional lightweight case study** (G2 check in proposal §12.2), not a standalone method paper. It answers one specific question:

> After a single action-conditioned driving world model is updated sequentially, does lower prediction loss on a prior scenario also correspond to more correct lane-merging decisions?

- **Scenario**: reactive on-ramp merging (SUMO + TraCI production implementation; `toy_env` dependency-free development implementation).
- **Changed mechanism**: only the main-road vehicles' yield / no-yield response to the ego's merge intent (scenarios A/B), with main order `A→B→A`.
- **Four-arm comparison**: `Frozen` / `Sequential` / `Recent-FIFO` / `Reservoir-Replay`.
- **World model**: lightweight action-conditioned GRU+MLP probabilistic dynamics model with a kinematic prior.
- **Evaluation**: version × scenario audit matrix (prediction `E` and decision `S` measured separately) and a candidate-ranking diagnostic.

```bash
cd Experiment
pip install -r requirements.txt            # numpy / torch / pyyaml (install SUMO 1.18+ for SUMO scenarios)
python scripts/check_reproducibility.py    # reproducibility gate
python scripts/run_identifiability.py      # identifiability pre-gate
python scripts/run_pipeline.py             # full pipeline
python scripts/run_full_experiment.py --seeds 3 --orders ABA,BAB   # multi-seed × multi-order (toy)
python scripts/make_figures.py --env toy   # generate paper figures from results/
python -m pytest tests/ -q                 # smoke tests
```

---

## Current status

- ✅ **Research proposal** (v2.0) — scope, thread, method, structure, and seed sources verified.
- ✅ **Evidence corpus** — close-reading notes, ledger, and index for 134 study units (coding revisions ongoing).
- ✅ **Controlled experiment** — design + runnable skeleton + toy/SUMO demo-scale main comparison (figures produced).
- ⏳ **Manuscript** — not yet started (`Survey_paper/` reserved).

> This is a **research proposal and working draft**, not a finished survey. Labels such as "not yet verified", "researchable", or "to be validated" must be resolved through full-text checks before formal writing; the final literature-search cutoff date must be updated before submission.

## Scholarly-integrity conventions

- One-shot adaptation ≠ long-term retention; policy updates ≠ world-model updates; non-driving success ≠ driving validation; scaled/model vehicles ≠ road vehicles; prediction accuracy ≠ system safety.
- Evidence grades S/A/B/C/D serve only as workflow priority, not as a capability ranking in the paper.

---

*Repository for a private research project. 本仓库为私有研究仓库。*
