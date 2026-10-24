# Continual Learning for Driving World Models

[中文](README.md) · [Writing blueprint](ACME/WRITING_BLUEPRINT.md) · [Current status](ACME/PROJECT_STATUS.md)

A critical computational-methods review being prepared for **Archives of Computational Methods in Engineering (ACME)**. The article contains no original model, simulation, or hardware experiments.

The central question is how driving world models can acquire new experience, retain still-valid capabilities, and remain useful for driving decisions after updates. Autonomous driving defines the scope; robotics supplies transferable mechanisms; public OEM and algorithm-company evidence supplies deployment constraints.

- [Blueprint](ACME/WRITING_BLUEPRINT.md): capability dimensions, robotics-to-driving transfer, industry gaps, research agenda, and chapter plan.
- [Computational analyses](ACME/README.md): formalization, interfaces, resource conditions, validation, and uncertainty.
- [Literature catalog](docs/LITERATURE_INDEX.md): 191 records, 170 extracted texts, and 189 local PDFs. N08 uses HTML; C90 is excluded from core claims.
- [Evidence synthesis](research/reading_20261024/SYNTHESIS.md) and [methods](research/reading_20261024/METHODS.md): 46 targeted reviews, plus one ACME foundation source. Counts do not imply uniform full-text review.
- [Industry evidence](industry/README.md): 114 traceable claims with source-specific dates and limitations.
- [Cleanup record](docs/CLEANUP_20261024.md) and [historical experiments](archive/EXPERIMENT_HISTORY.md): retired from the current tree, preserved in local archives and immutable Git history.

The repository remains private. Third-party rights are unchanged. `EAAI/industry` and `EAAI/literature` are retained provenance paths, not the current venue. Run the six checks listed in the Chinese README; they require Python's standard library and do not execute experiments.
