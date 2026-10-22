"""The canonical E3 scientific-execution seed file.

Every path listed here participates in starting a preformal/formal run, building the
data, training the model, evaluating it, aggregating results, restoring checkpoints or
validating a gate. Per the integrity rule, all of them are scientific execution
dependencies: none may be excluded from the source-tree hash, and none may change after
the canonical revision is struck.

Adding a file here changes the canonical hash, which invalidates every freeze record
bound to the previous hash. That is the intended behaviour, not an inconvenience.
"""

from __future__ import annotations

#: Modules that define or run the science.
SCIENTIFIC_EXECUTION_FILES: tuple[str, ...] = (
    # ---- data access, splits, eligibility, provenance ----
    "src/config.py",
    "src/dataset.py",
    "src/splits.py",
    "src/inventory.py",
    "src/cities.py",
    "src/panel_validation.py",
    # ---- model and training ----
    "src/model.py",
    "src/train.py",
    # ---- evaluation, metrics, aggregation, statistics ----
    "src/evaluate.py",
    "src/metrics.py",
    "src/statistics.py",
    # ---- replay / buffer semantics ----
    "src/replay.py",
    # ---- run drivers: preformal, formal ----
    "scripts/run_preformal.py",
    "scripts/run_formal.py",
    # ---- gate validation and independent recomputation ----
    "scripts/validate_package.py",
    "scripts/recompute_formal.py",
    # ---- derived tables and figures from stored rows ----
    "scripts/make_figures.py",
    # ---- delivery readiness indexing ----
    "scripts/delivery_status.py",
    # ---- in-flight integrity audit ----
    "scripts/audit_run_in_flight.py",
    # ---- city-selection freeze (writes the recorded city hash) ----
    "scripts/freeze_city_selection.py",
)

#: Tools that produce freeze records but do not themselves execute the science. They are
#: hashed separately and reported, because a change to a freeze tool cannot alter a
#: training run but can alter what a freeze record claims.
FREEZE_TOOL_FILES: tuple[str, ...] = (
    "scripts/freeze_protocol.py",   # lives in the E4 extension; hashed from there
)

#: Provenance wrapper that binds a preformal run to a source revision at runtime.
PROVENANCE_WRAPPER_FILES: tuple[str, ...] = (
    "scripts/run_preformal_with_provenance.py",
)


def all_hashed_files() -> tuple[str, ...]:
    return tuple(sorted(set(SCIENTIFIC_EXECUTION_FILES)))
