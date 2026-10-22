"""Make every seed's probe matrix complete again, whatever a resumed run left behind.

Why this exists
---------------
``scripts/run_formal.py`` builds the probe matrix for a seed from ``probe_cells``, and it
appends to that list (line 936) only for cells the *current* attempt scored.  A cell whose
history/behaviour rows were loaded from an earlier attempt is skipped at line 888 with
``continue``, so it never reaches the append; the probe phase then sees fewer cells and --
line 959 -- **overwrites** ``probe_seed_<seed>.json`` with whatever it scored.  A seed
whose cells were all skipped therefore writes an empty file over a complete one.

That is how seed 81001 lost its 20 O1 cells on 2026-09-26 (the authorised recovery of that
gap lives in ``_recover_probe_o1_81001.py``), and it is how, on 2026-10-06, a second resume
after a CUDA crash wiped all four probe files that existed at the time
(``probe_seed_81001/81002/81003/81004.json`` -> 110 bytes, 0 rows).

What this does
--------------
For each requested seed it computes the cells the frozen protocol expects (every order of
that seed x every method x every checkpoint age, with the state hash taken from the unit
record), subtracts the cells already present in that seed's probe file, and scores only the
difference with the driver's own ``run_probe_matrix``.  Existing rows are never rewritten:
the merged file keeps them first and the script asserts they are unchanged.

Then it repairs everything that reads those rows, because a half-repaired tree fails the
closeout: ``scripts/recompute_formal.py`` compares its ``delta_P`` against the value in
``reports/formal_report.json`` at 1e-9.

1. ``probe_seed_<seed>.json``          rows merged, pre-recovery copies kept
2. ``probe_stats_seed_<seed>.json``    recomputed with the driver's ``probe_statistics``
3. ``reports/formal_report.json``      pooled ``probe_statistics`` + full ``probe_cells``
4. ``reports/probe_statistics.json``   the same pooled value
5. completion package                  rebuilt with ``write_completion_package``

It trains nothing, re-runs no collection, changes no protocol constant, and is idempotent:
with every matrix complete it reports "nothing to do" and exits 0.

Usage::

    python -X utf8 .probe/_recover_probe_matrices.py --check-only          # show the plan
    python -X utf8 .probe/_recover_probe_matrices.py                       # do the work
    python -X utf8 .probe/_recover_probe_matrices.py --seeds 81001         # one seed only
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(r"C:\Users\Sti\Desktop\E34")
PROJECT = ROOT / "continual_driving_extensions"
E4 = PROJECT / "extensions" / "e4_long_wm_v1"
OUT = E4 / "results" / "formal_matrix"
RESEARCH = ROOT / ".research"
RECOVERY = RESEARCH / "probe_matrix_recovery"
LOG = RESEARCH / "probe_matrix_recovery.log"
RECORD = RESEARCH / "probe_matrix_recovery.json"

DEFAULT_SEEDS = (81001, 81002, 81003, 81004, 81005)
# The probe rows for seed 81001's O2 and A20 orders, as they stood on 2026-09-28, were kept
# by the rehearsal of the earlier recovery.  They are real driver output, not synthetic, and
# are the only copy left after the 2026-10-06 wipe.
RESTORE = {
    81001: RESEARCH / "probe_backups" / "probe_seed_81001_20260928_real_400rows.json",
}
BACKUP = (
    "reports/formal_report.json",
    "reports/probe_statistics.json",
    "artifact_hashes.json",
    "completion_manifest.json",
    "run_attempt_index.json",
)


def say(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_driver():
    """Import the frozen driver so the probe runs on exactly its own code path."""
    path = E4 / "scripts" / "run_formal.py"
    spec = importlib.util.spec_from_file_location("_e4_run_formal", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_e4_run_formal"] = module
    spec.loader.exec_module(module)
    return module


def live_e4_processes() -> List[Dict[str, Any]]:
    path = ROOT / ".probe" / "formal_processes.py"
    spec = importlib.util.spec_from_file_location("_formal_processes_probe", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return [p for p in module.formal_processes() if p["experiment"] == "e4_long_wm_v1"]


def order_list(driver) -> List[str]:
    """The orders a seed's matrix covers: the driver's own orders plus the control."""
    base = [str(o) for o in getattr(driver, "ORDERS", ("O1", "O2"))]
    control = str(getattr(driver, "STATIONARY_ORDER", "A20"))
    return base + ([control] if control not in base else [])


def expected_cells(driver, out: Path, seed: int, order: str) -> List[Dict[str, Any]]:
    """Every cell the frozen protocol probes for this unit, with its recorded state hash."""
    unit = read_json(out / "units" / f"{order}_{seed}.json")
    if unit is None:
        return []
    tag = f"{order}_{seed}"
    hashes = unit.get("checkpoint_hashes") or {}
    cells: List[Dict[str, Any]] = []
    for method in driver.METHODS:
        for age in sorted(int(a) for a in (unit.get("checkpoint_ages") or [])):
            path = driver.checkpoint_path(out / "checkpoints", tag, age)
            if not path.exists():
                say(f"  seed {seed} {order}: checkpoint missing for age {age}; cell not expected")
                continue
            cells.append({
                "seed": int(seed), "order": str(order), "method": str(method), "age": int(age),
                "state_hash": str((hashes.get(str(age)) or {}).get(method, f"{method}-{age}")),
                "checkpoint": str(path),
            })
    return cells


def row_key(row: Dict[str, Any]) -> tuple:
    return (int(row["seed"]), str(row["order"]), str(row["method"]), int(row["age"]),
            str(row["probe"]), int(row["update_index"]))


def missing_cells(cells: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Cells with no rows at all in the file (a reused curve still counts as present)."""
    have = {(str(r["order"]), str(r["method"]), int(r["age"])) for r in rows}
    return [c for c in cells if (str(c["order"]), str(c["method"]), int(c["age"])) not in have]


def merge_rows(existing: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Append new rows, dropping any whose key already exists (keeps the file canonical)."""
    seen = {row_key(r) for r in existing}
    merged = list(existing)
    for row in new:
        key = row_key(row)
        if key in seen:
            continue
        seen.add(key)
        merged.append(row)
    return merged


def staging_path(staging_dir: Path, seed: int) -> Path:
    return staging_dir / f"seed_{seed}_rows.json"


def load_staging(staging_dir: Path, seed: int) -> Dict[str, Any]:
    return read_json(staging_path(staging_dir, seed)) or {"seed": seed, "rows": [],
                                                          "cells_done": []}


def save_staging(staging_dir: Path, seed: int, blob: Dict[str, Any]) -> None:
    """Write the staged rows atomically enough that a crash cannot truncate them."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    path = staging_path(staging_dir, seed)
    blob["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def cell_key_of(cell: Dict[str, Any]) -> str:
    return f"{cell['order']}|{cell['method']}|{int(cell['age'])}"


def batches(cells: List[Dict[str, Any]], size: int) -> List[List[Dict[str, Any]]]:
    """Group cells so a batch stays inside one (order, method) -- the 4 ages of one curve set.

    The probe's random draws are seeded per (seed, probe) inside the driver, so splitting the
    work across calls does not change any value; the only cost is that each call rebuilds the
    adapt stream and the panel (~100 s).
    """
    ordered = sorted(cells, key=lambda c: (str(c["order"]), str(c["method"]), int(c["age"])))
    out: List[List[Dict[str, Any]]] = []
    for start in range(0, len(ordered), size):
        out.append(ordered[start:start + size])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--score-only", action="store_true",
                    help="score the missing cells into the staging files and stop: the real probe "
                         "files, the statistics and the report are left untouched.  This is the "
                         "half that does not need reports/formal_report.json to exist, so the GPU "
                         "can be used while a question about the report is still open")
    ap.add_argument("--batch-cells", type=int, default=4,
                    help="score this many cells per run_probe_matrix call and persist the rows "
                         "after each batch, so a crash or a killed session loses at most one "
                         "batch (each call rebuilds the adapt/panel setup, ~100 s per call)")
    ap.add_argument("--staging-dir", default="",
                    help="where per-batch rows are persisted (default .research/"
                         "probe_recovery_staging); the rows are merged into the real probe files "
                         "at the end of this same run")
    ap.add_argument("--check-only", action="store_true",
                    help="print the plan and stop; no model is loaded")
    ap.add_argument("--no-restore", action="store_true",
                    help="do not restore seed 81001's backed-up O2/A20 rows")
    ap.add_argument("--wait-for-quiet-minutes", type=float, default=0.0,
                    help="wait this long for a live E4 worker to disappear before refusing")
    ap.add_argument("--rehearse-synthetic-rows", action="store_true",
                    help="no GPU: relabel a donor file's rows so the merge/rewrite/package path "
                         "can be rehearsed on a copied tree (refused on the live directory)")
    ap.add_argument("--rehearse-donor", default="")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if args.rehearse_synthetic_rows and out.resolve() == OUT.resolve():
        raise SystemExit("refusing to rehearse on the live formal output directory")

    seeds = [int(s) for s in str(args.seeds).replace(" ", "").split(",") if s]
    staging_dir = (Path(args.staging_dir) if args.staging_dir
                   else RESEARCH / "probe_recovery_staging")
    batch_cells = max(int(args.batch_cells), 1)
    driver = load_driver()
    defaults = driver.parse_args([])
    adapt = int(defaults.probe_adapt_transitions)
    panel_episodes = int(defaults.probe_episodes)
    probe_ids = [p.strip() for p in str(defaults.probe_ids).split(",") if p.strip()]
    ages = [int(a) for a in driver.PROBE_AGES]
    update_points = [int(u) for u in driver.PROBE_UPDATE_POINTS]
    if ages != [0, 4, 8, 12, 20] or update_points != [0, 50, 100, 250, 500]:
        raise SystemExit(f"probe grid drifted from the frozen constants: {ages} {update_points}")
    orders = order_list(driver)

    # ---- plan ---- #
    plan: Dict[int, Dict[str, Any]] = {}
    for seed in seeds:
        probe_path = out / f"probe_seed_{seed}.json"
        blob = read_json(probe_path) or {}
        rows = list(blob.get("rows", []))
        restore_rows: List[Dict[str, Any]] = []
        restore_src = RESTORE.get(seed)
        if restore_src is not None and not args.no_restore and restore_src.exists():
            donor = read_json(restore_src) or {}
            restore_rows = [r for r in donor.get("rows", []) if int(r["seed"]) == seed]
            rows = merge_rows(rows, restore_rows)
        cells: List[Dict[str, Any]] = []
        for order in orders:
            cells.extend(expected_cells(driver, out, seed, order))
        staged = load_staging(staging_dir, seed)
        staged_keys = {str(k) for k in staged.get("cells_done", [])}
        todo = [c for c in missing_cells(cells, rows) if cell_key_of(c) not in staged_keys]
        plan[seed] = {"probe_path": probe_path, "blob": blob, "rows": rows,
                      "restore_rows": restore_rows, "restore_src": restore_src,
                      "cells_expected": len(cells), "cells_missing": todo,
                      "staged": staged, "staged_rows": len(staged.get("rows", []))}
        say(f"seed {seed}: file rows={len(blob.get('rows', []))} "
            f"restore_rows={len(restore_rows)} staged_rows={len(staged.get('rows', []))} "
            f"expected_cells={len(cells)} missing_cells={len(todo)}")

    total_missing = sum(len(p["cells_missing"]) for p in plan.values())
    total_restore = sum(len(p["restore_rows"]) for p in plan.values())
    say(f"plan: {total_restore} rows to restore from backup, {total_missing} cells to score "
        f"across {len(seeds)} seed(s)")

    live = live_e4_processes()
    if args.check_only:
        say(f"check-only: live E4 workers={[p['pid'] for p in live]}")
        for seed, p in plan.items():
            for cell in p["cells_missing"]:
                say("  missing " + json.dumps({k: v for k, v in cell.items() if k != "checkpoint"},
                                              ensure_ascii=False))
        return 0

    if total_missing == 0 and total_restore == 0:
        say("every requested matrix is already complete; nothing to do")
        return 0

    if live and not args.rehearse_synthetic_rows:
        waited = 0.0
        limit = max(float(args.wait_for_quiet_minutes), 0.0) * 60.0
        while live and waited < limit:
            time.sleep(60)
            waited += 60
            live = live_e4_processes()
        if live:
            say(f"refusing: E4 worker(s) still alive {[p['pid'] for p in live]}; the probe must "
                f"not share the GPU with the formal matrix")
            return 3

    rehearsal = bool(args.rehearse_synthetic_rows)
    donor_rows: List[Dict[str, Any]] = []
    if rehearsal:
        donor_path = Path(args.rehearse_donor) if args.rehearse_donor else None
        if donor_path is None or not donor_path.exists():
            raise SystemExit("rehearsal needs --rehearse-donor with a file of real rows")
        donor_rows = list((read_json(donor_path) or {}).get("rows", []))
        say(f"REHEARSAL: no GPU; relabelling rows from {donor_path.name} "
            f"(live E4 workers={[p['pid'] for p in live]})")

    evidence_dir = (out / "_rehearsal_pre") if rehearsal else RECOVERY
    record_path = (out / "REHEARSAL_RECOVERY_RECORD.json") if rehearsal else RECORD
    evidence_dir.mkdir(parents=True, exist_ok=True)
    pre_hashes: Dict[str, str] = {}
    for seed in seeds:
        src = out / f"probe_seed_{seed}.json"
        if src.exists():
            shutil.copy2(src, evidence_dir / src.name)
            pre_hashes[src.name] = sha256_file(src)
    for rel in BACKUP:
        src = out / rel
        if src.exists():
            shutil.copy2(src, evidence_dir / Path(rel).name)
            pre_hashes[rel] = sha256_file(src)

    # ---- per seed: restore, score the difference, merge ---- #
    per_seed: Dict[str, Any] = {}
    for seed, p in plan.items():
        probe_path = p["probe_path"]
        blob = dict(p["blob"])
        rows_before = list(blob.get("rows", []))
        rows = merge_rows(rows_before, p["restore_rows"])
        todo = p["cells_missing"]
        new_rows: List[Dict[str, Any]] = []
        seconds = 0.0
        staged = p["staged"]
        if todo:
            todo_batches = batches(todo, batch_cells)
            say(f"seed {seed}: " + ("REHEARSAL synthesising" if rehearsal else "scoring")
                + f" {len(todo)} missing cells in {len(todo_batches)} batch(es) of <= "
                f"{batch_cells}; rows are persisted after each batch to "
                f"{staging_path(staging_dir, seed).name}")
            t0 = time.time()
            for index, batch in enumerate(todo_batches, start=1):
                if rehearsal:
                    # the same batching/staging/merge machinery, with the GPU step replaced by
                    # relabelled donor rows: a rehearsal that skipped this path would not be
                    # rehearsing the part that protects a 36 h run
                    batch_rows = [{**r, "seed": seed, "order": str(c["order"]),
                                   "cell_state_hash": str(c["state_hash"])}
                                  for c in batch for r in donor_rows
                                  if str(r["method"]) == str(c["method"])
                                  and int(r["age"]) == int(c["age"])]
                else:
                    result = driver.run_probe_matrix(seed, batch, out / "checkpoints",
                                                     args.device, adapt, panel_episodes,
                                                     probe_ids, ages, update_points)
                    batch_rows = list(result["rows"])
                new_rows.extend(batch_rows)
                staged["rows"] = merge_rows(list(staged.get("rows", [])), batch_rows)
                done = set(staged.get("cells_done", []))
                done.update(cell_key_of(c) for c in batch)
                staged["cells_done"] = sorted(done)
                staged["seed"] = seed
                save_staging(staging_dir, seed, staged)
                say(f"seed {seed}: batch {index}/{len(todo_batches)} done, "
                    f"{len(batch_rows)} rows ({len(done)} cells staged, "
                    f"{time.time() - t0:.0f}s elapsed)")
            seconds = time.time() - t0
            say(f"seed {seed}: {'rehearsal' if rehearsal else 'probe'} finished, "
                f"{len(new_rows)} rows in {seconds:.0f}s")
        # The staged rows are the durable copy and must be folded in whether or not this run
        # scored anything: with the score-only handoff every cell is already staged, `todo` is
        # empty, and a merge placed inside `if todo:` silently produced four empty probe files on
        # 2026-10-12 while the report still claimed 300 cells.
        staged_rows = list(staged.get("rows", []))
        new_rows = merge_rows(staged_rows, new_rows)
        rows = merge_rows(rows, new_rows)
        if staged_rows:
            say(f"seed {seed}: folded in {len(staged_rows)} staged rows "
                f"(file now {len(rows)} rows)")

        if args.score_only:
            # The cells are staged and durable; the real file, its statistics and the report are
            # deliberately left alone, because repairing them needs the report to exist and that
            # question is still open.
            per_seed[str(seed)] = {
                "rows_before": len(rows_before), "rows_restored": 0,
                "cells_scored": len(todo), "rows_scored": len(new_rows),
                "rows_staged": len(staged.get("rows", [])),
                "n_cells_staged": len(staged.get("cells_done", [])),
                "seconds": round(seconds, 1),
            }
            continue

        if not rows:
            say(f"seed {seed}: nothing to write")
            continue
        blob["rows"] = rows
        blob.setdefault("adapt_transitions", adapt)
        blob.setdefault("panel_episodes", panel_episodes)
        blob["n_cells"] = len({(r["order"], r["method"], r["age"]) for r in rows})
        blob["n_curves"] = len({(r["order"], r["method"], r["age"], r["probe"]) for r in rows})
        blob["recovery"] = {
            "artifact": f"seed {seed} probe-matrix recovery",
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "script": ".probe/_recover_probe_matrices.py",
            "reason": ("a resumed run rebuilds probe_cells from the cells it scored, then "
                       "overwrites probe_seed_<seed>.json; skipped cells vanish from the file"),
            "rows_restored_from_backup": len(p["restore_rows"]),
            "backup": (str(p["restore_src"]) if p["restore_rows"] and p["restore_src"] else None),
            "backup_sha256": (sha256_file(p["restore_src"])
                              if p["restore_rows"] and p["restore_src"] else None),
            "cells_scored_now": len(todo),
            "rows_scored_now": len(new_rows),
            "seconds": round(seconds, 1),
            "probe_ids": probe_ids, "probe_ages": ages, "probe_update_points": update_points,
            "adapt_transitions": adapt, "panel_episodes": panel_episodes,
            "originals_preserved": None,
        }
        originals_intact = rows[:len(rows_before)] == rows_before
        blob["recovery"]["originals_preserved"] = bool(originals_intact)
        driver.write_json(probe_path, blob)
        stats = driver.probe_statistics(rows, [seed], update_points)
        driver.write_json(out / f"probe_stats_seed_{seed}.json", stats)
        per_seed[str(seed)] = {
            "rows_before": len(rows_before), "rows_restored": len(p["restore_rows"]),
            "cells_scored": len(todo), "rows_scored": len(new_rows),
            "rows_after": len(rows), "n_cells": blob["n_cells"], "n_curves": blob["n_curves"],
            "originals_preserved": bool(originals_intact), "seconds": round(seconds, 1),
        }

    if args.score_only:
        record = {
            "artifact": "probe-matrix scoring record (staging only)",
            "not_a_result": True,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "script": ".probe/_recover_probe_matrices.py --score-only",
            "seeds": seeds,
            "per_seed": per_seed,
            "staging_dir": str(staging_dir),
            "note": ("cells were scored with the frozen driver's run_probe_matrix and persisted per "
                     "batch; the real probe files, probe statistics, reports/formal_report.json and "
                     "the completion package were NOT touched.  A later run without --score-only "
                     "merges these staged rows and repairs the report"),
        }
        record_path = staging_dir / "SCORING_RECORD.json"
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str),
                               encoding="utf-8")
        say(f"score-only complete: {total_missing} cells scored into {staging_dir}; real files and "
            f"the report untouched; record -> {record_path}")
        return 0

    # ---- completeness guard: the files must hold every cell the unit records promise ----
    # Added after 2026-10-12, when a merge bug left four probe files empty while the report
    # claimed 300 cells and both the recomputation and the validation still said PASS: those two
    # checks compare the report against the rows that exist, so they cannot notice rows that are
    # missing.  This guard can.
    incomplete: List[str] = []
    for seed in seeds:
        blob = read_json(out / f"probe_seed_{seed}.json") or {}
        rows_now = blob.get("rows", [])
        actual = len({(r["order"], r["method"], r["age"]) for r in rows_now})
        expected = int(plan[seed]["cells_expected"])
        if expected and actual < expected:
            incomplete.append(f"seed {seed}: {actual} cells in the file, {expected} expected "
                              f"from the unit records")
    if incomplete:
        say("INCOMPLETE MATRIX: " + "; ".join(incomplete))
        say("refusing to rewrite the report or the completion package from an incomplete matrix")
        return 7

    # ---- pooled statistics and the report ---- #
    all_rows: List[Dict[str, Any]] = []
    for f in sorted(out.glob("probe_seed_*.json")):
        if "stats" in f.name:
            continue
        all_rows.extend(list((read_json(f) or {}).get("rows", [])))
    report = read_json(out / "reports" / "formal_report.json")
    if report is None:
        raise SystemExit("no reports/formal_report.json; the driver has not finished")
    seeds_in_report = [int(s) for s in report.get("seeds", [])] or list(seeds)
    pooled = driver.probe_statistics(all_rows, seeds_in_report, update_points)

    # every cell of every seed, rebuilt from the unit records rather than from one attempt
    all_cells: List[Dict[str, Any]] = []
    seen_cells = set()
    for seed in seeds_in_report:
        for order in orders:
            for cell in expected_cells(driver, out, seed, order):
                key = (cell["seed"], cell["order"], cell["method"], cell["age"])
                if key in seen_cells:
                    continue
                seen_cells.add(key)
                all_cells.append(cell)
    cells_before = len(report.get("probe_cells") or [])
    report["probe_statistics"] = pooled
    report["probe_cells"] = all_cells
    report["recovery"] = {
        "artifact": "probe-matrix recovery",
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "script": ".probe/_recover_probe_matrices.py",
        "per_seed": per_seed,
        "pooled_rows": len(all_rows),
        "probe_cells_before": cells_before,
        "probe_cells_after": len(all_cells),
        "note": ("rows came from the frozen driver's run_probe_matrix over the existing "
                 "checkpoints; no training, no collection, no protocol constant touched"),
    }
    driver.write_json(out / "reports" / "formal_report.json", report)
    driver.write_json(out / "reports" / "probe_statistics.json", pooled)

    # ---- completion package ---- #
    units = [read_json(p) for p in sorted((out / "units").glob("*.json"))
             if not p.name.endswith(".FAILED.json")]
    history_rows = read_json(out / "history_eval.json") or []
    behavior_rows = read_json(out / "behavior_eval.json") or []
    manifest = driver.write_completion_package(out, report, [u for u in units if u],
                                               all_cells, history_rows, behavior_rows)

    record = {
        "artifact": "probe-matrix recovery record",
        "not_a_result": True,
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "script": ".probe/_recover_probe_matrices.py",
        "rehearsal": rehearsal,
        "seeds": seeds,
        "orders": orders,
        "per_seed": per_seed,
        "pooled_rows": len(all_rows),
        "probe_cells_after": len(all_cells),
        "pre_hashes": pre_hashes,
        "n_artifacts_in_rebuilt_manifest": (manifest or {}).get("n_artifacts"),
        "manifest_probe_cells": (manifest or {}).get("probe_cells"),
        "writing_authorized": False,
    }
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str),
                           encoding="utf-8")
    say(f"recovery complete: {total_restore} rows restored, {total_missing} cells scored; "
        f"record -> {record_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
