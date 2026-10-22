"""One long-lived job that finishes the pipeline: E3 tail -> closeout -> E4 -> closeout.

Why one process and not three
-----------------------------
A background job in this session is killed when the session is disturbed, and every
process inside that job dies with it.  That is how the E3 queue was lost at
2026-09-24 09:19 while eight of its ten units were already on disk, and how two
separate watcher jobs died minutes later.  The unit that survives is the unit that is
doing the long work, so the long work is put in one process here:

1. check that the E3 tree hashes to the frozen revision;
2. stream E3 progress samples into ``.research/e3_progress.jsonl`` while the run finishes;
3. run the E3 closeout sequence (recompute -> figures -> validate) -- it waits for
   ``run_formal.py`` to be gone *and* the report to exist, because recomputing over a
   half-written report would compare against a moving target;
4. require the closeout gate the instruction asks for: 10/10 unit records, a PASS in the
   source-identity record, and ``PACKAGE_VALIDATION_FORMAL.json`` on disk;
5. hand the E3 summary to the E4 side of the record and start the frozen E4 matrix;
6. wait for E4, recover the probe cells the resume patch skipped (authorised 2026-09-28),
   run its closeout, and stop.

Every step is idempotent and every step is recorded with its return code, so killing this
process and starting it again resumes rather than repeats.  It writes no prose, changes
no protocol constant, and rewrites no freeze record.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"C:\Users\Sti\Desktop\E34")
PROJECT = ROOT / "continual_driving_extensions"
PY = ROOT / "environments" / "e34-py312" / "Scripts" / "python.exe"
RESEARCH = ROOT / ".research"
PROBE = ROOT / ".probe"

E3 = PROJECT / "extensions" / "e3_av2_v1"
E4 = PROJECT / "extensions" / "e4_long_wm_v1"
E3_OUT = E3 / "results" / "formal_matrix"
E4_OUT = E4 / "results" / "formal_matrix"

LOG = RESEARCH / "pipeline_runner.log"
STATE = RESEARCH / "pipeline_runner_state.json"
PROGRESS = RESEARCH / "e3_progress.jsonl"

# The 2026-09-26 resume patch skipped O1_81001's already-scored cells, so seed 81001's probe
# matrix covered 40 cells instead of 60.  The user authorised recovering the missing 20 from
# the existing checkpoints on 2026-09-28.  It must run *before* the E4 closeout, because
# recompute_formal.py compares its delta_P against the value recorded in
# reports/formal_report.json (1e-9) and the recovery rewrites both sides of that comparison.
#
# 2026-10-06: the same driver behaviour wiped *every* probe file on the next resume (a skipped
# cell never reaches probe_cells, and the probe phase overwrites the file with what it scored),
# so the step now runs the generalised recovery, which rebuilds whichever seed's matrix is
# short -- including seed 81001's, whose O2/A20 rows are restored from the only surviving
# backup.  It is idempotent and reports "nothing to do" when every matrix is complete.
RECOVERY = PROBE / "_recover_probe_matrices.py"
RECOVERY_LEGACY = PROBE / "_recover_probe_o1_81001.py"
# The frozen tail of run_formal.py cannot produce a report: summarise_primary() tests
# r["per_mechanism"] inside a dict comprehension's `if` clause, where `r` is out of scope
# (Python 3 comprehension scoping), so the driver dies with NameError at the final statistics
# after ~75 h of correct work.  The finish step runs the driver's own main() with that one
# function replaced in memory, so every other line is the frozen code and the file on disk is
# untouched (source_tree_match stays true).
FINISH = PROBE / "_finish_e4_report.py"


def expected_source_hash() -> str:
    """The revision the freeze record binds, read rather than hard-coded.

    An earlier version of this file carried the hash as a constant. That makes the check
    fail after any legitimate recorded revision, which invites editing the constant --
    exactly the habit that turns an identity check into decoration. The freeze record is
    the authority; this reads it and refuses to guess.
    """
    record = json.loads((E3 / "protocol" / "PROTOCOL_FREEZE.json").read_text(encoding="utf-8"))
    return str(record["source_hash"]["source_tree_sha256"])


def say(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


MONITOR = _load("_progress_monitor", PROBE / "_run_progress_monitor.py")


def formal_processes(marker: str) -> List[Dict[str, Any]]:
    """Live formal workers for one experiment (same filter the monitor uses)."""
    import psutil

    out = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if "python" not in str(proc.info.get("name") or "").lower():
                continue
            cmdline = " ".join(proc.info.get("cmdline") or [])
        except Exception:  # noqa: BLE001
            continue
        if "run_formal.py" not in cmdline or "--device" not in cmdline:
            continue
        if marker not in cmdline:
            continue
        out.append({"pid": proc.pid, "cmdline": cmdline[:160]})
    return out


def last_driver_error() -> str:
    """The last error-looking line in the driver log, for the restart record.

    A crashed worker's only trace of *why* is in its log, and the interesting line is the
    exception, not the frame above it.  This reads the log tolerantly (it mixes encodings
    across attempts) and returns the last line that looks like an error.
    """
    path = E4_OUT / "run.log"
    if not path.exists():
        return "(no run.log)"
    try:
        raw = path.read_bytes()
    except Exception as exc:  # noqa: BLE001
        return f"(unreadable: {type(exc).__name__})"
    first, last = raw.find(b"\x00"), raw.rfind(b"\x00")
    if first < 0:
        text = raw.decode("utf-8", "replace")
    else:
        text = (raw[:first].decode("utf-8", "replace")
                + raw[first:last + 1].decode("utf-16-be", "replace")
                + raw[last + 1:].decode("utf-8", "replace"))
    marks = ("Error", "error:", "RuntimeError", "Traceback", "Exception", "Killed", "MemoryError")
    hits = [ln.strip() for ln in text.splitlines() if any(m in ln for m in marks)]
    return hits[-1][:300] if hits else "(no error line found)"


def sample_once(marker: str, out_dir: Path) -> Dict[str, Any]:
    procs = MONITOR.formal_processes(marker)
    line = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "marker": marker,
        "n_processes": len(procs),
        "samples": [MONITOR.sample(p) for p in procs],
        "work": MONITOR.work_counters(out_dir),
        "source": "pipeline_runner",
    }
    with PROGRESS.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    return line


def tree_hash() -> str:
    import hashlib

    sys.path.insert(0, str(PROJECT))
    from extensions.e3_av2_v1.protocol.canonical_source_files import all_hashed_files

    def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(chunk), b""):
                h.update(block)
        return h.hexdigest()

    h = hashlib.sha256()
    for rel in all_hashed_files():
        path = E3 / rel
        if not path.exists():
            return "MISSING:" + rel
        h.update(rel.encode("utf-8"))
        h.update(bytes.fromhex(sha256_file(path)))
    return h.hexdigest()


def run_step(label: str, script: Path, out_dir: Path, state: Dict[str, Any]) -> int:
    cmd = [str(PY), "-X", "utf8", str(script), "--out", str(out_dir)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(script.parent.parent), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    record = {"step": label, "returncode": proc.returncode,
              "seconds": round(time.time() - t0, 1),
              "stdout_tail": (proc.stdout or "")[-1200:],
              "stderr_tail": (proc.stderr or "")[-1200:],
              "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    state.setdefault("steps", []).append(record)
    write_state(state)
    say(f"{label}: rc={proc.returncode} in {record['seconds']}s")
    return proc.returncode


def write_state(state: Dict[str, Any]) -> None:
    state["updated_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    STATE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def wait_for_e3(state: Dict[str, Any], poll: int, interval: int) -> bool:
    report = E3_OUT / "reports" / "formal_report.json"
    last = 0.0
    while True:
        ute = sample_once("e3_av2_v1", E3_OUT)
        alive = formal_processes("e3_av2_v1")
        if report.exists() and not alive:
            say(f"E3 finished: report present, no live worker; "
                f"units={ute['work'].get('units_json')}")
            return True
        if time.time() - last > 1800:
            say(f"E3 running: pids={[p['pid'] for p in alive]} "
                f"units={ute['work'].get('units_json')}/10 report={report.exists()}")
            last = time.time()
        time.sleep(interval if alive else 60)


def aggregate_e3(state: Dict[str, Any]) -> int:
    """Build the E3 report from the finished units, under identity verification.

    A ten-unit matrix that finishes its units but dies before aggregation has no report,
    and re-running the driver's unit loop is what the resume defect broke: the second
    process skipped every unit it did not train and aggregated a subset. The wrapper is
    the same one the units ran under, so the source revision is checked at the start, at
    the end, and every minute in between; the run itself only re-assembles saved rows.
    """
    units = len(list((E3_OUT / "units").glob("*.json")))
    if (E3_OUT / "reports" / "formal_report.json").exists():
        say(f"E3 report already present; not re-aggregating ({units} unit records)")
        return 0
    if units != 10:
        say(f"refusing to aggregate: {units} unit records, expected 10")
        return 6
    cmd = [str(PY), "-u", str(E3 / "scripts" / "run_formal_with_identity.py"),
           "--out", str(E3_OUT), "--device", "cuda", "--poll-seconds", "60"]
    t0 = time.time()
    with (E3_OUT / "run.log").open("ab") as log:
        proc = subprocess.run(cmd, cwd=str(E3), stdout=log, stderr=subprocess.STDOUT)
    record = {"step": "e3:aggregate", "returncode": proc.returncode,
              "seconds": round(time.time() - t0, 1),
              "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    state.setdefault("steps", []).append(record)
    write_state(state)
    say(f"e3:aggregate rc={proc.returncode} in {record['seconds']}s")
    return proc.returncode


def closeout(key: str, root: Path, out_dir: Path, state: Dict[str, Any]) -> None:
    for label, script in (("recompute", root / "scripts" / "recompute_formal.py"),
                          ("figures", root / "scripts" / "make_figures.py"),
                          ("validate", root / "scripts" / "validate_package.py")):
        if not script.exists():
            say(f"{key} {label}: script missing ({script})")
            state.setdefault("steps", []).append(
                {"step": f"{key}:{label}", "returncode": None, "error": "script missing"})
            write_state(state)
            continue
        run_step(f"{key}:{label}", script, out_dir, state)


def e3_gate(state: Dict[str, Any]) -> Dict[str, Any]:
    units = sorted((E3_OUT / "units").glob("*.json"))
    identity = E3_OUT / "source_identity.json"
    package = E3_OUT / "PACKAGE_VALIDATION_FORMAL.json"
    recompute = E3_OUT / "reports" / "independent_recomputation.json"
    gate = {"units": len(units), "identity_present": identity.exists(),
            "package_present": package.exists(), "recompute_present": recompute.exists()}
    if identity.exists():
        try:
            gate["identity_verdict"] = json.loads(
                identity.read_text(encoding="utf-8")).get("verdict")
        except Exception as exc:  # noqa: BLE001
            gate["identity_error"] = f"{type(exc).__name__}: {exc}"
    if recompute.exists():
        try:
            payload = json.loads(recompute.read_text(encoding="utf-8"))
            gate["recompute_verdict"] = payload.get("verdict")
            gate["recompute_rows"] = (payload.get("source") or {}).get("n_rows")
            gate["recompute_matches_reported"] = all(
                (c.get("delta") is None or float(c["delta"]) < 1e-9)
                for c in (payload.get("checks") or {}).values()
                if isinstance(c, dict)
            )
        except Exception as exc:  # noqa: BLE001
            gate["recompute_error"] = f"{type(exc).__name__}: {exc}"
    gate["pass"] = bool(len(units) == 10 and gate.get("identity_verdict") == "PASS"
                        and package.exists()
                        and gate.get("recompute_verdict") == "PASS"
                        and gate.get("recompute_matches_reported") is True)
    state["e3_gate"] = gate
    write_state(state)
    say(f"E3 gate: {json.dumps(gate, ensure_ascii=False)}")
    return gate


def e3_summary() -> Dict[str, Any]:
    report = E3_OUT / "reports" / "formal_report.json"
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"readable": False, "error": f"{type(exc).__name__}: {exc}"}
    contrast = payload.get("primary_contrast") or {}
    return {
        "readable": True,
        "protocol_scale": payload.get("protocol_scale"),
        "units": [u.get("unit") for u in (payload.get("units") or [])],
        "primary_point": contrast.get("point"),
        "primary_ci": [(contrast.get("bootstrap") or {}).get("ci_low"),
                       (contrast.get("bootstrap") or {}).get("ci_high")],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="finish E3, then run E4, then stop")
    ap.add_argument("--poll-minutes", type=int, default=10)
    ap.add_argument("--max-e4-restarts", type=int, default=3,
                    help="how many times to resume E4 after a worker dies without producing a "
                         "report (a transient CUDA error is the case this covers)")
    ap.add_argument("--dry-run", action="store_true",
                    help="stop before launching E4 (used to verify the gate)")
    ap.add_argument("--skip-wait", action="store_true",
                    help="do not wait for E3; used to rehearse the closeout and gate "
                         "against whatever is already on disk")
    args = ap.parse_args(argv)

    state: Dict[str, Any] = {"artifact": "E3 -> E4 pipeline runner record",
                             "writing_authorized": False, "not_a_result": True}
    write_state(state)
    say("pipeline runner starting")

    live_hash = tree_hash()
    frozen_hash = expected_source_hash()
    state["tree_hash_at_start"] = live_hash
    state["frozen_source_hash"] = frozen_hash
    state["tree_hash_matches_frozen"] = live_hash == frozen_hash
    write_state(state)
    say(f"source tree hash at start: {live_hash[:16]} "
        f"(frozen {frozen_hash[:16]}, match={live_hash == frozen_hash})")
    if live_hash != frozen_hash:
        say("REFUSING: the tree does not hash to the revision the freeze record binds")
        return 3

    if args.skip_wait:
        say("skipping the wait for E3 (rehearsal)")
    else:
        wait_for_e3(state, poll=args.poll_minutes, interval=600)

    say("materialising the E3 report from the finished units")
    aggregate_e3(state)

    e3_package = E3_OUT / "PACKAGE_VALIDATION_FORMAL.json"
    if e3_package.exists() and (E3_OUT / "reports" / "independent_recomputation.json").exists() \
            and len(list((E3_OUT / "figures").glob("*.png"))) >= 3:
        # The closeout is already on disk. Re-running it costs a few minutes and, more
        # importantly, rewrites the package these records are about; there is nothing to
        # gain from redoing a validated step.
        say("E3 closeout artifacts are already present; not re-running the closeout")
    else:
        say("running the E3 closeout sequence")
        closeout("e3", E3, E3_OUT, state)
    gate = e3_gate(state)

    say(f"E3 summary: {json.dumps(e3_summary(), ensure_ascii=False)[:600]}")
    state["e3_summary"] = e3_summary()
    write_state(state)

    if not gate["pass"]:
        say("E3 gate did not pass; NOT starting E4")
        return 4
    if args.dry_run:
        say("dry run: gate passed, stopping before E4")
        return 0

    # A run already in flight must be *watched*, not refused. Refusing here exited the
    # runner with rc=2 while E4 was still training, which leaves nobody to run the E4
    # closeout when it ends -- the same "supervisor died, nothing advances the pipeline"
    # failure this runner exists to prevent.
    #
    # The worker can also die on its own: on 2026-10-06T04:09 the GPU raised
    # "CUDA error: unknown error" mid probe-matrix and the process exited.  A transient
    # device error is exactly the case an unattended pipeline must survive, so the worker
    # lifetime is now wrapped in a bounded retry: each retry resumes in place, and every
    # attempt is recorded with the last error line from the driver's log.
    report4 = E4_OUT / "reports" / "formal_report.json"
    max_attempts = max(int(args.max_e4_restarts), 1)
    attempt = 0
    units_done = len(list((E4_OUT / "units").glob("*.json")))
    try:
        rows_h = len(json.loads((E4_OUT / "history_eval.json").read_text(encoding="utf-8")))
        rows_b = len(json.loads((E4_OUT / "behavior_eval.json").read_text(encoding="utf-8")))
    except Exception:  # noqa: BLE001
        rows_h = rows_b = 0
    if report4.exists():
        # The matrix is already done and only the recovery + closeout are owed.  Without this
        # branch a runner restarted after E4 finished would fall into the "output directory is
        # not empty" refusal below and exit rc=2 with nobody left to close the run out -- the
        # exact hole that a session restart right after the last unit would fall through.
        say("E4 report is already present; skipping the run and going to recovery + closeout")
    elif units_done >= 15 and rows_h >= 300 and rows_b >= 300:
        # The matrix is complete but there is no report: the frozen tail cannot produce one
        # (summarise_primary's out-of-scope `r`).  Running the driver again would only reproduce
        # the same crash, so go straight to the finish step the user authorised on 2026-10-10.
        say(f"the matrix is complete ({units_done} units, {rows_h}/{rows_b} eval rows) but the "
            f"report is missing; running the finish step directly instead of resuming the driver")
        if not FINISH.exists():
            say(f"e4:finish-report: script missing ({FINISH}); stopping")
            return 6
        run_step("e4:finish-report", FINISH, E4_OUT, state)
        if not report4.exists():
            say("no report after the finish step; stopping for a human")
            return 6
    else:
        while True:
            attempt += 1
            live_e4 = formal_processes("e4_long_wm_v1")
            started_at = time.time()
            if live_e4:
                state["e4_adopted_pids"] = [p["pid"] for p in live_e4]
                write_state(state)
                say(f"E4 is already running (pids {[p['pid'] for p in live_e4]}); adopting it and "
                    f"waiting for it to finish instead of starting a second")
            else:
                # A session restart kills the worker and this runner together (2026-10-03 19:08
                # did exactly that, mid-panel of O1_81004).  The driver has explicit resume
                # support -- it skips a unit whose record exists, keeps that unit's
                # already-scored cells, and re-scores only the cells whose rows were never
                # flushed -- so an output directory holding an unfinished run must be *resumed*,
                # not refused.
                interrupted = (E4_OUT / "run.log").exists() and not report4.exists()
                if E4_OUT.exists() and any(E4_OUT.iterdir()) and not interrupted:
                    say(f"{E4_OUT} is not empty and no E4 process is alive; refusing to start a "
                        f"run into a used output directory")
                    return 2
                E4_OUT.mkdir(parents=True, exist_ok=True)
                if interrupted:
                    say("resuming the interrupted E4 run in place: the driver skips units whose "
                        "record exists and re-scores only cells whose rows were never written")
                    state["e4_resumed_interrupted_run"] = True
                    write_state(state)
                log = (E4_OUT / "run.log").open("ab")
                proc = subprocess.Popen(
                    [str(PY), "-u", str(E4 / "scripts" / "run_formal.py"),
                     "--device", "cuda", "--out", str(E4_OUT)],
                    stdout=log, stderr=subprocess.STDOUT, cwd=str(E4))
                state["e4_pid"] = proc.pid
                write_state(state)
                say(f"E4 started pid={proc.pid}" + (" (resume)" if interrupted else ""))

            while formal_processes("e4_long_wm_v1"):
                time.sleep(max(int(args.poll_minutes) * 60, 30))
            lifetime = time.time() - started_at
            say(f"E4 worker is gone (attempt {attempt}/{max_attempts}, "
                f"alive {lifetime / 3600:.2f} h)")

            if report4.exists():
                break
            last_error = last_driver_error()
            state.setdefault("e4_restarts", []).append(
                {"attempt": attempt, "alive_seconds": round(lifetime, 1),
                 "last_error": last_error, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            state["e4_reported"] = False
            write_state(state)
            say(f"E4 exited without a report; last driver error: {last_error}")
            if "summarise_primary" in last_error or "NameError" in last_error:
                # Re-running the driver cannot help: it will reach the same line and die again,
                # which is exactly what three automatic resumes did on 2026-10-09.  The finish
                # step below produces the report instead, with that one function corrected in
                # memory and everything else frozen.
                say("the driver is dying in its final statistics step (latent bug in the frozen "
                    "tail); leaving the retry loop so the finish step can write the report")
                break
            if attempt >= max_attempts:
                say(f"E4 has now died {attempt} time(s) without producing a report; stopping so a "
                    f"human can look at the machine instead of looping")
                return 5
            if lifetime < 180.0:
                say("the worker died within 3 minutes of starting; one more attempt, then stop")
                if attempt >= 2:
                    return 5
            time.sleep(60)

    report4 = E4_OUT / "reports" / "formal_report.json"
    if not report4.exists():
        say("running the finish step: the driver's own main() with one broken function replaced "
            "in memory, so the report, the summaries and the completion package are still written "
            "by the frozen code path")
        if FINISH.exists():
            run_step("e4:finish-report", FINISH, E4_OUT, state)
        else:
            say(f"e4:finish-report: script missing ({FINISH})")
        if not report4.exists():
            say("no report after the finish step; stopping for a human")
            return 6
    # Rebuild whichever probe matrix is short -- seed 81001's 20 skipped O1 cells (authorised
    # 2026-09-28) and any matrix a resumed run overwrote with an empty file (2026-10-06).  It is
    # idempotent, and it must precede the closeout, which is why it is a step here and not
    # something run by hand later.
    say("running the E4 probe-matrix recovery (rebuilds any seed whose matrix is short)")
    if RECOVERY.exists():
        run_step("e4:probe-recovery", RECOVERY, E4_OUT, state)
    elif RECOVERY_LEGACY.exists():
        say(f"generalised recovery missing; falling back to {RECOVERY_LEGACY.name}")
        run_step("e4:probe-recovery", RECOVERY_LEGACY, E4_OUT, state)
    else:
        say(f"e4:probe-recovery: script missing ({RECOVERY}); skipping")
        state.setdefault("steps", []).append(
            {"step": "e4:probe-recovery", "returncode": None, "error": "script missing"})
        write_state(state)
    say("running the E4 closeout sequence")
    closeout("e4", E4, E4_OUT, state)
    state["finished_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_state(state)
    say("pipeline runner finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
