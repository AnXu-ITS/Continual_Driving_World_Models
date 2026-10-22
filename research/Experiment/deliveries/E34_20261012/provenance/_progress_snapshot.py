"""Read-only progress snapshot for the E3/E4 formal matrices.

This is an *accounting* tool: it never writes into an experiment tree, never
touches a freeze record, and never modifies a result.  It is meant to be run on
a schedule (the user asked for a progress report every 10 h) and by whoever
returns to this machine, so that a status statement is reproducible instead of
remembered.

What it reads
    * live formal processes (via ``formal_processes.py``'s filter, which does
      not count the probe itself),
    * the E4 formal output directory (unit records, evaluation rows, probe
      progress parsed out of the driver log),
    * the worker's CPU/read counters over a short window, which is the only
      honest way to tell "computing" from "wedged" during a multi-day run,
    * free disk space.

What it writes (accounting only)
    ``.research/progress_reports.jsonl``   one JSON line per snapshot
    ``.research/progress_reports/*.md``    the same snapshot, human readable
    ``.research/PROGRESS_REPORT_LATEST.md`` a copy of the newest snapshot

Usage::

    python -X utf8 .probe/_progress_snapshot.py [--delta-seconds 20] [--label free-text]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
E4 = ROOT / "continual_driving_extensions" / "extensions" / "e4_long_wm_v1"
E4_FORMAL = E4 / "results" / "formal_matrix"
E3 = ROOT / "continual_driving_extensions" / "extensions" / "e3_av2_v1"
RESEARCH = ROOT / ".research"
REPORT_DIR = RESEARCH / "progress_reports"

SEEDS = (81001, 81002, 81003, 81004, 81005)
ORDERS = ("O1", "O2", "A20")

PROBE_CELL = re.compile(r"\[probe\]\s+seed\s+(\d+)\s+(\S+)\s+(\S+)\s+age\s+(\d+)\s+done")
PROBE_HEAD = re.compile(r"\[probe\]\s+seed\s+(\d+):\s+(\d+)\s+cells\s+x\s+(\d+)\s+probes")


def _formal_processes() -> List[Dict[str, Any]]:
    """Reuse the checked filter instead of re-deriving it (see that module)."""
    path = Path(__file__).resolve().parent / "formal_processes.py"
    spec = importlib.util.spec_from_file_location("_formal_processes_probe", path)
    if spec is None or spec.loader is None:
        return []
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.formal_processes())


def _decode_driver_log(path: Path) -> List[str]:
    """The E4 log mixes encodings across attempts, and a plain decode hides progress.

    Observed regions so far: an initial UTF-8 attempt, then a UTF-16BE attempt (the
    encoding the 2026-09-26 resume produced), then -- after the 2026-10-03 session restart
    resumed the run -- a fresh UTF-8 header appended after the UTF-16BE block.  A single
    split therefore is not enough: the file is read as
    ``UTF-8 [up to the first NUL] + UTF-16BE [up to the last NUL] + UTF-8 [after it]``,
    which covers every arrangement seen and degrades to a plain UTF-8 read when there is
    no NUL at all.
    """
    if not path.exists():
        return []
    raw = path.read_bytes()
    first = raw.find(b"\x00")
    if first < 0:
        return [ln.rstrip() for ln in raw.decode("utf-8", "replace").splitlines() if ln.strip()]
    last = raw.rfind(b"\x00")
    lines: List[str] = []
    lines += raw[:first].decode("utf-8", "replace").splitlines()
    lines += raw[first:last + 1].decode("utf-16-be", "replace").splitlines()
    after = raw[last + 1:]
    if after.strip(b"\x00").strip():
        lines += after.decode("utf-8", "replace").splitlines()
    return [ln.rstrip() for ln in lines if ln.strip()]


def _gpu_and_foreign_workloads(e4_alive: bool = True) -> Dict[str, Any]:
    """Is E4 sharing the machine?  Read-only, and recorded because it changes the timings.

    On 2026-10-08 another project's formal CARLA suite started rendering on the same card and
    E4's closed-loop cells went from ~2 400 s to ~4 100 s.  A snapshot that does not show that
    would make the cost records uninterpretable later, so the GPU state and any heavy process
    from outside this workspace are captured every cycle.
    """
    out: Dict[str, Any] = {"gpu": {}, "foreign": [], "driver_cpu_share": None}
    try:
        import subprocess

        csv = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30).stdout.strip()
        if csv:
            name, util, used, total, temp, power = [p.strip() for p in csv.split(",")]
            out["gpu"] = {"name": name, "util_pct": float(util),
                          "mem_used_mib": float(used), "mem_total_mib": float(total),
                          "temp_c": float(temp), "power_w": float(power)}
    except Exception as exc:  # noqa: BLE001
        out["gpu"] = {"error": f"{type(exc).__name__}: {exc}"}

    try:
        import psutil

        workspace = str(ROOT).lower()
        for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
            try:
                cmdline = " ".join(proc.info.get("cmdline") or [])
                name = str(proc.info.get("name") or "")
            except Exception:  # noqa: BLE001
                continue
            if not cmdline:
                continue
            low = cmdline.lower()
            heavy = ("carla" in low or "ue4" in low or "shipping.exe" in low
                     or ("python" in name.lower() and workspace not in low))
            if not heavy:
                continue
            if "run_formal.py" in low and "e4_long_wm_v1" in low:
                continue  # the E4 driver itself
            out["foreign"].append({
                "pid": proc.pid, "name": name,
                "started": time.strftime("%m-%d %H:%M",
                                         time.localtime(proc.info["create_time"])),
                "cmdline": cmdline[:150],
            })
    except Exception as exc:  # noqa: BLE001
        out["foreign"].append({"error": f"{type(exc).__name__}: {exc}"})

    # Processes owned by another user or elevated cannot have their command line read, so the
    # list above can be empty while the card is clearly busy (that happened on 2026-10-09:
    # 97% and 9.4 GB with an empty list).  The permission-free signal is the unattributed load,
    # judged against what this run looks like on its own:
    #   E4 driver alive: 20-27% utilisation, 2 343-2 477 MiB
    #   E4 driver stopped: the card should be near idle, so anything substantial is somebody else
    gpu = out.get("gpu") or {}
    out["e4_driver_alive"] = bool(e4_alive)
    if "util_pct" in gpu:
        util = float(gpu["util_pct"])
        mem = float(gpu.get("mem_used_mib") or 0.0)
        util_limit = 60.0 if e4_alive else 15.0
        out["unattributed_gpu_load"] = bool(util >= util_limit and mem >= 4000.0)
        out["baseline_note"] = ("E4 driver alive: 20-27% utilisation, 2 343-2 477 MiB"
                                if e4_alive else
                                "no E4 driver is running, so the card should be near idle")
        out["judged_against"] = {"util_limit_pct": util_limit, "mem_limit_mib": 4000.0}
    else:
        out["unattributed_gpu_load"] = None
    return out


def _scoring_progress() -> Dict[str, Any]:
    """How far the staged probe-matrix scoring has got (it is not a 'formal process')."""
    staging = RESEARCH / "probe_recovery_staging"
    out: Dict[str, Any] = {"staging_dir": str(staging), "per_seed": {}, "cells_staged": 0,
                           "running": False}
    if not staging.exists():
        return out
    for path in sorted(staging.glob("seed_*_rows.json")):
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        seed = str(blob.get("seed", path.stem))
        out["per_seed"][seed] = {"cells_staged": len(blob.get("cells_done", [])),
                                 "rows_staged": len(blob.get("rows", [])),
                                 "updated_at": blob.get("updated_at")}
        out["cells_staged"] += len(blob.get("cells_done", []))
    try:
        import psutil

        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                cmdline = " ".join(proc.info.get("cmdline") or [])
            except Exception:  # noqa: BLE001
                continue
            if "_recover_probe_matrices.py" in cmdline and "score-only" in cmdline:
                out["running"] = True
                out["pid"] = proc.pid
                break
    except Exception:  # noqa: BLE001
        pass
    return out


def _json_rows(path: Path) -> List[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    return list(data) if isinstance(data, list) else []


def _pipeline_runner() -> Dict[str, Any]:
    """Is anyone still there to run the E4 closeout when the worker stops?

    The closeout is a separate process from the worker; a run that finishes with nobody
    left to close it out looks identical to a run that is still training unless this is
    checked explicitly.
    """
    try:
        import psutil
    except Exception:  # noqa: BLE001
        return {"error": "psutil unavailable"}
    pids = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if "python" not in str(proc.info.get("name") or "").lower():
                continue
            cmdline = " ".join(proc.info.get("cmdline") or [])
        except Exception:  # noqa: BLE001
            continue
        if "_pipeline_runner.py" in cmdline:
            pids.append({"pid": proc.pid, "cmdline": cmdline[:160]})
    state_path = RESEARCH / "pipeline_runner_state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        state = {}
    return {
        "pids": pids,
        "alive": bool(pids),
        "state_updated": state.get("updated_at_local"),
        "last_steps": [s.get("step") for s in (state.get("steps") or [])][-4:],
        "adopted_pids": state.get("e4_adopted_pids"),
    }


def _worker_delta(seconds: int) -> Dict[str, Any]:
    try:
        import psutil
    except Exception:  # noqa: BLE001
        return {"error": "psutil unavailable"}
    rows = []
    for row in _formal_processes():
        if row["experiment"] != "e4_long_wm_v1":
            continue
        try:
            proc = psutil.Process(row["pid"])
            with proc.oneshot():
                rows.append({
                    "pid": row["pid"],
                    "cpu_s": sum(proc.cpu_times()[:2]),
                    "read_bytes": proc.io_counters().read_bytes,
                    "rss_mb": round(proc.memory_info().rss / 1e6, 1),
                    "started": time.strftime("%m-%d %H:%M",
                                             time.localtime(proc.create_time())),
                })
        except Exception:  # noqa: BLE001
            continue
    if seconds > 0 and rows:
        time.sleep(seconds)
        for row in rows:
            try:
                proc = psutil.Process(row["pid"])
                with proc.oneshot():
                    row["cpu_delta_s"] = round(sum(proc.cpu_times()[:2]) - row["cpu_s"], 1)
                    row["read_delta_mb"] = round(
                        (proc.io_counters().read_bytes - row["read_bytes"]) / 1e6, 1)
            except Exception:  # noqa: BLE001
                pass
    # the venv launcher never does the work; keep both, flag the busy one
    for row in rows:
        row["busy"] = row.get("cpu_delta_s", 0.0) > 0.5 * max(seconds, 1)
    return {"window_seconds": seconds, "processes": rows}


def _e4_units() -> Dict[str, Any]:
    units_dir = E4_FORMAL / "units"
    done: List[str] = []
    failed: List[str] = []
    if units_dir.exists():
        for p in sorted(units_dir.glob("*.json")):
            (failed if p.name.endswith(".FAILED.json") else done).append(p.stem)
    ckpts: Dict[str, List[int]] = {}
    ck_root = E4_FORMAL / "checkpoints"
    if ck_root.exists():
        for d in sorted(ck_root.iterdir()):
            if d.is_dir():
                ckpts[d.name] = sorted(int(m.group(1)) for m in
                                       (re.match(r"age(\d+)\.pt", f.name) for f in d.iterdir())
                                       if m)
    return {
        "units_done": done,
        "units_failed": failed,
        "n_units_done": len(done),
        "n_units_planned": len(SEEDS) * len(ORDERS),
        "checkpoint_ages": ckpts,
    }


def _probe_progress(lines: List[str]) -> Dict[str, Any]:
    expected: Optional[int] = None
    per_seed_order: Dict[str, int] = {}
    seeds_seen: List[int] = []
    for ln in lines:
        head = PROBE_HEAD.search(ln)
        if head:
            sel = int(head.group(1))
            if sel not in seeds_seen:
                seeds_seen.append(sel)
            expected = int(head.group(2))
            continue
        cell = PROBE_CELL.search(ln)
        if cell:
            key = f"{cell.group(1)}/{cell.group(2)}"
            per_seed_order[key] = per_seed_order.get(key, 0) + 1
    total = sum(per_seed_order.values())
    # The log accumulates every attempt, so its "done" lines overcount once matrices are rebuilt.
    # When the files actually hold rows, they are the authority: count cells from them instead.
    file_cells: Dict[str, int] = {}
    file_rows = 0
    for path in sorted(E4_FORMAL.glob("probe_seed_*.json")):
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        rows = blob.get("rows", [])
        file_rows += len(rows)
        seed = str(blob.get("seed", path.stem.replace("probe_seed_", "")))
        cells_seen = {(str(r.get("order")), str(r.get("method")), int(r.get("age")))
                      for r in rows if str(r.get("probe")) == "P1"}
        for order, _method, _age in cells_seen:
            key = f"{seed}/{order}"
            file_cells[key] = file_cells.get(key, 0) + 1
    file_total = sum(file_cells.values())
    return {
        "cells_expected_for_last_seed": expected,
        "cells_done_current_seed": file_total or total,
        "cells_done_by_seed_order": file_cells or per_seed_order,
        "counted_from": "probe files" if file_total else "driver log",
        "probe_rows_in_files": file_rows,
        "seeds_started": seeds_seen,
        "seed_in_progress": seeds_seen[-1] if seeds_seen else None,
    }


def snapshot(label: str = "", delta_seconds: int = 20) -> Dict[str, Any]:
    now = time.time()
    log_path = E4_FORMAL / "run.log"
    lines = _decode_driver_log(log_path)
    hist = _json_rows(E4_FORMAL / "history_eval.json")
    beh = _json_rows(E4_FORMAL / "behavior_eval.json")
    disk = shutil.disk_usage(str(ROOT))
    out: Dict[str, Any] = {
        "artifact": "E3/E4 formal-matrix progress snapshot",
        "not_a_result": True,
        "writing_authorized": False,
        "label": label,
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
        "formal_processes": _formal_processes(),
        "pipeline_runner": _pipeline_runner(),
        "worker_activity": _worker_delta(int(delta_seconds)),
        "e4_units": _e4_units(),
        "e4_eval_rows": {
            "history_rows": len(hist),
            "behaviour_rows": len(beh),
            "history_seeds": sorted({int(r["seed"]) for r in hist}),
            "behaviour_seeds": sorted({int(r["seed"]) for r in beh}),
        },
        "e4_probe": _probe_progress(lines),
        "e4_log": {
            "path": str(log_path.relative_to(ROOT)) if log_path.exists() else None,
            "modified": (time.strftime("%Y-%m-%dT%H:%M:%S",
                                       time.localtime(log_path.stat().st_mtime))
                         if log_path.exists() else None),
            "seconds_since_modified": (round(now - log_path.stat().st_mtime, 1)
                                       if log_path.exists() else None),
            "last_lines": lines[-3:],
        },
        "e4_closeout_artifacts": {
            "formal_report": (E4_FORMAL / "reports" / "formal_report.json").exists(),
            "probe_seed_files": sorted(p.name for p in E4_FORMAL.glob("probe_seed_*.json")),
            "completion_package": (E4 / "results" / "formal_matrix"
                                   / "PACKAGE_VALIDATION_FORMAL.json").exists(),
        },
        "e3_closeout_artifacts": {
            "report": (E3 / "results" / "formal_matrix" / "reports"
                       / "formal_report.json").exists(),
            "package": (E3 / "results" / "formal_matrix"
                        / "PACKAGE_VALIDATION_FORMAL.json").exists(),
            "handoff": (E3 / "results" / "EXPERIMENT_HANDOFF_FORMAL.md").exists(),
        },
        "resource": {
            "disk_free_gb": round(disk.free / 1e9, 1),
            "disk_total_gb": round(disk.total / 1e9, 1),
        },
        "sharing": _gpu_and_foreign_workloads(
            e4_alive=any("e4_long_wm_v1" in str(p.get("experiment", ""))
                         for p in _formal_processes())),
        "scoring": _scoring_progress(),
        "host": os.environ.get("COMPUTERNAME", ""),
        "python": sys.version.split()[0],
    }
    return out


def render(snap: Dict[str, Any]) -> str:
    units = snap["e4_units"]
    probe = snap["e4_probe"]
    rows = snap["e4_eval_rows"]
    log = snap["e4_log"]
    act = snap["worker_activity"].get("processes", [])
    busy = [a for a in act if a.get("busy")]
    lines = [
        f"# 进度快照 {snap['at']}"
        + (f"（{snap['label']}）" if snap.get("label") else ""),
        "",
        "> 记账记录，不是结果；`writing_authorized = false`。本文件由 "
        "`.probe/_progress_snapshot.py` 生成（只读检查，不写任何实验产物）。",
        "",
        "## 1. 进程",
        "",
    ]
    if snap["formal_processes"]:
        for p in snap["formal_processes"]:
            lines.append(f"- pid {p['pid']} — {p['experiment']}")
    else:
        lines.append("- **没有任何正式进程在跑**（要么跑完了，要么停了需要处理）")
    if act:
        lines.append("")
        lines.append("| pid | 启动 | CPU 窗口内增量 | 读盘增量 | RSS | 判定 |")
        lines.append("|---|---|---|---|---|---|")
        for a in act:
            lines.append(
                f"| {a['pid']} | {a.get('started')} | {a.get('cpu_delta_s')} s / "
                f"{snap['worker_activity']['window_seconds']} s | "
                f"{a.get('read_delta_mb')} MB | {a.get('rss_mb')} MB | "
                f"{'在算' if a.get('busy') else '空闲（启动器/包装进程）'} |")
        lines.append("")
        lines.append(f"**在算的进程数：{len(busy)}**（CPU 增量 > 窗口一半者）。"
                     "空闲的那个是 venv 启动器，两个 pid 属于同一次运行，不是两个并行单元。")
    lines += [
        "",
        "## 2. E4 正式矩阵",
        "",
        f"- 收尾编排（pipeline runner）："
        + (f"**在跑** {[p['pid'] for p in snap['pipeline_runner']['pids']]}"
           if snap["pipeline_runner"].get("alive")
           else ("**没有进程**（收尾已完成："
                 + ", ".join(snap["pipeline_runner"].get("last_steps") or [])
                 + "）"
                 if (snap["pipeline_runner"].get("last_steps") or [])
                 else "**没有进程**（E4 跑完后没人收尾，需要重启它）"))
        + f"；state 更新于 {snap['pipeline_runner'].get('state_updated')}，"
        f"已完成步骤 {snap['pipeline_runner'].get('last_steps')}",
        f"- 训练完成单元：**{units['n_units_done']}/{units['n_units_planned']}**"
        + (f" — {', '.join(units['units_done'])}" if units["units_done"] else ""),
        f"- 失败单元：{units['units_failed'] or '无'}",
        f"- 检查点：{units['checkpoint_ages'] or '无'}",
        f"- 评估行：history {rows['history_rows']} 行（seed {rows['history_seeds']}）、"
        f"behaviour {rows['behaviour_rows']} 行（seed {rows['behaviour_seeds']}）",
        f"- 补跑评分（暂存）：**{snap.get('scoring', {}).get('cells_staged', 0)}/260** cell"
        + (f"（进程 pid {snap['scoring'].get('pid')} 在跑）"
           if snap.get("scoring", {}).get("running") else "（**没有在跑**）")
        + "；分 seed "
        + (json.dumps({k: v["cells_staged"] for k, v in
                       (snap.get("scoring", {}).get("per_seed") or {}).items()}, ensure_ascii=False)
           if snap.get("scoring", {}).get("per_seed") else "无"),
        f"- 探针矩阵：最近落盘的探针产物是 seed {probe['seed_in_progress']}"
        f"（不代表驱动正在跑这个 seed；单元记录与日志才是当前进度的依据），"
        f"完成 **{probe['cells_done_current_seed']}"
        + (f"/{probe['cells_expected_for_last_seed']}" if probe["cells_expected_for_last_seed"] else "")
        + "** cell；分序计数 "
        + (json.dumps(probe["cells_done_by_seed_order"], ensure_ascii=False)
           if probe["cells_done_by_seed_order"] else "无"),
        f"- 驱动日志：{log['modified']}（{log['seconds_since_modified']} s 前）",
        "```",
    ]
    lines += [ln.strip()[:160] for ln in log["last_lines"]]
    lines += [
        "```",
        "",
        "## 3. 收尾产物",
        "",
        f"- E3：report={snap['e3_closeout_artifacts']['report']}, "
        f"package={snap['e3_closeout_artifacts']['package']}, "
        f"handoff={snap['e3_closeout_artifacts']['handoff']}",
        f"- E4：report={snap['e4_closeout_artifacts']['formal_report']}, "
        f"probe_seed 文件={snap['e4_closeout_artifacts']['probe_seed_files'] or '无'}, "
        f"package={snap['e4_closeout_artifacts']['completion_package']}",
        f"- 磁盘：free {snap['resource']['disk_free_gb']} GB / "
        f"total {snap['resource']['disk_total_gb']} GB",
        "",
        "## 4. 机器是否被共享（决定计时数据能否与串行单元比较）",
        "",
    ]
    share = snap.get("sharing") or {}
    gpu = share.get("gpu") or {}
    if gpu and "util_pct" in gpu:
        lines.append(f"- GPU：{gpu['name']} 利用率 **{gpu['util_pct']}%**、显存 "
                     f"{gpu['mem_used_mib']:.0f}/{gpu['mem_total_mib']:.0f} MiB、"
                     f"{gpu['temp_c']:.0f} °C、{gpu['power_w']:.0f} W")
    else:
        lines.append(f"- GPU：读取失败 {gpu}")
    foreign = share.get("foreign") or []
    if foreign:
        lines.append(f"- **检测到 E4 之外的重负载进程 {len(foreign)} 个**（这些区间的时间数据不可与"
                     f"串行单元比较）：")
        for item in foreign[:6]:
            lines.append(f"  - pid {item.get('pid')} {item.get('name')}（{item.get('started')} 起）"
                         f"：`{(item.get('cmdline') or '')[:110]}`")
    if share.get("unattributed_gpu_load"):
        lines.append("- **显存/利用率无法归属给 E4** → 有另一个（可能提权的、命令行不可读的）进程在用显卡："
                     "**本区间的时间数据不可与串行单元比较**")
        judged = share.get("judged_against") or {}
        lines.append(f"  - 判据：利用率 ≥{judged.get('util_limit_pct', '?')}% 且显存 "
                     f"≥{judged.get('mem_limit_mib', '?')} MiB；对照基准 {share.get('baseline_note')}")
    elif not foreign:
        lines.append("- 未检测到 E4 之外的重负载进程，且显存/利用率与 E4 单独运行时一致："
                     "本区间的时间数据可与串行单元比较")
    lines += [""]
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--delta-seconds", type=int, default=20,
                    help="CPU/read observation window; 0 skips it")
    ap.add_argument("--label", default="", help="free-text label for this snapshot")
    ap.add_argument("--no-write", action="store_true",
                    help="print only; do not append to .research/")
    args = ap.parse_args(argv)

    snap = snapshot(label=args.label, delta_seconds=args.delta_seconds)
    text = render(snap)
    print(text)

    if not args.no_write:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        with (RESEARCH / "progress_reports.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap, ensure_ascii=False) + "\n")
        stamp = time.strftime("%Y-%m-%dT%H%M", time.localtime())
        (REPORT_DIR / f"{stamp}.md").write_text(text, encoding="utf-8")
        (RESEARCH / "PROGRESS_REPORT_LATEST.md").write_text(text, encoding="utf-8")
        print(f"[snapshot] appended to .research/progress_reports.jsonl and "
              f".research/progress_reports/{stamp}.md", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
