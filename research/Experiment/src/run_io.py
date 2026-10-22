"""Immutable run directories, strict JSON, provenance and episode role audit."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def clean(value):
    if is_dataclass(value):
        return clean(asdict(value))
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def dumps(value):
    return json.dumps(clean(value), ensure_ascii=False, allow_nan=False, sort_keys=True)


def digest(value):
    return hashlib.sha256(dumps(value).encode("utf-8")).hexdigest()


def derived_seed(seed, *keys):
    return int(digest([int(seed), *keys])[:8], 16) % (2**31 - 1)


def source_manifest(root):
    files = sorted(p for part in ("src", "scripts", "config/sumo")
                   for p in (root / part).rglob("*")
                   if p.is_file() and p.suffix in (".py", ".xml", ".sumocfg"))
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


class RunStore:
    def __init__(self, root, run_id, role, config, metrics):
        if not run_id or Path(run_id).name != run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_id):
            raise ValueError("run_id must be a simple alphanumeric/hyphen/underscore name")
        self.root = Path(root)
        self.path = self.root / "runs" / run_id
        self.path.mkdir(parents=True, exist_ok=False)
        self.run_id, self.role = run_id, role
        self.config_hash = digest(config)
        self._physical_roles = {}
        self._handles = {}
        self.write("protocol_resolved.json", {"role": role, "config": config,
                   "protocol_hash": self.config_hash, "metrics": metrics})
        sources = source_manifest(self.root)
        import zipfile
        with zipfile.ZipFile(self.path / "source_snapshot.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for relative, sha in sources.items():
                content = (self.root / relative).read_bytes()
                if hashlib.sha256(content).hexdigest() != sha:
                    raise RuntimeError("Source changed during provenance snapshot")
                archive.writestr(relative, content)
        self.write("provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                   "argv": sys.argv, "python": sys.version, "executable": sys.executable,
                   "platform": platform.platform(), "source_files": sources,
                   "source_hash": digest(sources)})

    def write(self, name, value):
        target = self.path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(clean(value), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")

    def record(self, table, row):
        row = clean({"run_id": self.run_id, "protocol_hash": self.config_hash,
                     "run_role": self.role, **row})
        if table == "episodes_manifest":
            physical = digest({"regime": row["regime"], "init": row["init"]})
            group = row.get("data_role", "unspecified")
            old = self._physical_roles.get(physical)
            if old is not None and old != group:
                raise ValueError(f"Episode collision across data roles: {old} / {group}")
            self._physical_roles[physical] = group
            row["physical_init_hash"] = physical
        if table not in self._handles:
            self._handles[table] = (self.path / f"{table}.jsonl").open("x", encoding="utf-8")
        self._handles[table].write(dumps(row) + "\n")
        self._handles[table].flush()

    def recorder(self, **context):
        return lambda table, row: self.record(table, {**context, **row})

    def close(self):
        for handle in self._handles.values():
            handle.close()
