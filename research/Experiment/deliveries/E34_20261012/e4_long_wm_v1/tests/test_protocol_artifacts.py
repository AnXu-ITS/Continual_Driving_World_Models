"""协议产物与写作保护：登记表无 TBD、来源 hash 可追溯、写作权限关闭。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import src
from src import regimes
from src.planner import planner_registry

EXT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = EXT_ROOT / "protocol"
RESEARCH = EXT_ROOT / ".research"
MANIFESTS = EXT_ROOT / "data_manifests"


def test_writing_authorized_is_false():
    assert src.WRITING_AUTHORIZED is False
    assert regimes.formula_registry()["writing_authorized"] is False


def test_deliverable_tree_exists():
    required = [
        "src/__init__.py", "src/regimes.py", "src/sumo_env.py", "src/stream.py", "src/rssm.py",
        "src/hybrid_transition.py", "src/replay.py", "src/cbp_adapter.py", "src/probe_runner.py",
        "src/planner.py", "src/train.py", "src/evaluate.py",
        "scripts/develop.py", "scripts/run_probes.py",
        "protocol/regime_registry.json", "protocol/method_diff.md",
        ".research/STATE.json",
    ]
    for rel in required:
        assert (EXT_ROOT / rel).exists(), f"缺少 {rel}"
    # 数据 manifest 目录必须存在且带 schema 说明
    assert MANIFESTS.is_dir()
    assert (MANIFESTS / "MANIFEST_SCHEMA.json").exists()


def test_regime_registry_has_no_tbd_and_full_parameters():
    d = json.loads((PROTOCOL / "regime_registry.json").read_text(encoding="utf-8"))
    txt = json.dumps(d, ensure_ascii=False)
    for bad in ("TBD", "TODO", "待定", "PLACEHOLDER"):
        assert bad not in txt, f"登记表仍含未解析占位符 {bad}"
    assert d["status"].startswith("DEVELOPMENT")
    assert set(d["regimes"]) == set(regimes.ALL_REGIME_IDS)
    for rid, entry in d["regimes"].items():
        for key in ("yield_gain", "headway_gain", "headway_scale", "yield_zone_scale",
                    "trigger_gap_m", "max_accel", "max_decel", "notes", "derived"):
            assert key in entry, f"{rid} 缺少字段 {key}"
        assert entry["role"] in ("main_stream", "probe", "probe_dev")
    assert d["reference_baseline"]["files_sha256"]["src/env/regimes.py"] != "MISSING"
    flaw = d["documented_design_flaw_fixed"]
    assert "0.65" in flaw["revision_value_origin"]
    assert "-6.5" in flaw["revision"]
    ev_flaw = d["development_evidence"]["documented_design_flaw_reproduction"]
    assert ev_flaw["zone_scaling_is_stronger"] is True
    assert ev_flaw["implemented_C_is_later_not_stronger"] is True
    assert d["development_evidence"]["status"] != "NOT_RUN", "登记表必须带开发证据"


def test_registry_reference_hashes_match_reference_tree():
    """登记表记录的来源 hash 必须与只读参考树当前内容一致（可追溯）。"""
    d = json.loads((PROTOCOL / "regime_registry.json").read_text(encoding="utf-8"))
    live = regimes.reference_hashes()
    for rel, h in d["reference_baseline"]["files_sha256"].items():
        assert live[rel] == h, f"参考文件 {rel} 的 hash 与登记表不一致"


def test_state_file_records_development_and_no_frozen_protocol():
    d = json.loads((RESEARCH / "STATE.json").read_text(encoding="utf-8"))
    assert d["writing_authorized"] is False
    assert d["protocol_frozen"] is False
    assert d["formal_matrix_run"] is False
    assert d["state"] in ("DEVELOPMENT", "INITIALIZING", "PREFORMAL")
    assert "next_steps" in d and d["next_steps"]


def test_method_diff_covers_required_deviations():
    txt = (PROTOCOL / "method_diff.md").read_text(encoding="utf-8")
    for needle in ("zone", "toy", "AdamGnT", "start_point", "probe_adapt",
                   "posterior", "moment", "credit", "trigger"):
        assert needle.lower() in txt.lower(), f"method_diff.md 未覆盖 {needle}"


def test_planner_registry_declares_resolved_count_and_start_point():
    reg = planner_registry()
    assert reg["n_profiles_resolved_from_source"] == 20
    assert reg["handoff_claim_matches_source"] is True
    assert reg["cost_includes_start_point"] is True
    assert reg["switch"] == 6 and reg["horizon"] == 15
    assert len(reg["profiles"]) == 20


def test_dev_manifests_are_marked_development_only():
    for name in ("train.jsonl", "historical_eval.jsonl", "probe_adapt.jsonl",
                 "probe_eval.jsonl"):
        p = MANIFESTS / name
        assert p.exists(), f"缺少 {name}"
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert lines
        for ln in lines[:50]:
            row = json.loads(ln)
            assert row["scale"] == "DEVELOPMENT_ONLY"
    schema = json.loads((MANIFESTS / "MANIFEST_SCHEMA.json").read_text(encoding="utf-8"))
    assert schema["scale"] == "DEVELOPMENT_ONLY"
    assert "train_record_fields" in schema
