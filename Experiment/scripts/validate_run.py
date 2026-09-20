"""Recompute aggregates from raw rows; do not trust summary JSON alone."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.audit_matrix import episode_equal_mean
from src.eval.stats import paired_mean_diff

def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)

def validate(path):
    result = json.loads((path / "experiment_results.json").read_text(encoding="utf-8"))
    predictive, closed = defaultdict(list), defaultdict(list)
    for name, groups in (("predictive_origins", predictive), ("closed_loop_episodes", closed)):
        for row in read_rows(path / f"{name}.jsonl"):
            key = (str(row["seed"]), row["order"], row["arm"], row["checkpoint"], row["eval_regime"])
            groups[key].append(row)
    checked = 0
    for seed, orders in result["seeds"].items():
        for order, experiment in orders.items():
            for arm, data in experiment["arms"].items():
                assert data["checkpoint_hashes"][0] == experiment["m0_hash"]
                if arm == "frozen":
                    assert len(set(data["checkpoint_hashes"])) == 1
                for checkpoint in range(len(data["E_gap"])):
                    for j, regime in enumerate(("A", "B")):
                        key = (seed, order, arm, checkpoint, regime)
                        rows = predictive[key]
                        assert rows and all(r["H_valid"] > 0 for r in rows)
                        identities = [(r["episode_id"], r["origin_step"]) for r in rows]
                        assert len(set(identities)) == len(identities)
                        assert np.isclose(episode_equal_mean(rows, "E_gap"), data["E_gap"][checkpoint][j], atol=1e-8)
                        episodes = closed[key]
                        assert len(episodes) == result["config"]["eval"]["n_test_episodes_per_regime"]
                        assert np.isclose(np.mean([r["success"] for r in episodes]), data["S"][checkpoint][j])
                        checked += 1
            # Every method saw the same prediction origins and closed-loop initializations.
            for checkpoint in range(len(order)):
                for regime in ("A", "B"):
                    reference = None
                    for arm in experiment["arms"]:
                        key = (seed, order, arm, checkpoint, regime)
                        ids = sorted((r["episode_id"], r["origin_step"], r["H_valid"]) for r in predictive[key])
                        if reference is None:
                            reference = ids
                        assert ids == reference
    for row in read_rows(path / "buffer_audit.jsonl"):
        assert row["buffer_payload_bytes"] <= row["capacity_bytes"]
    extra={}
    if (path/'recovery_origins.jsonl').exists():
        from src.eval.paired_analysis import analyze
        analysis=analyze(path)
        saved=json.loads((path/'analysis/paired_effects.json').read_text(encoding='utf-8'))
        assert analysis==saved, 'analysis must reconstruct from raw IDs'
        rec=defaultdict(list)
        for row in read_rows(path/'recovery_origins.jsonl'):
            rec[(str(row['seed']),row['order'],row['arm'],row['return_update'])].append(row)
        cfg=result['config'];updates=cfg['training']['updates_per_phase'];interval=cfg['training']['recovery_interval']
        schedule=sorted({0,updates,*range(interval,updates+1,interval)})
        for seed,orders in result['seeds'].items():
            for order,e in orders.items():
                for arm in e['arms']:
                    for u in schedule:
                        rows=rec[(seed,order,arm,u)];assert rows
                        ref=predictive[(seed,order,arm,1,order[0])]
                        assert sorted((r['episode_id'],r['origin_step'],r['H_valid']) for r in rows)==sorted((r['episode_id'],r['origin_step'],r['H_valid']) for r in ref)
                        if u in (0,updates):
                            k=1 if u==0 else 2
                            assert np.isclose(episode_equal_mean(rows,'E_gap'),e['arms'][arm]['E_gap'][k]['AB'.index(order[0])])
        for row in read_rows(path/'training_resources.jsonl'):
            expected=updates if row['arm']=='shared_M0' or (row['arm']!='frozen' and row['phase']>0) else 0
            assert row['actual_updates']==expected
            assert row.get('rss_bytes',0)>0
            if expected:
                assert row['valid_training_targets']>0
                assert row['current_segment_draws']+row['replay_segment_draws']==updates*cfg['training']['batch_size']
        extra={'paired_analysis_recomputed':True,'recovery_schedule_and_endpoints_checked':True,'measured_resources_and_update_counts_checked':True}
    report = {"status": "PASS", "recomputed_checkpoint_regime_cells": checked,
              "prediction_rows": sum(map(len, predictive.values())),
              "closed_loop_episodes": sum(map(len, closed.values())),
              "paired_raw_ids_checked": True, "shared_M0_and_frozen_hashes_checked": True,
              "buffer_payload_bounds_checked": True,
              **extra,"claim": "technical verification only, not formal scientific readiness"}
    (path / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    args = ap.parse_args()
    print(json.dumps(validate(Path(args.run)), indent=2))
