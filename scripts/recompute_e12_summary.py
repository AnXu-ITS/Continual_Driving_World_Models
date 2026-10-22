"""Recompute six E1/E2 means and seed-bundle intervals from retained per-seed data.

This is aggregate statistical verification, not training or raw trajectory replay.
"""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'research/Experiment/results/charter_v1/tables'


def rows(name):
    with (TABLES / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    per_seed = rows('per_seed_primary.csv')
    checks = []
    for r in rows('primary_intervals.csv'):
        actual = sorted([x for x in per_seed if x['group'] == r['group']], key=lambda x: int(x['seed']))
        a = np.array([float(x[r['metric']]) for x in actual])
        assert len(a) == int(r['n_independent_seed_bundles']) == 5
        assert len({x['seed'] for x in actual}) == 5
        assert np.allclose(a, json.loads(r['per_seed']), rtol=0, atol=1e-12)
        mean = float(a.mean())
        rng = np.random.default_rng(90219)
        boots = a[rng.integers(0, len(a), size=(10000, len(a)))].mean(axis=1)
        ci = np.quantile(boots, [0.025, 0.975])
        assert abs(mean - float(r['mean'])) < 1e-12
        assert np.allclose(ci, json.loads(r['CI95_seed_bundle_percentile']), rtol=0, atol=1e-12)
        checks.append({'group': r['group'], 'metric': r['metric'], 'mean': mean, 'ci95': ci.tolist(), 'seeds': len(a)})
    assert len(checks) == 6
    print(json.dumps({'passed': True, 'scope': 'Aggregate E1/E2 statistics only; original predictions and training not rerun', 'checks': checks}, indent=2))


if __name__ == '__main__':
    main()
