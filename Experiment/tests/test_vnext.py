"""Scientific invariants for masked targets, manifests and protocol resolution."""
import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training.data import Transition, transitions_to_segments
from src.model.world_model import WorldModel, conditional_nll
from src.model.buffer import to_masked_batch, ReservoirBuffer
from src.eval.audit_matrix import episode_equal_mean
from src.run_io import RunStore

def test_exact_T_and_short_terminal_targets():
    ep = [Transition(0, i, np.full(8, i), 0., np.full(8, i + 1), i == 24, False) for i in range(25)]
    segs, report = transitions_to_segments(ep, np.random.default_rng(0), 25)
    assert len(segs) == 1 and segs[0].valid.all()
    assert segs[0].obs[-1, 0] == 25 and report.n_valid_transitions_in_windows == 25
    ep = ep[:3]
    segs, _ = transitions_to_segments(ep, np.random.default_rng(0), 25)
    obs, act, mask = to_masked_batch(segs)
    model = WorldModel(8, 1, hidden=8)
    a = conditional_nll(model, torch.tensor(obs).float(), torch.tensor(act), 10, valid_mask=mask)
    obs[:, 4:] = 1000
    act[:, 3:] = -100
    b = conditional_nll(model, torch.tensor(obs).float(), torch.tensor(act), 10, valid_mask=mask)
    assert torch.allclose(a, b), "Padding must not change target loss"

def test_episode_equal_not_origin_equal():
    rows = [{"episode_id": "a", "x": 0.}, {"episode_id": "a", "x": 0.}, {"episode_id": "b", "x": 9.}]
    assert episode_equal_mean(rows, "x") == 4.5

def test_small_reservoir_budget_rejected():
    ep = [Transition(0, 0, np.zeros(8), 0., np.ones(8), True, False)]
    segments, _ = transitions_to_segments(ep, np.random.default_rng(0), 25)
    try:
        ReservoirBuffer(1).add(segments[0])
    except ValueError:
        pass
    else:
        raise AssertionError("Budget overflow accepted")

def test_run_collision_and_role_collision():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for part in ("src", "scripts", "config/sumo"):
            (root / part).mkdir(parents=True)
        store = RunStore(root, "test", "preformal_dev", {}, {})
        row = {"episode_id": "train/1", "data_role": "train", "regime": "A", "init": {"seed": 1}}
        store.record("episodes_manifest", row)
        try:
            store.record("episodes_manifest", {**row, "data_role": "prediction_test"})
        except ValueError:
            pass
        else:
            raise AssertionError("Cross-role reuse accepted")
        store.close()
        try:
            RunStore(root, "test", "dev", {}, {})
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing run overwritten")

def test_formal_resolution_and_closed_gate():
    spec = importlib.util.spec_from_file_location("runner", ROOT / "scripts/run_full_experiment.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    args = argparse.Namespace(formal=True, role="dev", config=None, seeds=None,
                              orders=None, seed_start=None, env="toy")
    cfg, seeds, orders, role = runner.resolve(args)
    assert seeds == [0, 1, 2, 3, 4] and orders == ["ABA", "BAB", "AAA"]
    assert cfg.model.hidden == 192 and role == "formal_test"
    try:
        runner.check_formal_gate(cfg, {}, ROOT / "readiness.json")
    except ValueError:
        pass
    else:
        raise AssertionError("Unready formal experiment accepted")

def test_evaluation_cache_matches_uncached():
    from copy import deepcopy
    from src.config import Config
    from src.env.toy_env import RampMergeEnv
    from src.model.planner import Planner
    from src.eval.audit_matrix import make_panels, compute_audit
    cfg = Config()
    cfg.eval.n_prediction_episodes_per_regime = 1
    cfg.eval.n_test_episodes_per_regime = 1
    env = RampMergeEnv(max_steps=12)
    panels = make_panels(env, cfg, 41)
    model = WorldModel(8, 1, hidden=8)
    planner = Planner(cfg.planner)
    checkpoints = [deepcopy(model.state_dict())] * 2
    cache = {}
    a = compute_audit(checkpoints, "AA", model, planner, env, cfg, 41, panels, evaluation_cache=cache)
    assert len(cache) == 2
    def forbidden_reset(*args):
        raise AssertionError("Identical cached evaluation was rerun")
    env.reset = forbidden_reset
    b = compute_audit(checkpoints, "AA", model, planner, env, cfg, 41, panels, evaluation_cache=cache)
    assert np.array_equal(a.E_gap, b.E_gap) and np.array_equal(a.S, b.S)

def test_candidate_cache_matches_and_rejects_wrong_prefix():
    from src.config import Config
    from src.env.toy_env import RampMergeEnv
    from src.model.planner import Planner
    from src.eval.ranking_diagnostic import collect_decision_points, evaluate_candidates, reference_key
    cfg=Config();cfg.eval.audit_repeats_per_candidate=1
    env=RampMergeEnv(max_steps=80);planner=Planner(cfg.planner)
    dp=collect_decision_points(env,"A",cfg,31,n_states=1)[0]
    model=WorldModel(8,1,hidden=8)
    original=evaluate_candidates(model,planner,env,dp,cfg)
    reference={"key":reference_key(dp,planner,cfg),"env_costs":original["env_costs"],"done_reasons":original["done_reasons"]}
    def forbidden_reset(*args):raise AssertionError("Cached branches were rerun")
    env.reset=forbidden_reset
    cached=evaluate_candidates(model,planner,env,dp,cfg,reference=reference)
    assert original["R"]==cached["R"]
    reference["key"]="wrong"
    try:evaluate_candidates(model,planner,env,dp,cfg,reference=reference)
    except ValueError:pass
    else:raise AssertionError("Incorrect branch cache accepted")

if __name__ == "__main__":
    torch.set_num_threads(1)
    functions = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in functions:
        fn()
        print("PASS", fn.__name__)
    print(len(functions), "vnext tests passed")
