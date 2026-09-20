"""Auditable runner. Development runs never overwrite historical results."""
from __future__ import annotations
import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import Config
from src.env.toy_env import OBS_DIM, ACT_DIM
from src.model.world_model import WorldModel
from src.model.planner import Planner
from src.training.trainer import collect_phase, pretrain_m0, train_arm, ARMS
from src.eval.audit_matrix import compute_audit, make_panels, predictive_rows
from src.eval.paired_analysis import analyze
from src.resources import process_memory, object_bytes
from src.eval.ranking_diagnostic import ranking_diagnostic, collect_decision_points, reference_key
from src.run_io import RunStore, digest, derived_seed, source_manifest, clean

def state_dict_hash(sd):
    import hashlib
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(np.ascontiguousarray(sd[k].cpu().numpy()).tobytes())
    return h.hexdigest()

def make_env(env_kind, cfg):
    if env_kind == "sumo":
        from src.env.sumo_scenario import SumoRampMerge
        return SumoRampMerge.from_defaults("A", step_length=cfg.env.dt,
             max_steps=cfg.env.max_episode_steps, tailgate_m=cfg.planner.violation_tailgate_m,
             lead_gap=cfg.env.lead_gap, lane_change_mode=cfg.env.lane_change_mode)
    from src.env.toy_env import RampMergeEnv
    return RampMergeEnv(max_steps=cfg.env.max_episode_steps)

def make_model(cfg):
    return WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std,
                      ego_kinematic=cfg.model.share_ego_kinematics, dt=cfg.env.dt)

def resolve(args):
    role = "formal_test" if args.formal else args.role
    path = Path(args.config) if args.config else ROOT / "config" / "frozen.json"
    cfg = Config.from_json(path)
    if role == "formal_test":
        if args.seeds is not None or args.orders is not None or args.seed_start is not None:
            raise ValueError("Formal seeds/orders must come from the frozen protocol")
    elif args.config is None:
        cfg.model.hidden = 32
        cfg.training.updates_per_phase = 30
        cfg.eval.steps_per_phase = 300
        cfg.eval.n_test_episodes_per_regime = 3
        cfg.eval.n_prediction_episodes_per_regime = 3
        cfg.eval.n_decision_states = 1
        cfg.eval.audit_repeats_per_candidate = 1
        cfg.buffers.capacity_bytes = 30_000
        cfg.planner.violation_merge_timeout = cfg.env.dt * cfg.env.max_episode_steps
    if role != "formal_test" and not cfg.eval.seeds:
        count = args.seeds if args.seeds is not None else 1
        start = args.seed_start if args.seed_start is not None else (41001 if role == "preformal_dev" else 31001)
        cfg.eval.seeds = list(range(start, start + count))
    if role != "formal_test" and args.seeds is not None:
        start = args.seed_start if args.seed_start is not None else cfg.eval.seeds[0]
        cfg.eval.seeds = list(range(start, start + args.seeds))
    seeds = list(cfg.eval.seeds) if cfg.eval.seeds else list(range(cfg.eval.n_seeds))
    if args.orders is not None:
        cfg.eval.orders = [o.strip() for o in args.orders.split(",")]
    orders = list(cfg.eval.orders)
    if not cfg.eval.arms or any(a not in ARMS for a in cfg.eval.arms) or not {'fifo','reservoir'}.issubset(cfg.eval.arms):
        raise ValueError('Protocol requires valid arms including FIFO and Reservoir')
    if cfg.training.recovery_interval <= 0:
        raise ValueError('Recovery interval must be positive')
    if not seeds or any(not o or any(c not in "AB" for c in o) for o in orders):
        raise ValueError("Invalid seed/order specification")
    cfg.eval.seeds, cfg.eval.n_seeds = seeds, len(seeds)
    cfg.env.name = "sumo_ramp_merge" if args.env == "sumo" else "toy_ramp_merge"
    return cfg, seeds, orders, role

def check_formal_gate(cfg, metrics, path):
    gate = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {"protocol_hash": digest(asdict(cfg)), "metrics_hash": digest(metrics),
                "source_hash": digest(source_manifest(ROOT))}
    protocol_ok=expected['protocol_hash'] in gate.get('protocol_hashes',[gate.get('protocol_hash')])
    analysis_ok=True
    if gate.get('analysis_spec_path'):
        analysis_ok=digest(json.loads((ROOT/gate['analysis_spec_path']).read_text(encoding='utf-8')))==gate.get('analysis_spec_hash')
    if gate.get("status") != "GO_FORMAL" or not protocol_ok or not analysis_ok or any(gate.get(k) != expected[k] for k in ('metrics_hash','source_hash')):
        raise ValueError("Formal gate CLOSED: require GO_FORMAL for exactly this config, metrics and source")

def run_order(env, planner, order, cfg, seed, env_kind, n_decision_states, store, panels, evaluation_cache=None):
    stream = []
    for phase, regime in enumerate(order):
        record = store.recorder(seed=seed, order=order, phase=phase, data_role="train")
        rng = np.random.default_rng(derived_seed(seed, store.role, "train", regime, phase))
        stream.append(collect_phase(env, regime, cfg.eval.steps_per_phase, rng,
            cfg.env.max_episode_steps, cfg.training.seq_len, record,
            f"{store.role}/{seed}/train/{regime}/{phase}"))
    torch.manual_seed(seed)
    m0 = make_model(cfg)
    pretrained = pretrain_m0(m0, stream[0], cfg, seed)
    store.record('training_resources',{'seed':seed,'order':order,'arm':'shared_M0','phase':0,**pretrained['costs']})
    data_path=store.path/'training_data'/f'{seed}_{order}.pt'
    data_path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(stream,data_path)
    m0_hash = state_dict_hash(pretrained["model"])
    old_regime, k_main = order[0], min(1, len(order) - 1)
    decision_points = collect_decision_points(env, old_regime, cfg,
        derived_seed(seed, store.role, order, "ranking"), n_states=n_decision_states) if n_decision_states else []
    for index, dp in enumerate(decision_points):
        store.record("episodes_manifest", {"seed": seed, "order": order, "data_role": "ranking_test",
            "episode_id": f"{seed}/{order}/ranking/{index}", "regime": dp.regime, "init": asdict(dp.init),
            "prefix_actions": dp.prefix_actions})
    arms = {}
    references = None
    for arm in cfg.eval.arms:
        print(f"seed={seed} order={order} arm={arm}", flush=True)
        start = time.perf_counter()
        model = make_model(cfg)
        context = {"seed": seed, "order": order, "arm": arm}
        def save_ck(k, state):
            path = store.path / "checkpoints" / str(seed) / order / arm / f"M{k}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({**state, "config": asdict(cfg), "protocol_hash": store.config_hash,
                        "checkpoint": k, **context}, path)
        recovery_states={}
        def save_recovery(update,state):
            path=store.path/'checkpoints'/str(seed)/order/arm/f'return_u{update}.pt'
            path.parent.mkdir(parents=True,exist_ok=True)
            torch.save({**state,'config':asdict(cfg),'protocol_hash':store.config_hash,
                        'return_update':update,**context},path)
            recovery_states[update]=path
        checkpoints, audits = train_arm(arm, model, stream, cfg, seed,
                      pretrained=pretrained, phase_labels=order, checkpoint_callback=save_ck,
                      recovery_callback=save_recovery,
                      resource_callback=lambda phase,row:store.record('training_resources',{**context,'phase':phase,**row}))
        train_time = time.perf_counter() - start
        eval_start=time.perf_counter()
        aud = compute_audit(checkpoints, order, model, planner, env, cfg, seed, panels,
                            store.recorder(**context), evaluation_cache=evaluation_cache)
        audit_time=time.perf_counter()-eval_start
        recovery_start=time.perf_counter()
        schedule=sorted({0,cfg.training.updates_per_phase,*range(cfg.training.recovery_interval,cfg.training.updates_per_phase+1,cfg.training.recovery_interval)})
        for update in schedule:
            if arm=='frozen': state=checkpoints[1]
            elif update==0: state=checkpoints[1]
            elif update==cfg.training.updates_per_phase: state=checkpoints[2]
            else: state=torch.load(recovery_states[update],weights_only=False,map_location='cpu')['model']
            model.load_state_dict(state); model.eval()
            for row in predictive_rows(model,panels[old_regime]['episodes'],cfg):
                store.record('recovery_origins',{**context,'return_update':update,'eval_regime':old_regime,**row})
        recovery_time=time.perf_counter()-recovery_start
        model.load_state_dict(checkpoints[k_main])
        branch_start=time.perf_counter()
        diag = ranking_diagnostic(model, planner, env, decision_points, cfg, references=references) if decision_points else {}
        if decision_points and references is None:
            references = [{"key": reference_key(dp, planner, cfg), "env_costs": diag["env_costs"][i],
                           "done_reasons": diag["done_reasons"][i]} for i, dp in enumerate(decision_points)]
        for i, dp in enumerate(decision_points):
            store.record("candidate_branches", {**context, "checkpoint": k_main, "eval_regime": dp.regime,
                "episode_id": f"{seed}/{order}/ranking/{i}", "prefix_actions": dp.prefix_actions,
                "R": diag["R"][i], "u_hat": diag["u_hat"][i], "pred_costs": diag["pred_costs"][i],
                "env_costs": diag["env_costs"][i], "done_reasons": diag["done_reasons"][i],
                **diag['timings'][i],
                "metric_scope": "fixed_horizon_gap_proxy_absorbing_terminal"})
        arms[arm] = {k: getattr(aud, k).tolist() for k in ("E", "E_free", "E_gap", "S", "S_violation", "S_timeout")}
        arms[arm].update(checkpoint_hashes=[state_dict_hash(c) for c in checkpoints],
            buffer_audits=[a.to_dict() if a is not None else None for a in audits],
            mean_R=diag.get("mean_R"), pct_zero_R=diag.get("pct_zero_R"), u_hat=diag.get("u_hat", []))
        for k, audit in enumerate(audits):
            if audit is not None:
                store.record("buffer_audit", {**context, "checkpoint": k, **audit.to_dict()})
        store.record("costs", {**context, "training_wall_seconds": train_time,
                     "total_wall_seconds": time.perf_counter() - start,
                     "nominal_post_M0_updates": 0 if arm == "frozen" else (len(order) - 1) * cfg.training.updates_per_phase,
                     "audit_wall_seconds":audit_time,"recovery_prediction_wall_seconds":recovery_time,
                     "ranking_branch_and_prediction_wall_seconds":time.perf_counter()-branch_start,
                     "evaluation_cache_object_estimate_bytes":object_bytes(evaluation_cache),
                     "all_phase_arrays_payload_bytes":sum(s.nbytes() for phase in stream for s in phase),
                     **process_memory(),
                     "M0_shared_pretraining_excluded_from_arm_time": True})
        store.write(f"partial/{seed}_{order}_{arm}.json", arms[arm])
    return {"m0_hash": m0_hash, "k_main": k_main, "old_regime": old_regime, "arms": arms}

def summarize(results):
    rows = []
    for seed, orders in results["seeds"].items():
        for order, result in orders.items():
            k, j = result["k_main"], "AB".index(result["old_regime"])
            arms = result["arms"]
            rows.append({"seed": int(seed), "order": order, "checkpoint": k,
                         "old_regime": result["old_regime"],
                         "delta_E_m": arms["fifo"]["E_gap"][k][j] - arms["reservoir"]["E_gap"][k][j],
                         "delta_S_percentage_points": 100 * (arms["reservoir"]["S"][k][j] - arms["fifo"]["S"][k][j])})
    return {"status": "paired_point_estimates_no_small_smoke_inference", "rows": rows}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True, choices=["toy", "sumo"])
    ap.add_argument("--role", choices=["dev", "preformal_dev", "formal_test"], default="dev")
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--metrics", default=str(ROOT / "config" / "metrics_freeze.json"))
    ap.add_argument("--gate", default=str(ROOT / "readiness.json"))
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--seed-start", type=int)
    ap.add_argument("--orders")
    ap.add_argument("--run-id")
    ap.add_argument("--resolve-only", action="store_true")
    args = ap.parse_args()
    cfg, seeds, orders, role = resolve(args)
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    if metrics.get("main_prediction_metric", {}).get("name") != "E_gap":
        raise ValueError("This runner implements E_gap as the primary prediction metric")
    if args.resolve_only:
        print(json.dumps({"role": role, "seeds": seeds, "orders": orders, "config": asdict(cfg)}, indent=2))
        return
    if not np.isclose(cfg.planner.violation_merge_timeout, cfg.env.dt * cfg.env.max_episode_steps):
        raise ValueError("Timeout contract mismatch: reconcile seconds and max_episode_steps before running")
    if role == "formal_test":
        check_formal_gate(cfg, metrics, args.gate)
    run_id = args.run_id or f"{role}_{args.env}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
    store = RunStore(ROOT, run_id, role, asdict(cfg), metrics)
    store.write("metric_implementation.json", {"revision": "vnext_implementation_1",
        "E_gap_aggregation": "equal origins within episode, then equal episodes",
        "origins": "0,stride,2*stride,... before episode end",
        "short_training_windows": "right padded and masked; burn_in=min(history,valid_length-1)",
        "gap_definition": "longitudinal_position_difference",
        "candidate_regret": "gap proxy only; absorbing terminal padding"})
    env = None
    results = {"role": role, "run_id": run_id, "config": asdict(cfg), "orders": orders, "seeds": {}}
    try:
        env = make_env(args.env, cfg)
        planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)
        store.write("candidate_manifest.json", {"actual_candidate_count": planner.n_profiles,
                    "legacy_base_acceleration_count": cfg.planner.n_candidates,
                    "sequences": planner.candidate_action_seqs(), "profiles": planner._profiles,
                    "candidate_hash": digest(planner.candidate_action_seqs())})
        for seed in seeds:
            if role=='formal_test':
                from research_state import update,now,event
                state=json.loads((ROOT/'.research/STATE.json').read_text(encoding='utf-8'))
                exposed=list(dict.fromkeys(state.get('exposed_run_ids',[])+[run_id]))
                access=now()
                update(formal_access_state='partial',first_formal_access_time=state.get('first_formal_access_time') or access,exposed_run_ids=exposed)
                event({'event_id':run_id+'-access','decision_id':'GO-FORMAL-v1','event_type':'formal_access','run_id':run_id,'scope':'generator creates and evaluator accesses formal seed '+str(seed),'first_access_utc':access})
            panels = make_panels(env, cfg, seed, store.recorder(seed=seed), namespace=role)
            results["seeds"][str(seed)] = {}
            evaluation_cache = {}
            for order in orders:
                results["seeds"][str(seed)][order] = run_order(env, planner, order, cfg, seed,
                    args.env, cfg.eval.n_decision_states, store, panels, evaluation_cache)
                store.write("experiment_results.json", results)
        store.write("analysis/paired_effects.json", analyze(store.path))
        store.write('storage_resources.json',{'artifact_bytes_at_end':sum(p.stat().st_size for p in store.path.rglob('*') if p.is_file()),
                    'raw_jsonl_bytes_at_end':sum(p.stat().st_size for p in store.path.glob('*.jsonl')),
                    'checkpoint_bytes':sum(p.stat().st_size for p in (store.path/'checkpoints').rglob('*.pt')),
                    'measurement_scope':'before final status; shared filesystem copies not de-duplicated',**process_memory()})
        store.write("status.json", {"status": "COMPLETE", "role": role, "formal_claim": role == "formal_test"})
        print("saved", str(store.path), flush=True)
    except Exception as exc:
        store.write("status.json", {"status": "FAILED", "error": repr(exc)})
        raise
    finally:
        if env is not None and hasattr(env, "close"):
            env.close()
        store.close()
    return results

if __name__ == "__main__":
    main()

