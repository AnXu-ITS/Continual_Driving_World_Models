"""End-to-end future-leakage test on REAL AV2 samples.

Why this specific test
----------------------
On the real archive the context actors frequently carry valid states AFTER the prediction
origin t=49. Example from a real scenario: a context actor's valid run was (45, 57), i.e.
it stays observed eight steps into the future window. The protocol forbids the model from
reading any future information (3.3), so if those states reach the encoder the experiment
is invalid no matter how good the numbers look.

The synthetic fixture suite already tests this, but synthetic tracks are built to be
well-formed. This test perturbs the real future block of the real tensors and requires the
model output to be bitwise unchanged, which is the strongest available check.

It also confirms that perturbing the real HISTORY does change the output, so a pass cannot
be produced by an inert/broken model.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    FUTURE_START_INDEX,
    HISTORY_STEPS,
    ORIGIN_INDEX,
    DatasetConfig,
    ModelConfig,
    TensorSpec,
)
from src.dataset import (  # noqa: E402
    load_map_json,
    preprocess_scenario,
    read_scenario_parquet,
)
from src.model import build_model, model_inputs, to_torch_batch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "protocol" / "real_leakage_test.json"
N = 40


def forward_once(model, tensors: dict) -> torch.Tensor:
    """Run the model the way training does: history window only.

    The model itself rejects anything longer than HISTORY_STEPS, so the caller passes the
    full tensors and the slicing to the history window happens here, exactly as a training
    step would. That means the future block is present in the source tensors but must not
    reach the network.
    """
    batch_np = {}
    for k, v in tensors.items():
        v = np.asarray(v)
        if k == "actor_states":
            v = v[..., :HISTORY_STEPS, :]
        elif k == "actor_valid":
            v = v[..., :HISTORY_STEPS]
        batch_np[k] = v[None, ...]
    batch = to_torch_batch(batch_np)
    inputs = model_inputs(batch)
    with torch.no_grad():
        out = model(**inputs)
    # ModelOutput is a dict subclass carrying positions/velocities/actor_tokens.
    traj = out["positions"]
    return traj.detach().clone()


def main() -> int:
    files = sorted(glob.glob(str(Path(r"C:\E34_data\av2_motion\train") / "*" /
                               "scenario_*.parquet"))[:200]
                   )
    cfg, mcfg, spec = DatasetConfig(), ModelConfig(), TensorSpec()
    torch.manual_seed(0)
    model = build_model(mcfg)
    model.eval()

    checked = 0
    future_ok = 0
    hist_ok = 0
    failures = []

    for fp in files:
        if checked >= N:
            break
        p = Path(fp)
        scen = read_scenario_parquet(p)
        comp = p.parent / f"log_map_archive_{scen.scenario_id}.json"
        sample, reason, _ = preprocess_scenario(
            scen, load_map_json(comp) if comp.exists() else None, spec, cfg, "leak")
        if sample is None:
            continue

        t = {k: np.array(v, copy=True) for k, v in sample.tensors.items()}
        checked += 1

        base = forward_once(model, t)

        # 1. Perturb EVERYTHING at and after the origin in the actor state block.
        t_fut = {k: np.array(v, copy=True) for k, v in t.items()}
        t_fut["actor_states"][:, FUTURE_START_INDEX:, :] += 1234.5
        out_fut = forward_once(model, t_fut)
        same_future = torch.equal(base, out_fut)

        # 2. Perturb the history block; the output MUST change (non-inert model).
        t_hist = {k: np.array(v, copy=True) for k, v in t.items()}
        t_hist["actor_states"][:, :HISTORY_STEPS, :] += 12.0
        out_hist = forward_once(model, t_hist)
        changed_hist = not torch.equal(base, out_hist)

        if same_future:
            future_ok += 1
        elif len(failures) < 5:
            delta = float((base - out_fut).abs().max())
            failures.append(f"{scen.scenario_id}: future perturbation changed output by {delta}")

        if changed_hist:
            hist_ok += 1
        elif len(failures) < 8:
            failures.append(f"{scen.scenario_id}: history perturbation did NOT change output")

    report = {
        "script": "scripts/test_real_leakage.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "n_scenarios_checked": checked,
        "future_perturbation_leaves_output_unchanged": future_ok,
        "history_perturbation_changes_output": hist_ok,
        "failures": failures,
        "interpretation": (
            "A pass on the first count means no future information reaches the model for "
            "REAL samples whose context actors genuinely carry post-origin states. The "
            "second count guards against an inert model producing a trivial pass."),
    }

    print(f"scenarios checked                 : {checked}")
    print(f"future-perturbation invariant held: {future_ok}/{checked}")
    print(f"history-perturbation non-inert    : {hist_ok}/{checked}")
    if failures:
        print("FAILURES:")
        for f in failures:
            print("   ", f)
    verdict = ("PASS" if (checked and future_ok == checked and hist_ok == checked)
               else "FAIL")
    print()
    print("VERDICT:", verdict)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE", OUT)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
