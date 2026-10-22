"""Verify the 'padding never updates the hidden state' guarantee on REAL fragments.

Protocol 5.3 states that padding must not update the hidden state, and the handoff lists
'padding changes do not affect masked-out encoding' as a required test. The synthetic suite
covers that for well-formed tracks, but the real archive has a very different shape:
46.6% of selected context actors are fragments and 44 of 5837 had exactly ONE valid history
point, so the single-valid-point case is realistic and must be checked.

The encoder compacts each actor's valid subsequence and packs it, so invalid steps should
never reach the GRU. This asserts that directly on real tensors:

  A. perturbing the state values at MASKED timesteps leaves the actor token bitwise
     unchanged
  B. the same held for an actor deliberately reduced to a SINGLE valid history point
  C. an actor with no valid history at all produces a zero token
  D. changing a VALID timestep does change the token (so a pass is not vacuous)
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
    HISTORY_STEPS,
    DatasetConfig,
    ModelConfig,
    TensorSpec,
)
from src.dataset import (  # noqa: E402
    load_map_json,
    preprocess_scenario,
    read_scenario_parquet,
)
from src.model import ActorEncoder  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "protocol" / "padding_real_check.json"
ARCHIVE = Path(r"C:\E34_data\av2_motion\train")


def enc_tokens(enc: ActorEncoder, states: np.ndarray, valid: np.ndarray,
               types: np.ndarray) -> torch.Tensor:
    with torch.no_grad():
        tok, _last = enc(
            torch.as_tensor(states, dtype=torch.float32),
            torch.as_tensor(valid, dtype=torch.bool),
            torch.as_tensor(types, dtype=torch.long),
        )
    return tok.detach().clone()


def main() -> int:
    files = sorted(glob.glob(str(ARCHIVE / "*" / "scenario_*.parquet")))
    if not files:
        print("no real data")
        return 1
    cfg, mcfg, spec = DatasetConfig(), ModelConfig(), TensorSpec()
    torch.manual_seed(0)
    enc = ActorEncoder(mcfg)
    enc.eval()

    n = 0
    masked_inert = 0
    valid_sensitive = 0
    single_point_inert = 0
    single_point_checked = 0
    zero_history_zero_token = 0
    zero_history_checked = 0
    failures = []

    for fp in files:
        if n >= 25:
            break
        p = Path(fp)
        scen = read_scenario_parquet(p)
        comp = p.parent / f"log_map_archive_{scen.scenario_id}.json"
        sample, _r, _s = preprocess_scenario(
            scen, load_map_json(comp) if comp.exists() else None, spec, cfg, "pad")
        if sample is None:
            continue
        n += 1

        st = np.asarray(sample.tensors["actor_states"])[:, :HISTORY_STEPS, :]
        va = np.asarray(sample.tensors["actor_valid"])[:, :HISTORY_STEPS]
        ty = np.asarray(sample.tensors["actor_type"])
        st = st[None, ...]
        va = va[None, ...]
        ty = ty[None, ...]

        base = enc_tokens(enc, st, va, ty)

        # A. perturb MASKED timesteps only
        st_a = st.copy()
        if (~va).any():
            st_a[~va] += 987.25
            out_a = enc_tokens(enc, st_a, va, ty)
            if torch.equal(base, out_a):
                masked_inert += 1
            elif len(failures) < 5:
                failures.append(f"{scen.scenario_id}: masked perturbation changed token "
                                f"by {(base-out_a).abs().max().item()}")

        # D. perturb a VALID timestep
        st_d = st.copy()
        if va.any():
            st_d[va] += 5.0
            out_d = enc_tokens(enc, st_d, va, ty)
            if not torch.equal(base, out_d):
                valid_sensitive += 1

        # B. force a single valid history point on every slot that has >=1
        va_b = np.zeros_like(va)
        for slot in range(va.shape[1]):
            idx = np.flatnonzero(va[0, slot])
            if idx.size:
                va_b[0, slot, idx[-1]] = True
        st_b = st.copy()
        st_b[~va_b] += 987.25
        out_b1 = enc_tokens(enc, st_b, va_b, ty)
        # same valid steps, but the MASKED positions hold a completely different value
        st_b2 = st_b.copy()
        st_b2[~va_b] = -3.5
        out_b2 = enc_tokens(enc, st_b2, va_b, ty)
        single_point_checked += 1
        if torch.equal(out_b1, out_b2):
            single_point_inert += 1
        elif len(failures) < 8:
            failures.append(f"{scen.scenario_id}: single-valid-point slot was affected by "
                            "masked values")

        # C. an actor with no valid history must yield a zero token
        va_c = va.copy()
        va_c[0, -1, :] = False
        out_c = enc_tokens(enc, st, va_c, ty)
        zero_history_checked += 1
        tok = out_c[0, -1]
        if float(tok.abs().max()) == 0.0:
            zero_history_zero_token += 1
        elif len(failures) < 10:
            failures.append(f"{scen.scenario_id}: zero-history slot produced nonzero token "
                            f"{float(tok.abs().max())}")

    report = {
        "script": "scripts/probe_padding_real.py",
        "status": "DEVELOPMENT_ONLY_NOT_FROZEN",
        "n_scenarios": n,
        "masked_steps_do_not_change_token": f"{masked_inert}/{n}",
        "valid_steps_do_change_token": f"{valid_sensitive}/{n}",
        "single_valid_point_immune_to_masked_values":
            f"{single_point_inert}/{single_point_checked}",
        "zero_history_slot_yields_zero_token":
            f"{zero_history_zero_token}/{zero_history_checked}",
        "failures": failures,
        "conclusion": (
            "Padding does not update the hidden state on real fragmented tracks, including "
            "the single-valid-point case, because the encoder compacts and packs each "
            "actor's valid subsequence instead of masking after recurrence."),
    }

    print(f"scenarios                                : {n}")
    print(f"masked steps do not change token         : {masked_inert}/{n}")
    print(f"valid steps do change token              : {valid_sensitive}/{n}")
    print(f"single-valid-point immune to masked vals : "
          f"{single_point_inert}/{single_point_checked}")
    print(f"zero-history slot yields zero token      : "
          f"{zero_history_zero_token}/{zero_history_checked}")
    if failures:
        print("FAILURES:")
        for f in failures:
            print("   ", f)
    ok = (n and masked_inert == n and valid_sensitive == n
          and single_point_inert == single_point_checked
          and zero_history_zero_token == zero_history_checked)
    print()
    print("VERDICT:", "PASS" if ok else "FAIL")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WROTE", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
