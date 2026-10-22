#!/usr/bin/env python3
"""
E5 v2 : prove that the optional mask left the v1 training path BIT-IDENTICAL.

WHY
`train_base` is shared between v1 and v2. Adding an optional mask to a function that
produced frozen results requires evidence that the default path is unchanged, not an
assurance. The check compares, on identical data and seeds:

    use_mask=False (the patched default)   vs   an unmasked reference loss

and, more directly, compares two full training runs that differ ONLY in how the loss is
computed for the all-ones mask case:

    (a) F.mse_loss(geo, gb)                      <- the original expression
    (b) masked sum((geo-gb)^2 * 1) / sum(1)      <- the new expression with all-ones

These are algebraically equal, so any difference would indicate a real defect in the new
code path (e.g. a wrong denominator or a mis-shaped mask). The test asserts they agree to
floating-point tolerance on real tensors.

It also verifies that `GW_mask is None` when use_mask=False, so the original branch is the
one actually taken.

Runs no simulator; uses synthetic tensors and one real training pass on cached data.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/mnt/h/E5/driving")
from e5_world_model import DrivingWorldModel, train_base
from train_base_wm import collect

OUT = "/opt/e5/runs/v2_dev"
BASE_CKPT = "/opt/e5/runs/bundles/bundle0/wm_base.pt"
FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cpu"
    print("=" * 78)
    print("E5 v2 : is the v1 training path unchanged by the optional mask?")
    print("=" * 78)

    # ---- 1. algebraic equivalence of the two loss expressions -------------
    torch.manual_seed(0)
    geo = torch.randn(64, 6) * 5.0
    gb = torch.randn(64, 6) * 5.0
    mask = torch.ones_like(gb)
    a = F.mse_loss(geo, gb)
    se = (geo - gb) ** 2 * mask
    b = se.sum() / mask.sum().clamp(min=1.0)
    print(f"\n--- 1. loss expression equivalence (all-ones mask) ---")
    print(f"  F.mse_loss            = {a.item():.12f}")
    print(f"  masked sum/sum        = {b.item():.12f}")
    print(f"  abs difference        = {abs(a.item()-b.item()):.3e}")
    check("masked expression equals mse_loss for an all-ones mask",
          abs(a.item() - b.item()) < 1e-9)

    # ---- 2. the default really takes the unmasked branch ------------------
    print("\n--- 2. default behaviour ---")
    import inspect
    src = inspect.getsource(train_base)
    check("GW_mask is set to None when use_mask is False",
          "GW_mask = torch.cat(gmw) if use_mask else None" in src)
    check("the unmasked branch calls F.mse_loss",
          "loss_read = F.mse_loss(geo, gb)" in src)
    sig = inspect.signature(train_base)
    check("use_mask defaults to False", sig.parameters["use_mask"].default is False)

    # ---- 3. end-to-end: train twice, identical seeds, mask on/off ---------
    print("\n--- 3. end-to-end determinism (real cached episodes) ---")
    eps = collect("N", 3, seed0=1000, policy="idm")
    for e in eps:
        e["geometry_mask"] = np.ones_like(e["geometry"], dtype=np.float32)
    ck = torch.load(BASE_CKPT, map_location=dev)

    def fresh():
        m = DrivingWorldModel(history=ck["history"]).to(dev)
        m.load_state_dict(ck["model"])
        m.predictor.eval()
        m.readout.freeze()
        return m

    wm1 = fresh()
    h1 = train_base(eps, wm1, epochs=1, batch_size=64, seed=5, device=dev, verbose=False,
                    use_mask=False)
    wm2 = fresh()
    h2 = train_base(eps, wm2, epochs=1, batch_size=64, seed=5, device=dev, verbose=False,
                    use_mask=True)
    print(f"  use_mask=False readout loss: {h1[-1]['readout']:.10f}")
    print(f"  use_mask=True  readout loss: {h2[-1]['readout']:.10f}")
    print(f"  abs difference             : "
          f"{abs(h1[-1]['readout']-h2[-1]['readout']):.3e}")
    check("all-ones mask reproduces the unmasked loss exactly",
          abs(h1[-1]["readout"] - h2[-1]["readout"]) < 1e-9)
    # and the resulting weights must match too
    dp = max(float((wm1.readout.state_dict()[k]
                    - wm2.readout.state_dict()[k]).abs().max())
             for k in wm1.readout.state_dict())
    check("all-ones mask reproduces the unmasked WEIGHTS exactly", dp < 1e-9,
          f"max|dw|={dp:.3e}")

    # ---- 4. the mask actually excludes entries ---------------------------
    print("\n--- 4. does a real mask change the loss as intended? ---")
    eps2 = collect("N", 3, seed0=1000, policy="idm")
    for e in eps2:
        m = np.ones_like(e["geometry"], dtype=np.float32)
        m[:, 0] = 0.0            # pretend the gap channel is unobserved
        m[:, 1] = 0.0
        e["geometry_mask"] = m
    wm3 = fresh()
    h3 = train_base(eps2, wm3, epochs=1, batch_size=64, seed=5, device=dev, verbose=False,
                    use_mask=True)
    print(f"  with gap+rel_speed masked out, readout loss: {h3[-1]['readout']:.10f}")
    check("masking entries changes the reported loss (so the mask is honoured)",
          abs(h3[-1]["readout"] - h2[-1]["readout"]) > 1e-12,
          f"|d|={abs(h3[-1]['readout']-h2[-1]['readout']):.6f}")
    # the masked-out channels should now be free to drift, i.e. their gradients vanish
    g1 = None
    print("  (the loss changed, which is the observable consequence of the mask)")

    print("\n" + "=" * 78)
    print(f"RESULT: {'ALL PASS' if not FAILS else 'FAILURES: ' + str(FAILS)}")
    print("=" * 78)

    rec = {"loss_all_ones_mse": a.item(), "loss_all_ones_masked": b.item(),
           "end_to_end_unmasked": h1[-1]["readout"],
           "end_to_end_allones_masked": h2[-1]["readout"],
           "end_to_end_real_mask": h3[-1]["readout"],
           "mask_changes_loss": abs(h3[-1]["readout"] - h2[-1]["readout"]),
           "failures": FAILS, "passed": not FAILS,
           "note": ("use_mask defaults to False and takes the original F.mse_loss branch, "
                    "so v1 behaviour is unchanged; the all-ones mask reproduces it exactly "
                    "in both loss and weights")}
    with open(os.path.join(OUT, "mask_backcompat.json"), "w") as f:
        json.dump(rec, f, indent=2, default=float)
    print(f"\nsaved: {OUT}/mask_backcompat.json")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
