#!/usr/bin/env python3
"""
E5 : generate the section-15 freeze manifest.

Section 15 requires that BEFORE formal execution the following are frozen:
    source tree hash, source manifest, AdaJEPA upstream commit,
    source checkpoint ID/hash, driving M0 hashes, environment version,
    SUMO version, scenario config hashes, audit panel hashes,
    analysis spec, seeds, stopping rule

and that development / preformal / formal carry distinct version identities, and
that a change to any scientific-execution dependency after formal causes a
fail-closed.

DESIGN CHOICE FOR "scenario config hashes"
------------------------------------------
The SUMO scenarios are GENERATED, not stored files: `Scenario.network_xml()` and
`Scenario.routes_xml()` build the network and routes from parameters, and the
routes depend on the per-episode initial-state spec. Hashing a generated file
would only hash one episode's draw and would not identify the scenario.

So this manifest freezes two things that together determine the scenario exactly:
  * the exact source of the generator (sha256 of e5_sumo_env.py), and
  * the resolved Scenario parameters plus the initial-state derivation rule,
    with a hash computed over a canonical JSON of those parameters,
  * plus the vehicle-type constants that affect dynamics.
Changing any of those changes the hash, which is the property that matters.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, "/mnt/h/E5/driving")

OUT = "/mnt/h/E5/env-profile/FREEZE-MANIFEST.json"
TXT = "/mnt/h/E5/env-profile/FREEZE-MANIFEST.txt"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def git_head(repo):
    try:
        c = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        return c.stdout.strip() if c.returncode == 0 else None
    except Exception:
        return None


def main():
    M = {
        "identity": {
            "name": "E5-CONTINUALIZATION",
            "version": "preformal-2",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "status": "PREFORMAL - development identity. NOT a formal freeze.",
            "note": ("Section 15 requires development / preformal / formal to carry "
                     "distinct version identities. This is the PREFORMAL identity. "
                     "A formal freeze requires the analysis spec and stopping rule "
                     "to be finalised and the environment scope defect closed."),
        },
    }

    # ---- 1. source trees ----------------------------------------------------
    print("hashing source trees ...")
    repos = {}
    for name in ("adajepa", "temporal-straightening", "dino_wm", "PLDM", "D-JEPA"):
        d = "/opt/e5/code/%s" % name
        if not os.path.isdir(d):
            continue
        dirty = subprocess.run(["git", "-C", d, "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        repos[name] = {
            "commit": git_head(d),
            "worktree_dirty": bool(dirty),
            "tree_hash": subprocess.run(["git", "-C", d, "rev-parse", "HEAD^{tree}"],
                                        capture_output=True, text=True).stdout.strip(),
        }
    M["source_trees"] = repos

    # ---- 2. source checkpoint ----------------------------------------------
    print("hashing source checkpoint ...")
    CK = ("/opt/e5/data/adajepa/adajepa_release/checkpoints/"
          "mediummaze_dynamics_shift/mediummaze_dynamics_shift")
    M["source_checkpoint"] = {
        "path": CK + "/checkpoints/model_latest.pth",
        "sha256": sha256_file(CK + "/checkpoints/model_latest.pth"),
        "hydra_yaml_sha256": sha256_file(CK + "/hydra.yaml"),
        "encoder_class": "models.encoder.resnet.SmallResNet",
        "predictor_class": "models.vit.ViTPredictor",
        "predictor_params": 19886260,
        "e5_predictor_only_set": "predictor.transformer.layers.5.* + "
                                 "predictor.transformer.norm.*",
        "e5_predictor_only_params": 3314848,
        "e5_predictor_only_fraction": 3314848 / 19886260,
        "encoder_is_trained_by_default": True,
        "encoder_optimizer_tracked_tensors": 51,
        "note": ("The released checkpoint's encoder_optimizer carries Adam state for "
                 "all 51 encoder tensors, so AdaJEPA's default DOES train the encoder. "
                 "E5 section 3.3's predictor-only setting is E5's own deliberate "
                 "choice, and section 5.2 keeps the two as separate groups."),
    }

    # ---- 3. driving M0 bundles ---------------------------------------------
    print("hashing driving M0 bundles ...")
    bundles = {}
    base = "/opt/e5/runs/driving/wm_base.pt"
    if os.path.exists(base):
        bundles["base"] = {"path": base, "sha256": sha256_file(base)}
    for b in range(5):
        p = "/opt/e5/runs/bundles/bundle%d/wm_base.pt" % b
        if os.path.exists(p):
            import torch
            ck = torch.load(p, map_location="cpu")
            h = ck.get("train_hist", [])
            bundles["bundle%d" % b] = {
                "path": p,
                "sha256": sha256_file(p),
                "seed": ck.get("seed"),
                "n_train_episodes": ck.get("n_train_episodes"),
                "pred_first": h[0]["pred"] if h else None,
                "pred_last": h[-1]["pred"] if h else None,
            }
    M["driving_M0"] = bundles

    # ---- 4. audit panels ----------------------------------------------------
    print("hashing audit panels ...")
    panels = {}
    for nm in ("audit_panel.npz", "audit_panel_S.npz"):
        p = "/opt/e5/runs/driving/" + nm
        if os.path.exists(p):
            panels[nm] = {"path": p, "sha256": sha256_file(p),
                          "bytes": os.path.getsize(p)}
    # the pilot panels are the ones the variance study used; identical by construction
    M["audit_panels"] = panels
    M["audit_panel_derivation"] = {
        "N_panel": "collect('N', 4, seed0=90000)",
        "S_panel": "collect('S', 4, seed0=91000)",
        "class": "frozen independent audit, torch.no_grad, never calls finetune",
        "shared_across": "all methods, all bundles, all blocks",
    }

    # ---- 5. scenario config -------------------------------------------------
    print("hashing scenario definition ...")
    from e5_sumo_env import (ACCEL_HIGH, ACCEL_LOW, BEV_CHANNELS, BEV_RANGE_M,
                             BEV_SIZE, DT, EGO_HISTORY, EPISODE_STEPS, LANE_WIDTH,
                             VEH_LENGTH, VEH_WIDTH, Scenario, base_style, shift_style)

    def style_dict(s):
        return {"tau": s.tau, "speed_factor": s.speed_factor,
                "speed_dev": s.speed_dev, "yield_delay_steps": s.yield_delay_steps,
                "late_yield": s.late_yield}

    sc = Scenario()
    scen = {
        "generator_source_sha256": sha256_file("/mnt/h/E5/driving/e5_sumo_env.py"),
        "network": {"n_lanes": sc.n_lanes, "road_length": sc.road_length,
                    "speed_limit": sc.speed_limit, "ego_lane": sc.ego_lane},
        "traffic": {"n_neighbours_max": sc.n_neighbours,
                    "min_neighbours": sc.min_neighbours},
        "vehicle_type": {"accel": 2.6, "decel": 4.5, "length": VEH_LENGTH,
                         "minGap": 2.5, "sigma": 0.5,
                         "carFollowModel": "Krauss"},
        "style_N": style_dict(base_style()),
        "style_S": style_dict(shift_style()),
        "observation": {"bev_size": BEV_SIZE, "bev_channels": BEV_CHANNELS,
                        "bev_range_m": BEV_RANGE_M, "ego_history": EGO_HISTORY,
                        "lane_width": LANE_WIDTH, "veh_width": VEH_WIDTH},
        "control": {"dt_s": DT, "episode_steps": EPISODE_STEPS,
                    "accel_low": ACCEL_LOW, "accel_high": ACCEL_HIGH},
        "shift_scope": "neighbour car-following headway + reactive late-yield delay only; "
                       "road, vType dynamics, observation interface identical in N and S",
        "initial_state_rule": ("initial_state_spec(spec_id, episode_seed): seeded by "
                               "int.from_bytes(spec_id|episode_seed, 'little') % 2**31; "
                               "ego at uniform(2500,3000) m at uniform(0.75,0.95)*limit; "
                               "leader just ahead (gap 12-26 m under S, 22-55 m under N) "
                               "slower than ego; follower just behind; ambient traffic"),
        "S_changes_only": "NeighbourStyle - verified by construction, both styles built "
                          "from the same dataclass and asserted identical elsewhere",
    }
    scen["scenario_hash"] = sha256_text(json.dumps(scen, sort_keys=True))
    M["scenario_config"] = scen

    # ---- 5b. safety contract (section 6.1) ---------------------------------
    # Section 6.1 lists a "fixed safety contract" as a reason for using SUMO. It is
    # a property of the executed trajectory, evaluated offline from recorded
    # geometry, so freezing it does not disturb the scenario or the M0 hashes.
    print("freezing safety contract ...")
    from e5_safety_contract import GAP_MIN_M, TTC_MIN_S
    M["safety_contract"] = {
        "source_sha256": sha256_file("/mnt/h/E5/driving/e5_safety_contract.py"),
        "gap_min_m": GAP_MIN_M,
        "ttc_min_s": TTC_MIN_S,
        "clauses": ["min gap to same/adjacent-lane leader >= gap_min_m",
                    "gap / max(0, ego_speed - leader_speed) >= ttc_min_s while closing"],
        "evaluated_on": "recorded per-step geometry (gap, rel_speed, ego_speed, ego_accel)",
        "is_reward": False,
        "is_control_input": False,
        "scope_note": ("A violation means the ego entered a gap/time headway a deployed "
                       "system should not accept. It is NOT a crash model; SUMO's own "
                       "collision count is reported separately and any claim must say "
                       "which of the two it means."),
    }

    # ---- 6. environment ----------------------------------------------------
    print("collecting environment identity ...")
    def pin(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True,
                                  text=True).stdout.strip().splitlines()[0]
        except Exception:
            return None

    import torch
    import numpy
    M["environment"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": numpy.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "sumo": pin("/opt/e5/envs/ts/bin/sumo --version"),
        "sumo_home": os.environ.get("SUMO_HOME"),
        "os": platform.platform(),
        "kernel": platform.release(),
        "mujoco_py": pin("/opt/e5/envs/ts/bin/python -c 'import mujoco_py;print(mujoco_py.__version__)'"),
        "gym": pin("/opt/e5/envs/ts/bin/python -c 'import gym;print(gym.__version__)'"),
        "pip_freeze": "/mnt/h/E5/env-profile/pip-freeze-ts.txt",
        "conda_list": "/mnt/h/E5/env-profile/conda-list-ts.txt",
    }

    # ---- 7. analysis spec + seeds + stopping rule (status only) ------------
    M["analysis_spec"] = {
        "status": "preformal-2: sample size MEASURED; scale choice pending (analysis-spec.md section 7)",
        "independent_unit": "seed bundle (section 13)",
        "primary_effects": ["(E-F) on S", "(P-E) on S",
                            "(P-E) on post-S N retention audit"],
        "paired": True,
        "bootstrap_samples": 10000,
        "bootstrap_rng": "numpy default_rng(seed=20261008) - FIXED",
        "report_individual_bundle_values": True,
        "forbidden_as_replicates": ["episode", "planning candidate", "checkpoint",
                                    "state", "latent patch"],
    }
    M["stopping_rule"] = {
        "status": "preformal-2: runnable; depends only on the scale choice (stopping-rule.md section 7)",
        "principle": "fixed sample size decided BEFORE formal execution; never run "
                     "to significance",
        "early_stop": "only on execution failure (crash, corrupted artefact, "
                      "environment change), never on observed effect size",
        "fail_closed": "any scientific-execution dependency changing after freeze "
                       "invalidates the run; seeds from different source revisions "
                       "are never mixed",
    }

    # ---- write --------------------------------------------------------------
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(M, f, indent=2, default=str)

    lines = []
    lines.append("E5 FREEZE MANIFEST  (section 15)")
    lines.append("=" * 76)
    lines.append("version : %s" % M["identity"]["version"])
    lines.append("status  : %s" % M["identity"]["status"])
    lines.append("generated: %s" % M["identity"]["generated_utc"])
    lines.append("")
    lines.append("--- source trees ---")
    for k, v in M["source_trees"].items():
        lines.append("  %-24s %s  dirty=%s" % (k, v["commit"], v["worktree_dirty"]))
    lines.append("")
    lines.append("--- source checkpoint ---")
    sc_ = M["source_checkpoint"]
    lines.append("  sha256 : %s" % sc_["sha256"])
    lines.append("  config : %s" % sc_["hydra_yaml_sha256"])
    lines.append("  E5 predictor-only set: %d of %d params (%.2f%%)"
                 % (sc_["e5_predictor_only_params"], sc_["predictor_params"],
                    100 * sc_["e5_predictor_only_fraction"]))
    lines.append("")
    lines.append("--- driving M0 ---")
    for k, v in M["driving_M0"].items():
        extra = ""
        if v.get("pred_first") is not None:
            extra = "  pred %.6f->%.6f" % (v["pred_first"], v["pred_last"])
        lines.append("  %-10s %s%s" % (k, v["sha256"], extra))
    lines.append("")
    lines.append("--- audit panels ---")
    for k, v in M["audit_panels"].items():
        lines.append("  %-18s %s" % (k, v["sha256"]))
    lines.append("")
    lines.append("--- scenario config ---")
    lines.append("  scenario_hash : %s" % scen["scenario_hash"])
    lines.append("  generator     : %s" % scen["generator_source_sha256"])
    lines.append("")
    lines.append("--- safety contract (section 6.1) ---")
    sc2 = M["safety_contract"]
    lines.append("  gap_min_m     : %s" % sc2["gap_min_m"])
    lines.append("  ttc_min_s     : %s" % sc2["ttc_min_s"])
    lines.append("  source        : %s" % sc2["source_sha256"])
    lines.append("")
    lines.append("--- environment ---")
    for k in ("python", "torch", "torch_cuda", "numpy", "gpu", "sumo", "os"):
        lines.append("  %-12s %s" % (k, M["environment"].get(k)))
    lines.append("")
    lines.append("--- analysis spec ---")
    for k, v in M["analysis_spec"].items():
        lines.append("  %-32s %s" % (k, v))
    lines.append("")
    lines.append("--- stopping rule ---")
    for k, v in M["stopping_rule"].items():
        lines.append("  %-12s %s" % (k, v))
    with open(TXT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nwrote %s" % OUT)
    print("wrote %s" % TXT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
