#!/usr/bin/env bash
# =============================================================================
# E5 : train the five independent driving M0 checkpoints.
#
# Design section 12.2 asks for "5 independent driving M0 / run seed bundles", and
# section 15 requires "driving M0 hashes" to be frozen before formal execution.
# Section 13 is explicit that the seed bundle is the independent statistical unit,
# so these five models are the five units of replication -- not five evaluation
# repeats of one model.
#
# Each bundle trains from a different seed, so the predictor initialisation and
# the batch order both differ. The encoder is frozen and untrained in every
# bundle, which is what makes the bundles comparable: section 3.3's requirement
# that the representation coordinates do not drift holds within a bundle, and the
# frozen encoder is identical across bundles by construction rather than by luck.
#
# Small episode counts here are deliberate: this is a scale-freeze pilot to obtain
# bundle-level variance, not the formal run.
# =============================================================================
set -uo pipefail

PY=/opt/e5/envs/ts/bin/python
TRAIN=/mnt/h/E5/driving/train_base_wm.py
LOG=/mnt/h/E5/logs
OUT=/opt/e5/runs/bundles
N_TRAIN="${1:-16}"
N_AUDIT="${2:-4}"
EPOCHS="${3:-3}"
BUNDLES="${4:-0 1 2 3 4}"

mkdir -p "${OUT}"
echo "bundles: ${BUNDLES}   train eps: ${N_TRAIN}   epochs: ${EPOCHS}"
echo

launched=0
for b in ${BUNDLES}; do
  d="${OUT}/bundle${b}"
  mkdir -p "${d}"
  # seed = 1000 + b so the bundle index is recoverable from the seed
  setsid nohup "${PY}" "${TRAIN}" --n-train "${N_TRAIN}" --n-audit "${N_AUDIT}" \
      --epochs "${EPOCHS}" --seed "$((1000 + b))" --out "${d}" \
      > "${LOG}/bundle${b}-train.log" 2>&1 &
  launched=$((launched + 1))
done
echo "launched ${launched} training jobs"

DEADLINE=$(( $(date +%s) + 5400 ))
while :; do
  sleep 30
  alive=$(pgrep -fc train_base_wm.py 2>/dev/null || true)
  [ -z "${alive}" ] && alive=0
  done_n=$(ls "${OUT}"/bundle*/wm_base.pt 2>/dev/null | wc -l)
  printf '[watch] %s alive=%s checkpoints=%s/%s\n' "$(date +%H:%M:%S)" "${alive}" "${done_n}" "${launched}"
  if [ "${alive}" -eq 0 ]; then echo "[watch] all training jobs exited"; break; fi
  if [ "$(date +%s)" -gt "${DEADLINE}" ]; then echo "[watch] deadline"; break; fi
done

echo
echo "=== checkpoints ==="
for b in ${BUNDLES}; do
  f="${OUT}/bundle${b}/wm_base.pt"
  if [ -s "$f" ]; then
    s=$("${PY}" - "$f" <<'PY'
import json, sys, torch
ck = torch.load(sys.argv[1], map_location="cpu")
h = ck.get("train_hist", [])
first = h[0]["pred"] if h else float("nan")
last = h[-1]["pred"] if h else float("nan")
print(f"pred {first:.6f}->{last:.6f}")
PY
)
    printf '  bundle%d  %s  sha256=%s\n' "$b" "$s" "$(sha256sum "$f" | cut -c1-16)"
  else
    printf '  bundle%d  MISSING\n' "$b"
  fi
done
