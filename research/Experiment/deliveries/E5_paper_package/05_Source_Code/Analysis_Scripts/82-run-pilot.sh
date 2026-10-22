#!/usr/bin/env bash
# =============================================================================
# E5 : launch the section 12.2 variance pilot in parallel.
#
# Jobs: methods {F,E,P} x seed bundles {0,1,2}. Each job is an independent
# process so the wall time is dominated by one job rather than the sum, and a
# single failure cannot take the others down.
#
# Episode counts are deliberately small (12 per block). The purpose is to
# estimate VARIANCE, not to estimate the effect: a variance estimate needs many
# independent units, whereas an effect estimate needs many episodes per unit.
# Using the pilot to decide the final scale is exactly what section 12.2 asks.
# =============================================================================
set -uo pipefail

PY=/opt/e5/envs/ts/bin/python
PILOT=/mnt/h/E5/driving/81-variance-pilot.py
LOG=/mnt/h/E5/logs
OUT=/opt/e5/runs/pilot
EPS="${1:-12}"
BUNDLES="${2:-0 1 2}"

mkdir -p "${OUT}"
echo "methods F,E,P   bundles: ${BUNDLES}   episodes/block: ${EPS}"
echo

launched=0
for b in ${BUNDLES}; do
  for m in F E P; do
    setsid nohup "${PY}" "${PILOT}" --method "${m}" --bundle "${b}" \
        --episodes "${EPS}" > "${LOG}/pilot-${m}-b${b}.log" 2>&1 &
    launched=$((launched + 1))
  done
done
echo "launched ${launched} jobs"

# Wait for completion, watching so the run is observed rather than assumed.
DEADLINE=$(( $(date +%s) + 5400 ))
while :; do
  sleep 30
  alive=$(pgrep -fc 81-variance-pilot.py 2>/dev/null || true)
  [ -z "${alive}" ] && alive=0
  done_n=$(ls "${OUT}"/pilot_*_bundle*.json 2>/dev/null | wc -l)
  printf '[watch] %s alive=%s done=%s/%s\n' "$(date +%H:%M:%S)" "${alive}" "${done_n}" "${launched}"
  if [ "${alive}" -eq 0 ]; then echo "[watch] all jobs exited"; break; fi
  if [ "$(date +%s)" -gt "${DEADLINE}" ]; then echo "[watch] deadline"; break; fi
done

echo
echo "=== results ==="
for f in "${OUT}"/pilot_*_bundle*.json; do
  [ -s "$f" ] || continue
  "${PY}" - "$f" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  {d['method']} bundle{d['bundle']}: R_N(pred)={d['R_N_pred']:+.6f} "
      f"R_N(geo)={d['R_N_geo']:+.6f} transfer_S={d['transfer_S_pred']:+.6f} "
      f"return_N={d['return_N_pred']:+.6f} adapt={d['adapt_calls']}")
PY
done
echo
echo "file count: $(ls "${OUT}"/pilot_*_bundle*.json 2>/dev/null | wc -l)"
