#!/usr/bin/env bash
# =============================================================================
# E5 : launch variance pilot v2 in parallel, on the CORRECTED harness.
#
# Jobs: methods {F,E,P} x seed bundles {0..4}. Five bundles rather than three,
# because section 12.2's proposal is five and the whole point of the pilot is to
# judge whether that proposal is adequate - judging it from three would be
# answering a different question.
#
# Each job is an independent process, so wall time is one job rather than the sum,
# and a single failure cannot take the others down.
#
# Jobs that fail leave no JSON, which the final count makes visible: the pilot
# reports its own completeness rather than assuming it.
# =============================================================================
set -uo pipefail

PY=/opt/e5/envs/ts/bin/python
RUN=/mnt/h/E5/driving/98-pilot-v2-runner.py
LOG=/mnt/h/E5/logs
OUT=/opt/e5/runs/pilot2
EPS="${1:-12}"
BUNDLES="${2:-0 1 2 3 4}"
POLICY="${3:-planner}"

mkdir -p "${OUT}"
echo "methods F,E,P   bundles: ${BUNDLES}   episodes/block: ${EPS}   policy: ${POLICY}"
echo

launched=0
for b in ${BUNDLES}; do
  for m in F E P; do
    setsid nohup "${PY}" "${RUN}" --method "${m}" --bundle "${b}" \
        --episodes "${EPS}" --policy "${POLICY}" \
        > "${LOG}/pilot2-${m}-b${b}.log" 2>&1 &
    launched=$((launched + 1))
  done
done
echo "launched ${launched} jobs"

DEADLINE=$(( $(date +%s) + 10800 ))
while :; do
  sleep 45
  alive=$(pgrep -fc 98-pilot-v2-runner.py 2>/dev/null || true)
  [ -z "${alive}" ] && alive=0
  done_n=$(ls "${OUT}"/*_bundle*.json 2>/dev/null | wc -l)
  printf '[watch] %s alive=%s done=%s/%s\n' "$(date +%H:%M:%S)" "${alive}" "${done_n}" "${launched}"
  if [ "${alive}" -eq 0 ]; then echo "[watch] all jobs exited"; break; fi
  if [ "$(date +%s)" -gt "${DEADLINE}" ]; then echo "[watch] deadline"; break; fi
done

echo
echo "=== per-job outcome ==="
for b in ${BUNDLES}; do
  for m in F E P; do
    f="${OUT}/pilot2_${m}_bundle$(printf '%02d' $b).json"
    if [ -s "$f" ]; then
      "${PY}" - "$f" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  {d['method']} b{d['bundle']}: R_N(pred)={d['R_N_pred']:+.6f} "
      f"R_N(geo)={d['R_N_geo']:+.6f} transfer_S={d['transfer_S_pred']:+.6f} "
      f"adapt={d['adapt_calls']} wall={d['wall_s']:.0f}s")
PY
    else
      echo "  ${m} b${b}: NO OUTPUT (job failed) - see ${LOG}/pilot2-${m}-b${b}.log"
    fi
  done
done
echo
echo "complete: $(ls "${OUT}"/*_bundle*.json 2>/dev/null | wc -l)/${launched}"
