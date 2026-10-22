#!/usr/bin/env bash
# =============================================================================
# E5 PROBE OVERLAY (formal-1)
#
# Runs the F and E arms of every bundle with the ONLINE PAIRED PREDICTION PROBE
# enabled, writing to a SEPARATE directory so it cannot interfere with the main
# matrix's outputs.
#
# WHY THIS IS SEPARATE
# The main matrix stays lean so its 69 cells complete quickly. The probe adds a second
# forward pass per step and is only needed for the E-vs-F question, so it is run as an
# overlay over F and E across ALL bundles - the user's condition 1 asks for evidence
# that episodic adaptation's immediate benefit is actually measured, and a single
# bundle would not be enough to state that as a property of the design.
#
# The probe measures, at every step, the one-step-ahead latent prediction error of the
# method's CURRENT predictor against a FROZEN reference predictor, on the SAME observed
# transition. That within-rollout pairing is what isolates adaptation from the
# distribution shift caused by the two policies diverging.
#
# Resumable and self-reporting, like the main launcher.
# =============================================================================
set -uo pipefail

PY=/opt/e5/envs/ts/bin/python
RUN=/mnt/h/E5/driving/103-formal-runner.py
LOG=/mnt/h/E5/logs/formal1_probe
OUT=/opt/e5/runs/formal1_probe
RUNDIR="${OUT}/.pids"
EPS="${1:-12}"
WAVE="${2:-6}"
NBUNDLE="${3:-23}"
TAG="probe"

mkdir -p "${OUT}" "${LOG}" "${RUNDIR}"
TOTAL=$(( NBUNDLE * 2 ))          # F and E only

count_running() {
  local n=0 pid
  for pf in "${RUNDIR}"/*.pid; do
    [ -e "${pf}" ] || continue
    pid=$(cat "${pf}" 2>/dev/null || echo "")
    if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
      n=$((n + 1))
    else
      rm -f "${pf}"
    fi
  done
  echo "${n}"
}

echo "probe overlay : bundles 0..$((NBUNDLE-1)) x methods F,E = ${TOTAL} cells"
echo "episodes/block=${EPS}  wave=${WAVE}  output=${OUT}"
echo

launched=0
skipped=0
for (( b=0; b<NBUNDLE; b++ )); do
  for m in F E; do
    f="${OUT}/${TAG}_${m}_bundle$(printf '%02d' ${b}).json"
    if [ -s "${f}" ]; then skipped=$((skipped + 1)); continue; fi
    while :; do
      r=$(count_running)
      [ "${r}" -lt "${WAVE}" ] && break
      sleep 10
    done
    setsid nohup "${PY}" "${RUN}" --method "${m}" --bundle "${b}" \
        --episodes "${EPS}" --probe --out "${OUT}" \
        > "${LOG}/${m}-b${b}.log" 2>&1 &
    echo $! > "${RUNDIR}/${m}-${b}.pid"
    launched=$((launched + 1))
    sleep 2
  done
done
echo "launched ${launched} probe cells, skipped ${skipped} already complete"

DEADLINE=$(( $(date +%s) + 21600 ))
while :; do
  sleep 60
  alive=$(count_running)
  done_n=$(ls "${OUT}"/${TAG}_*_bundle*.json 2>/dev/null | wc -l)
  printf '[probe] %s running=%s complete=%s/%s\n' \
      "$(date +%H:%M:%S)" "${alive}" "${done_n}" "${TOTAL}"
  if [ "${alive}" -eq 0 ]; then echo "[probe] all cells exited"; break; fi
  if [ "$(date +%s)" -gt "${DEADLINE}" ]; then echo "[probe] deadline reached"; break; fi
done

echo
echo "=== probe completeness ==="
done_n=$(ls "${OUT}"/${TAG}_*_bundle*.json 2>/dev/null | wc -l)
echo "  complete: ${done_n}/${TOTAL}"
if [ "${done_n}" -ne "${TOTAL}" ]; then
  echo "  MISSING:"
  for (( b=0; b<NBUNDLE; b++ )); do
    for m in F E; do
      f="${OUT}/${TAG}_${m}_bundle$(printf '%02d' ${b}).json"
      [ -s "${f}" ] || echo "    ${m} bundle${b}   log: ${LOG}/${m}-b${b}.log"
    done
  done
fi
