#!/usr/bin/env bash
# =============================================================================
# E5 FORMAL MATRIX LAUNCHER (formal-1)  -- resumable, self-reporting
#
# 23 bundles x 3 methods = 69 cells.
#
# WHY IT IS RESUMABLE
# The runner writes atomically (tmp + os.replace), so a killed cell leaves NO partial
# JSON. "Output file exists and is non-empty" is therefore a valid completion test,
# and an interrupted run continues instead of starting over. This matters: the matrix
# is long enough that an interruption is likely.
#
# WHY IT TRACKS PIDs IN FILES RATHER THAN USING pgrep
# A first version used `pgrep -fc 103-formal-runner.py` to throttle concurrency. The
# launcher's OWN command line contains that string, so pgrep matched the launcher too
# and returned TWO pids. `[ "2\n..." -ge 12 ]` then failed with
#     [: 0\n0: integer expression expected
# and the throttle became unreliable. PIDs written to files are unambiguous and cannot
# match the launcher.
#
# It reports its own completeness and lists every missing cell with its log path. It
# never presents a summary that silently omits failures.
# =============================================================================
set -uo pipefail

PY=/opt/e5/envs/ts/bin/python
RUN=/mnt/h/E5/driving/103-formal-runner.py
LOG=/mnt/h/E5/logs/formal1
OUT=/opt/e5/runs/formal1
RUNDIR=/opt/e5/runs/formal1/.pids
EPS="${1:-12}"
WAVE="${2:-12}"
NBUNDLE="${3:-23}"
PROBE="${4:-0}"
TAG="${5:-formal1}"

mkdir -p "${OUT}" "${LOG}" "${RUNDIR}"
TOTAL=$(( NBUNDLE * 3 ))

probe_flag=""
[ "${PROBE}" = "1" ] && probe_flag="--probe"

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

echo "${TAG} : bundles 0..$((NBUNDLE-1)) x methods F,E,P = ${TOTAL} cells"
echo "episodes/block=${EPS}  wave=${WAVE}  probe=${PROBE}"
echo

launched=0
skipped=0
for (( b=0; b<NBUNDLE; b++ )); do
  for m in F E P; do
    f="${OUT}/${TAG}_${m}_bundle$(printf '%02d' ${b}).json"
    if [ -s "${f}" ]; then skipped=$((skipped + 1)); continue; fi
    while :; do
      r=$(count_running)
      [ "${r}" -lt "${WAVE}" ] && break
      sleep 10
    done
    setsid nohup "${PY}" "${RUN}" --method "${m}" --bundle "${b}" \
        --episodes "${EPS}" ${probe_flag} \
        > "${LOG}/${m}-b${b}.log" 2>&1 &
    echo $! > "${RUNDIR}/${m}-${b}.pid"
    launched=$((launched + 1))
    sleep 2
  done
done
echo "launched ${launched} cells, skipped ${skipped} already complete"

DEADLINE=$(( $(date +%s) + 43200 ))
while :; do
  sleep 60
  alive=$(count_running)
  done_n=$(ls "${OUT}"/${TAG}_*_bundle*.json 2>/dev/null | wc -l)
  printf '[watch] %s running=%s complete=%s/%s\n' \
      "$(date +%H:%M:%S)" "${alive}" "${done_n}" "${TOTAL}"
  if [ "${alive}" -eq 0 ]; then echo "[watch] all cells exited"; break; fi
  if [ "$(date +%s)" -gt "${DEADLINE}" ]; then echo "[watch] deadline reached"; break; fi
done

echo
echo "=== completeness ==="
done_n=$(ls "${OUT}"/${TAG}_*_bundle*.json 2>/dev/null | wc -l)
echo "  complete cells: ${done_n}/${TOTAL}"
if [ "${done_n}" -ne "${TOTAL}" ]; then
  echo "  MISSING:"
  for (( b=0; b<NBUNDLE; b++ )); do
    for m in F E P; do
      f="${OUT}/${TAG}_${m}_bundle$(printf '%02d' ${b}).json"
      [ -s "${f}" ] || echo "    ${m} bundle${b}   log: ${LOG}/${m}-b${b}.log"
    done
  done
fi
echo
echo "  The matrix is analysed ONLY if complete. A partial matrix is re-run, not"
echo "  analysed with the missing cells quietly dropped."
