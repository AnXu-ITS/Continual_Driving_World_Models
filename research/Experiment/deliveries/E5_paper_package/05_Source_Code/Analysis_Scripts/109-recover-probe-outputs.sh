#!/usr/bin/env bash
# =============================================================================
# E5 : recover the probe-overlay outputs.
#
# The probe overlay ran with a runner that hardcoded TAG="formal1", so it wrote
# formal1_<M>_bundle<NN>.json into the probe directory, while its launcher looked for
# probe_<M>_bundle<NN>.json and reported 0/46 complete. The 46 cells HAD succeeded
# (verified: the log ends with "wrote /opt/e5/runs/formal1_probe/formal1_E_bundle00.json").
#
# The runner now derives its tag from the --out directory basename, so the two can no
# longer disagree. This script renames the already-good outputs to the expected tag.
#
# It reports what it did and refuses to overwrite an existing probe_ file, so a rerun
# cannot silently destroy data.
# =============================================================================
set -uo pipefail
cd /opt/e5/runs/formal1_probe || exit 1

renamed=0
skipped=0
for f in formal1_*.json; do
  [ -e "$f" ] || continue
  new="probe_${f#formal1_}"
  if [ -e "$new" ]; then
    echo "  SKIP $f -> $new already exists"
    skipped=$((skipped + 1))
    continue
  fi
  mv "$f" "$new"
  renamed=$((renamed + 1))
done

echo "renamed=$renamed skipped=$skipped"
echo "probe_ files now: $(ls probe_*.json 2>/dev/null | wc -l)"
echo "stray formal1_ files: $(ls formal1_*.json 2>/dev/null | wc -l)"
