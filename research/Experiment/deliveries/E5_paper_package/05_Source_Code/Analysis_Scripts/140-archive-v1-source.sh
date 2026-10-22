#!/usr/bin/env bash
# =============================================================================
# E5 : archive the v1 source revision as READ-ONLY, before any v2 development.
#
# WHY THIS IS FIRST
# The instruction requires that the original E5 v1 be preserved so that no later edit
# can silently change what was run. Source is the most fragile part of that: the results
# in /opt/e5/runs/formal1 are inert JSON, but the CODE that produced them is a live,
# editable tree. Archiving it first means the v1 implementation can always be
# reconstructed and re-run, and that v2 development cannot overwrite the evidence.
#
# It also copies the CURRENT working tree rather than a git commit, because the working
# tree carries the diagnostic edits made during the audit (the planner debug fields) and
# the earlier harness fixes. What was actually executed is the working tree, so that is
# what is preserved.
#
# READ-ONLY is enforced with chmod, and the script verifies it.
# =============================================================================
set -uo pipefail

SRC=/mnt/h/E5/driving
DST=/opt/e5/archive/e5_v1_source
MAN=/opt/e5/archive/e5_v1_source_MANIFEST.txt

mkdir -p "$(dirname "${DST}")"
rm -rf "${DST}"
mkdir -p "${DST}"
cp -a "${SRC}"/. "${DST}"/

# remove any stray caches so the archive is only source
find "${DST}" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

chmod -R a-w "${DST}"

{
  echo "E5 v1 SOURCE ARCHIVE (read-only)"
  echo "generated: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "source   : ${SRC}"
  echo "archive  : ${DST}"
  echo
  echo "sha256 of every archived file:"
  ( cd "${DST}" && find . -type f | sort | while read -r f; do
      printf '%s  %s\n' "$(sha256sum "$f" | cut -d' ' -f1)" "${f#./}"
    done )
} > "${MAN}"

echo "archived $(find "${DST}" -type f | wc -l) files"
echo "manifest: ${MAN}"
echo
echo "--- write-protection check (attempt to append to a file) ---"
if ( echo x >> "${DST}/e5_world_model.py" ) 2>/dev/null; then
  echo "  FAIL: archive is still writable"
else
  echo "  OK: archive is read-only"
fi
echo
echo "--- key v1 source hashes (for the v2 protocol) ---"
for f in e5_world_model.py e5_sumo_env.py verify_ep_lifecycle.py train_base_wm.py e5_safety_contract.py; do
  if [ -f "${DST}/${f}" ]; then
    printf '  %-28s %s\n' "${f}" "$(sha256sum "${DST}/${f}" | cut -c1-16)"
  fi
done
echo
echo "--- formal results left untouched ---"
ls -d /opt/e5/runs/formal1 /opt/e5/runs/formal1_probe /opt/e5/runs/formal1_timing 2>/dev/null
