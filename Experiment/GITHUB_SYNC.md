# Private GitHub project snapshot — 2026-09-20

E1/E2 charter_v1: COMPLETE, 15/15 accepted units; E1, E2small and E2large each have five seed bundles. Package validation and independent final raw-row audit passed. Writing is paused; current phase is WAITING_FOR_USER_OPTIMIZATION. E3 remains DEFERRED_LICENSE_UNVERIFIED. Later E3/E4 assessment and remote handoff documents are technical preparation; no local E3/E4 experiment completion is asserted.

Current technical entry points:

- [Final technical results](results/charter_v1/RESULTS.md)
- [Experiment handoff](results/charter_v1/EXPERIMENT_HANDOFF.md)
- [Completion manifest](results/charter_v1/completion_manifest.json)
- [Package validation](results/charter_v1/PACKAGE_VALIDATION.json)
- [Independent verification](results/charter_v1/INDEPENDENT_FINAL_VALIDATION.json)
- [Reproduction instructions](results/charter_v1/REPRODUCE.md)
- [Project state](.research/STATE.json)
- [E3/E4 remote engineering handoff](.research/experiment_only/remote_handoff/E3_E4_Test_Machine_Engineering_Handoff.md)

## Scope

This private branch includes source, frozen configuration/source snapshot, controlled workflow, accepted technical tables/figures/evidence/validation, literature registers and evidence notes, and existing drafts as already present. No manuscript was edited for this sync. Historical README/proposal status passages are preserved; use the technical reports above for current completion status.

Local `Experiment/runs/` is excluded: all raw runs, failed attempts, checkpoints and resource records remain intact on the original machine. The 16 formal attempts account for 8,410,121,524 logical artifact bytes in the final resource ledger. Their paths/hashes are provided in the artifact/checkpoint/retry indexes. The Git repository alone cannot perform the full raw-row audit: restore those exact files and verify their indexed SHA256 first. No data were deleted, substituted or uploaded to a new external storage service.

Also excluded: installed Python/Node environments, caches, downloaded literature PDFs and rendered pages, extracted download caches and redundant literature-processing backups. The shared library outside this Git root is not uploaded. Technical PDF plots are included. Existing small experiment workflow logs are included as execution evidence.

## Git history

Destination is the existing private AnXu-ITS/TIV_Continual_Driving_World_Models_Survey repository, branch `experiment-closeout-20260920`. Remote main at `6bb28e574f3523881371506822b46a2f85389bd4` contains independent README edits; local base is `3cdd0ce`. Main is preserved unchanged. This separate branch preserves the protected local manuscript bytes without silently discarding either version. No force push or automatic merge.

`.gitattributes` disables text conversion so recorded scientific and manuscript hashes survive checkout. Hash verification and snapshot inventory are in `.research/github_sync/`.
