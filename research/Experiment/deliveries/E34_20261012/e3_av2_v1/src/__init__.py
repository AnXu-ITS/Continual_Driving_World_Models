"""E3_AV2_v1: continual adaptation and retention of an AV2 prediction component.

Public surface
--------------
``config``       resolved executable configuration (protocol section 14 -> code)
``geometry``     rigid focal-frame transforms (section 5.1)
``inventory``    scenario inventory and eligibility bookkeeping (sections 2.3, 4.3)
``splits``       roles, provenance groups, leak guards (sections 3, 4)
``dataset``      fixed tensor preprocessing + torch datasets (sections 5.1, 5.2, 7.1)
``model``        map-conditioned multi-agent backbone (section 5.3)
``replay``       byte-budgeted FIFO / Reservoir caches (sections 6, 7)
``train``        M0 pretraining and stagewise continual updates (section 6)
``evaluate``     frozen-panel evaluation rows (sections 8, 12)
``metrics``      metre-space metric primitives (section 8.1)
``statistics``   aggregation, forgetting, recovery curves, bootstrap (sections 8, 9)
``synthetic``    AV2-shaped fixtures used by tests and by the synthetic dev run

This package never writes experiment prose: ``writing_authorized`` is False
(``WORKFLOW_CONTROL.json``) and every entry point calls
:func:`src.config.guard_writing_disabled`.
"""

from __future__ import annotations

__all__ = [
    "config",
    "geometry",
    "inventory",
    "splits",
    "dataset",
    "model",
    "replay",
    "train",
    "evaluate",
    "metrics",
    "statistics",
    "synthetic",
]

__version__ = "0.1.0-dev"
EXPERIMENT_ID = "E3_AV2_v1"
PROTOCOL_ID = "E3-AV2-DESIGN-v1.0"
