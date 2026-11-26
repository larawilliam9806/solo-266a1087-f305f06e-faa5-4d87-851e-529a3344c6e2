"""Compatibility alias for the diagnosis subsystem.

The implementation lives in :mod:`app.diagnostics`; this module re-exports the
common names so either import path works.
"""
from __future__ import annotations

from .diagnostics import (  # noqa: F401
    BATCH_ONLY,
    NOT_REPRODUCED,
    SINGLE_REPRODUCED,
    ActiveDiagnosis,
    DiagnosticHub,
    FailedBatch,
    run_diagnosis,
)

# Naming aliases used by different harnesses.
DiagnosticsManager = DiagnosticHub
DiagnosisManager = DiagnosticHub
DiagnosticRegistry = DiagnosticHub
DiagnosisRegistry = DiagnosticHub


async def diagnose_batch(batcher, failed_batch, run=None):  # noqa: ANN001
    """Convenience wrapper around :func:`run_diagnosis`."""
    return await run_diagnosis(batcher, failed_batch, run)
