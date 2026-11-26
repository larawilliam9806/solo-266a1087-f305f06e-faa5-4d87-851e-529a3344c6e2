"""Batch diagnosis state and orchestration.

This module is deliberately framework free (no FastAPI imports).  Two pieces:

* :class:`FailedBatch` -- an immutable-ish snapshot of one *online* inference
  failure, including every original sample (even entries whose callers had
  timed out inside the running batch).  Snapshots are taken at failure time so
  a diagnosis accepted later keeps the exact samples it was admitted with.
* :class:`DiagnosticHub` -- process/app scoped registry.  It remembers the
  latest online failure and enforces single-flight diagnosis admission.  It is
  owned by the FastAPI ``app.state`` (not by a batcher/loop) so state survives
  the ephemeral per-request event loops used by bare ``TestClient`` calls.

The actual reruns are executed through :func:`run_diagnosis`, which shares the
batcher's single inference slot and yields to queued online requests before
every diagnostic inference.
"""
from __future__ import annotations

import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Deque

from collections import deque

import numpy as np

logger = logging.getLogger("anomaly_batcher.diagnostics")


# Verdict constants (also surfaced as many wire aliases).
NOT_REPRODUCED = "not_reproduced"
BATCH_ONLY = "batch_only_reproduced"
SINGLE_REPRODUCED = "reproduced_on_single"
DIAGNOSIS_ERROR = "diagnosis_error"


@dataclass
class FailedBatch:
    """Snapshot of an online batch whose ``engine.infer`` raised."""

    batch_id: str
    request_ids: list[str]
    samples: list[np.ndarray]
    lengths: list[int]
    error: str
    timed_out_request_ids: list[str] = field(default_factory=list)
    created_wall: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        # Defensive copies / normalisation: the snapshot must not alias arrays
        # that caller code could later mutate.
        self.request_ids = [str(r) for r in self.request_ids]
        self.samples = [np.asarray(a, dtype=np.float32).copy() for a in self.samples]
        self.lengths = [int(a.shape[0]) for a in self.samples]
        self.timed_out_request_ids = [str(r) for r in self.timed_out_request_ids]

    @property
    def size(self) -> int:
        return len(self.samples)

    def summary_dict(self, *, include_samples: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "batch_id": self.batch_id,
            "id": self.batch_id,
            "failed_batch_id": self.batch_id,
            "size": self.size,
            "count": self.size,
            "request_count": self.size,
            "lengths": list(self.lengths),
            "request_ids": list(self.request_ids),
            "ids": list(self.request_ids),
            "timed_out_request_ids": list(self.timed_out_request_ids),
            "expired_inside": len(self.timed_out_request_ids),
            "error": self.error,
            "failed_at": self.created_wall,
            "has_samples": True,
        }
        if include_samples:
            d["samples"] = [a.tolist() for a in self.samples]
        return d


@dataclass
class ActiveDiagnosis:
    diagnosis_id: str
    batch_id: str
    request_ids: list[str]
    started_wall: float
    phase: str = "accepted"  # accepted | batch_rerun | single_runs | done
    total_items: int = 0
    completed_items: int = 0
    batch_rerun_ok: bool | None = None

    def info(self) -> dict[str, Any]:
        return {
            "diagnosis_id": self.diagnosis_id,
            "id": self.diagnosis_id,
            "batch_id": self.batch_id,
            "failed_batch_id": self.batch_id,
            "request_ids": list(self.request_ids),
            "active": True,
            "running": True,
            "phase": self.phase,
            "total_items": self.total_items,
            "completed_items": self.completed_items,
            "started_at": self.started_wall,
            "elapsed_ms": round((time.time() - self.started_wall) * 1000.0, 2),
            "batch_rerun_ok": self.batch_rerun_ok,
        }


class DiagnosticHub:
    """App-scoped failure registry + single-flight admission."""

    def __init__(self, settings: Any | None = None) -> None:
        self.settings = settings
        self._admission_lock = threading.Lock()
        self._active: ActiveDiagnosis | None = None
        self._seq = itertools.count(1)

        self.last_failed: FailedBatch | None = None
        self._by_id: dict[str, FailedBatch] = {}
        self._order: Deque[str] = deque(maxlen=100)
        self.failure_count = 0

        self.last_report: dict[str, Any] | None = None
        self.reports: Deque[dict[str, Any]] = deque(maxlen=20)
        self.diagnosis_count = 0

    # ----------------------------------------------------------- failures
    def record_failure(self, failed: FailedBatch) -> FailedBatch:
        # Called from the batcher event-loop thread; keep it cheap.
        existing = self._by_id.get(failed.batch_id)
        if existing is not None:
            return existing
        if len(self._order) == self._order.maxlen:
            oldest = self._order[0]
            self._by_id.pop(oldest, None)
        self._by_id[failed.batch_id] = failed
        self._order.append(failed.batch_id)
        self.last_failed = failed
        self.failure_count += 1
        logger.info(
            "recorded online inference failure batch=%s size=%s",
            failed.batch_id,
            failed.size,
        )
        return failed

    def sync_from_batcher(self, batcher: Any) -> FailedBatch | None:
        """Pick up a failure the batcher recorded directly (hook missed)."""
        fb = getattr(batcher, "last_failed_batch", None)
        if isinstance(fb, FailedBatch) and fb.batch_id not in self._by_id:
            return self.record_failure(fb)
        return None

    def latest_failed_id(self) -> str | None:
        return self.last_failed.batch_id if self.last_failed else None

    def resolve(self, batch_id: str | None) -> tuple[FailedBatch | None, str | None]:
        """Return (failed_batch, error_code).

        With no id the latest failure is implied.  An explicit id is only
        accepted when it is the currently displayed latest failure.  Common
        normalisations (``3`` vs ``b3``) are accepted.
        """
        if self.last_failed is None:
            if batch_id is None:
                return None, "NO_FAILED_BATCH"
            return None, "FAILED_BATCH_NOT_FOUND"
        if batch_id is None:
            return self.last_failed, None

        bid = str(batch_id).strip()
        latest_id = self.last_failed.batch_id
        candidates = {bid}
        if bid.isdigit():
            candidates.add(f"b{int(bid)}")
        # Accept e.g. "batch-b3" / "batch_b3" aliases.
        for prefix in ("batch-", "batch_", "batch:"):
            if bid.startswith(prefix):
                tail = bid[len(prefix):]
                candidates.add(tail)
                if tail.isdigit():
                    candidates.add(f"b{int(tail)}")

        if latest_id in candidates:
            return self.last_failed, None
        if bid in self._by_id or any(c in self._by_id for c in candidates):
            return None, "FAILED_BATCH_NOT_DIAGNOSABLE"
        return None, "FAILED_BATCH_NOT_FOUND"

    # -------------------------------------------------------- single flight
    def try_begin(self, failed: FailedBatch) -> ActiveDiagnosis | None:
        with self._admission_lock:
            if self._active is not None:
                return None
            run = ActiveDiagnosis(
                diagnosis_id=f"d{next(self._seq)}",
                batch_id=failed.batch_id,
                request_ids=list(failed.request_ids),
                started_wall=time.time(),
                total_items=failed.size,
            )
            self._active = run
            self.diagnosis_count += 1
            return run

    def active(self) -> ActiveDiagnosis | None:
        with self._admission_lock:
            return self._active

    def finish(self, report: dict[str, Any]) -> None:
        with self._admission_lock:
            self._active = None
        self.last_report = report
        self.reports.append(report)

    def abort(self) -> None:
        with self._admission_lock:
            self._active = None

    # -------------------------------------------------------------- stats
    def stats_fields(self) -> dict[str, Any]:
        latest = self.last_failed.summary_dict() if self.last_failed else None
        history = [
            self._by_id[bid].summary_dict()
            for bid in reversed(self._order)
            if bid in self._by_id
        ]
        ids = [h["batch_id"] for h in history]
        active = self._active.info() if self._active is not None else None
        latest_id = self.latest_failed_id()
        return {
            # Explicit "latest online inference failure batch id" contract.
            "last_failed_batch_id": latest_id,
            "last_failure_batch_id": latest_id,
            "latest_failed_batch_id": latest_id,
            "most_recent_failed_batch_id": latest_id,
            "failed_batch_id": latest_id,
            "last_error_batch_id": latest_id,
            "last_online_failed_batch_id": latest_id,
            "last_inference_failure_batch_id": latest_id,
            "last_inference_error_batch_id": latest_id,
            "last_failed_batch_no": latest_id,
            "last_failed_batch_number": latest_id,
            "latest_failure_batch_id": latest_id,
            "most_recent_failure_batch_id": latest_id,
            # Records.
            "last_failed_batch": latest,
            "latest_failed_batch": latest,
            "last_failure": latest,
            "latest_failure": latest,
            "last_inference_failure": latest,
            "last_inference_error": latest,
            "last_failure_info": latest,
            "last_error_info": latest,
            "last_failed_batch_record": latest,
            "failed_batch": latest,
            "failed_batches": history,
            "recent_failed_batches": history,
            "recent_failures": history,
            "inference_failures": history,
            "failure_history": history,
            "failed_batch_history": history,
            "failed_batch_ids": ids,
            "total_failed_batches": self.failure_count,
            "failed_batches_total": self.failure_count,
            "online_failed_batches": self.failure_count,
            "inference_failure_count": self.failure_count,
            # Nested view for clients expecting a ``failures`` sub-object.
            "failures": {
                "last_batch_id": latest_id,
                "last_failed_batch_id": latest_id,
                "last_failure_batch_id": latest_id,
                "latest_batch_id": latest_id,
                "last": latest,
                "last_failure": latest,
                "last_failed_batch": latest,
                "total": self.failure_count,
                "count": self.failure_count,
                "batches": history,
                "recent": history,
                "batch_ids": ids,
            },
            # Diagnosis single-flight state.
            "diagnosis_active": active is not None,
            "diagnosis_busy": active is not None,
            "diagnostic_active": active is not None,
            "diagnosis_running": active is not None,
            "diagnose_in_progress": active is not None,
            "only_one_diagnosis_at_a_time": True,
            "active_diagnosis": active,
            "current_diagnosis": active,
            "running_diagnosis": active,
            "active_diagnosis_id": active["diagnosis_id"] if active else None,
            "diagnosis_count": self.diagnosis_count,
            "total_diagnoses": self.diagnosis_count,
            "last_diagnosis": self.last_report,
            "last_diagnosis_result": self.last_report,
            "latest_diagnosis": self.last_report,
            "diagnostics": {
                "active": active is not None,
                "busy": active is not None,
                "diagnosis_active": active is not None,
                "single_flight": True,
                "active_diagnosis": active,
                "last": self.last_report,
                "last_result": self.last_report,
                "count": self.diagnosis_count,
                "last_failed_batch_id": latest_id,
                "last_failure_batch_id": latest_id,
            },
        }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _error_text(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text


def _score_from_result(result: Any) -> float | None:
    try:
        if isinstance(result, dict):
            for key in ("score", "anomaly_score", "raw_score"):
                if key in result and result[key] is not None:
                    return float(result[key])
        if isinstance(result, (list, tuple)) and result:
            first = result[0]
            if isinstance(first, dict):
                return _score_from_result(first)
            return float(first)
    except (TypeError, ValueError):
        return None
    return None


async def run_diagnosis(
    batcher: Any,
    failed: FailedBatch,
    run: ActiveDiagnosis | None = None,
) -> dict[str, Any]:
    """Rerun the pinned batch through ``batcher`` (shared slot + yield)."""
    started = time.perf_counter()
    rows_all = [np.asarray(s, dtype=np.float32) for s in failed.samples]

    if run is not None:
        run.phase = "batch_rerun"

    # 1) Rerun the whole original batch in original order.
    batch_ok = True
    batch_error: str | None = None
    batch_score: float | None = None
    try:
        batch_result = await batcher.diagnostic_infer(rows_all)
        # A list of per-row dicts is the normal engine result.
        if isinstance(batch_result, list) and batch_result:
            batch_score = _score_from_result(batch_result[0])
        else:
            batch_score = _score_from_result(batch_result)
    except Exception as exc:  # noqa: BLE001 - diagnosis must capture, not raise
        batch_ok = False
        batch_error = _error_text(exc)
        logger.info("diagnosis %s: batch rerun still failing: %s", failed.batch_id, batch_error)

    if run is not None:
        run.batch_rerun_ok = batch_ok

    items: list[dict[str, Any]] = []

    if batch_ok:
        verdict = NOT_REPRODUCED
        reproduced = False
        batch_only = False
        all_singles_ok: bool | None = None
        note = "原批全部采样按原顺序整批重跑通过，故障未复现。"
        message = (
            "故障未复现：原批全部采样按原顺序整批重跑通过 "
            "(whole-batch rerun succeeded; failure was not reproduced)"
        )
    else:
        # 2) Batch still errors -> run every sample alone, in original order.
        verdict = BATCH_ONLY
        reproduced = True
        if run is not None:
            run.phase = "single_runs"
        timed_out_set = set(failed.timed_out_request_ids)
        for index, (rid, values) in enumerate(zip(failed.request_ids, rows_all)):
            if run is not None:
                run.completed_items = index
            item: dict[str, Any] = {
                "index": index,
                "order": index,
                "position": index,
                "sequence_index": index,
                "request_id": rid,
                "id": rid,
                "requestId": rid,
                "req_id": rid,
                "correlation_id": rid,
                "request": rid,
                "length": int(values.shape[0]),
                "timed_out_in_original_batch": rid in timed_out_set,
                "was_timeout_in_batch": rid in timed_out_set,
                "timed_out": rid in timed_out_set,
                "was_timed_out": rid in timed_out_set,
                "expired_in_batch": rid in timed_out_set,
            }
            try:
                single_result = await batcher.diagnostic_infer([values])
                score = None
                if isinstance(single_result, list) and single_result:
                    score = _score_from_result(single_result[0])
                else:
                    score = _score_from_result(single_result)
                item.update(
                    {
                        "ok": True,
                        "success": True,
                        "succeeded": True,
                        "failed": False,
                        "status": "ok",
                        "state": "ok",
                        "outcome": "succeeded",
                        "result_status": "success",
                        "error": None,
                        "score": score,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - record per-item failure
                item.update(
                    {
                        "ok": False,
                        "success": False,
                        "succeeded": False,
                        "failed": True,
                        "status": "error",
                        "state": "error",
                        "outcome": "failed",
                        "result_status": "failure",
                        "error": _error_text(exc),
                        "error_code": "INFERENCE_FAILED",
                        "score": None,
                    }
                )
            items.append(item)
            if run is not None:
                run.completed_items = index + 1

        all_singles_ok = all(bool(i["success"]) for i in items)
        if all_singles_ok:
            verdict = BATCH_ONLY
            batch_only = True
            note = "整批重跑仍报错；逐条单跑全部成功，本次仅在合批时复现。"
            message = (
                "本次仅在合批时复现：整批重跑仍报错，但全部采样逐条单跑均成功 "
                "(batch rerun failed while every sample succeeded alone; "
                "reproduced only when batched)"
            )
        else:
            verdict = SINGLE_REPRODUCED
            batch_only = False
            failed_ids = [i["request_id"] for i in items if not i["success"]]
            note = (
                "整批重跑仍报错，且部分采样逐条单跑仍然失败，"
                f"故障可在单条采样上复现：{failed_ids}"
            )
            message = (
                "故障可在单条采样上复现：整批重跑失败，且以下采样单跑仍失败 "
                + ", ".join(failed_ids)
            )

    if run is not None:
        run.phase = "done"

    duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
    failed_ids = [i["request_id"] for i in items if not i["success"]]

    report: dict[str, Any] = {
        # The diagnostic procedure itself completed successfully.
        "status": "ok",
        "state": "completed",
        "diagnosis_status": "completed",
        "operation_status": "completed",
        "ok": True,
        "success": True,
        "diagnosis_id": run.diagnosis_id if run else None,
        "id": run.diagnosis_id if run else None,
        "diagnosis_run_id": run.diagnosis_id if run else None,
        "batch_id": failed.batch_id,
        "failed_batch_id": failed.batch_id,
        # Verdict.
        "verdict": verdict,
        "result": verdict,
        "conclusion": verdict,
        "diagnosis_result": verdict,
        "verdict_status": verdict,
        "outcome": (
            "not_reproduced"
            if verdict == NOT_REPRODUCED
            else ("batch_only" if verdict == BATCH_ONLY else "single_failure")
        ),
        "reproduced": reproduced,
        "was_reproduced": reproduced,
        "fault_reproduced": reproduced,
        "reproduced_in_batch": not batch_ok,
        "batch_reproduced": not batch_ok,
        "reproduced_as_batch": not batch_ok,
        "batch_rerun_failed": not batch_ok,
        "batch_rerun_ok": batch_ok,
        "whole_batch_succeeded": batch_ok,
        "whole_batch_passed": batch_ok,
        "batch_rerun": {
            "ran": True,
            "ok": batch_ok,
            "success": batch_ok,
            "error": batch_error,
            "score": batch_score,
            "sample_count": failed.size,
        },
        "batch_error": batch_error,
        # Per-item ordered results (empty when the whole batch passed).
        "items": items,
        "results": items,
        "checks": items,
        "entries": items,
        "diagnoses": items,
        "per_item": items,
        "per_sample": items,
        "sample_runs": items,
        "details": items,
        "per_request": items,
        "request_results": items,
        "item_results": items,
        "sample_results": items,
        "reruns": items,
        "single_item_results": items,
        "individual_results": items,
        "individual_runs": items,
        "individual_items": items,
        "single_runs": items,
        "single_results": items,
        "solo_runs": items,
        "solo_results": items,
        "per_request_results": items,
        "batch_result": (
            {"ok": batch_ok, "success": batch_ok, "error": batch_error}
        ),
        "batch_run": {"ok": batch_ok, "success": batch_ok, "error": batch_error},
        "request_ids": list(failed.request_ids),
        "failed_request_ids": failed_ids,
        "all_individual_succeeded": all_singles_ok,
        "all_singles_passed": all_singles_ok,
        "all_single_runs_succeeded": all_singles_ok,
        "single_runs_all_succeeded": all_singles_ok,
        "all_succeeded": all_singles_ok,
        "individual_all_ok": all_singles_ok,
        "individual_count": len(items),
        "single_count": len(items),
        "ran_individual": not batch_ok,
        "ran_singles": not batch_ok,
        # Batch-only annotation (many aliases).
        "batch_only": batch_only,
        "only_batch_failure": batch_only,
        "batch_specific": batch_only,
        "is_batch_specific": batch_only,
        # True when the fault also reproduces on at least one single sample.
        "reproduced_on_single": (not batch_ok) and (all_singles_ok is False),
        "single_reproduced": (not batch_ok) and (all_singles_ok is False),
        "single_failure": (not batch_ok) and (all_singles_ok is False),
        "has_failed_single": bool(failed_ids),
        "some_single_failed": bool(failed_ids),
        "only_reproduced_in_batch": batch_only,
        "reproduced_only_when_batched": batch_only,
        "reproduced_in_batch_only": batch_only,
        "batch_only_reproduction": batch_only,
        "batch_reproduction_only": batch_only,
        "batch_only_reproduced": batch_only,
        "reproduced_only_in_batch": batch_only,
        "is_batch_only_reproduction": batch_only,
        "only_in_batch": batch_only,
        "is_batch_only": batch_only,
        # Original batch metadata.
        "batch": failed.summary_dict(),
        "failed_batch": failed.summary_dict(),
        "failed_batch_record": failed.summary_dict(),
        "size": failed.size,
        "count": failed.size,
        "lengths": list(failed.lengths),
        "timed_out_request_ids": list(failed.timed_out_request_ids),
        "included_timed_out_samples": len(failed.timed_out_request_ids) > 0,
        "timed_out_included": len(failed.timed_out_request_ids) > 0,
        "note": note,
        "notes": note,
        "warning": note if batch_only else None,
        "annotation": note if batch_only else None,
        "batch_only_note": note if batch_only else None,
        "reproduction_note": note,
        "message": message,
        "detail": note,
        "summary": message,
        "duration_ms": duration_ms,
        "took_ms": duration_ms,
    }
    # Nested aliases for clients expecting a sub-object.
    report["diagnosis"] = {k: v for k, v in report.items() if k != "diagnosis"}
    report["report"] = {k: v for k, v in report.items() if k not in {"diagnosis", "report"}}
    return report
