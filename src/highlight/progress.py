"""In-flight subject-segmentation status for the web UI."""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
_active_job: str | None = None
_local = threading.local()
_TTL_SEC = 180.0
_PHASE_ORDER = (
    "queued",
    "download",
    "extract",
    "load",
    "encode",
    "decode",
    "refine",
    "done",
)

_PHASES: dict[str, tuple[str, float]] = {
    "queued": ("正在准备抠图", 4),
    "download": ("正在下载模型", 10),
    "extract": ("正在解压模型", 22),
    "load": ("正在加载模型到内存", 28),
    "encode": ("正在分析画面", 48),
    "decode": ("正在抠出轮廓", 82),
    "refine": ("正在细化边缘", 90),
    "done": ("抠图完成", 100),
    "error": ("抠图失败", 100),
}


def _phase_index(phase: str) -> int:
    try:
        return _PHASE_ORDER.index(phase)
    except ValueError:
        return 0


def _purge(now: float) -> None:
    stale = [key for key, item in _jobs.items() if now - float(item["updated"]) > _TTL_SEC]
    for key in stale:
        _jobs.pop(key, None)


def current_job() -> str | None:
    local = getattr(_local, "id", None)
    if local:
        return str(local)
    with _lock:
        return _active_job


def begin(job_id: str, *, model: str | None = None) -> None:
    if not job_id:
        return
    now = time.time()
    label, percent = _PHASES["queued"]
    with _lock:
        global _active_job
        _purge(now)
        _jobs[job_id] = {
            "job": job_id,
            "phase": "queued",
            "label": label,
            "percent": percent,
            "detail": "CPU 推理时画面不会动，这是正常的",
            "model": model,
            "started": now,
            "updated": now,
        }
        _active_job = job_id
    _local.id = job_id


def report(
    phase: str,
    *,
    percent: float | None = None,
    detail: str | None = None,
    model: str | None = None,
    job_id: str | None = None,
) -> None:
    jid = job_id or current_job()
    if not jid:
        return
    label, default_pct = _PHASES.get(phase, (phase, percent if percent is not None else 0))
    now = time.time()
    with _lock:
        item = _jobs.get(jid)
        if item is None:
            return
        current_phase = str(item.get("phase") or "queued")
        if (
            phase not in {"error", "done"}
            and current_phase not in {"error"}
            and _phase_index(phase) < _phase_index(current_phase)
        ):
            return
        item["phase"] = phase
        item["label"] = label
        incoming = default_pct if percent is None else min(100.0, max(0.0, float(percent)))
        previous = float(item.get("percent") or 0.0)
        if phase in {"error", "done"} or incoming >= previous:
            item["percent"] = incoming
        if detail:
            item["detail"] = detail
        if model:
            item["model"] = model
        item["updated"] = now


def snapshot(job_id: str | None) -> dict[str, Any] | None:
    if not job_id:
        return None
    now = time.time()
    with _lock:
        _purge(now)
        item = _jobs.get(job_id)
        if item is None:
            return None
        return {
            "job": item["job"],
            "phase": item["phase"],
            "label": item["label"],
            "percent": round(float(item["percent"]), 1),
            "detail": item.get("detail") or "",
            "model": item.get("model"),
            "elapsedMs": round((now - float(item["started"])) * 1000.0, 1),
        }


def end(error: bool = False, job_id: str | None = None) -> None:
    jid = job_id or current_job()
    if error:
        report("error", percent=100, job_id=jid)
    else:
        report("done", percent=100, detail="抠图完成", job_id=jid)
    if getattr(_local, "id", None) == jid:
        _local.id = None
    with _lock:
        global _active_job
        if _active_job == jid:
            _active_job = None


@contextmanager
def track(job_id: str | None, *, model: str | None = None) -> Iterator[None]:
    if not job_id:
        yield
        return
    begin(job_id, model=model)
    try:
        yield
        end(False, job_id=job_id)
    except Exception:
        end(True, job_id=job_id)
        raise


@contextmanager
def pulse(
    phase: str,
    start: float,
    stop: float,
    *,
    detail: str = "",
    period: float = 0.28,
) -> Iterator[None]:
    """Keep percent moving while a blocking ONNX / download call runs."""
    job_id = current_job()
    if not job_id:
        yield
        return
    done = threading.Event()
    report(phase, percent=start, detail=detail or None, job_id=job_id)

    def _tick() -> None:
        t0 = time.perf_counter()
        while not done.wait(period):
            elapsed = time.perf_counter() - t0
            frac = 1.0 - math.exp(-elapsed / 3.5)
            report(
                phase,
                percent=start + (stop - start) * frac,
                detail=detail or None,
                job_id=job_id,
            )

    thread = threading.Thread(target=_tick, name="highlight-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(timeout=0.4)
        report(phase, percent=stop, detail=detail or None, job_id=job_id)
