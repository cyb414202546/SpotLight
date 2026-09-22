"""FastAPI app: convert SDR uploads to Ultra HDR JPEGs and serve the H5 UI."""

from __future__ import annotations

import io
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Annotated

from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError

from highlight.convert import load_sdr_from_bytes, load_sdr_rgb
from highlight.curve import (
    MODE_LABELS,
    PRESET_LABELS,
    PRESET_ORDER,
    PRESETS,
    resolve_mode,
    resolve_preset,
)
from highlight.demo import make_demo_sdr
from highlight.engine import convert_sdr_package
from highlight import progress
from highlight.segmenter import default_model, list_models, resolve_model, subject_timing
from highlight.subject import (
    mask_from_selection,
    mask_preview_png,
    parse_rects,
    parse_xys,
)

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"

MAX_FILES = 24
MAX_BYTES = 24 * 1024 * 1024
RESULT_TTL_SEC = 60 * 60

_lock = threading.Lock()
_results: dict[str, dict] = {}

app = FastAPI(title="Spotlight")
app.mount("/web", StaticFiles(directory=WEB), name="web")


def _purge_expired() -> None:
    now = time.time()
    expired = [key for key, item in _results.items() if item["expires"] < now]
    for key in expired:
        _results.pop(key, None)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 1)


def _subject_stats(wall_ms: float | None = None) -> dict:
    return subject_timing(wall_ms)


def _attributed_total_ms(wall_ms: float, stats: dict | None, gainmap_ms: float = 0.0) -> float:
    stats = stats or {}
    subject_ms = float(stats.get("subject_ms") or 0.0)
    extra = 0.0
    if stats.get("cache_hit") and stats.get("encoder_ms"):
        extra = float(stats["encoder_ms"])
    return max(float(wall_ms) + extra, subject_ms + float(gainmap_ms or 0.0))


def _timing_payload(
    *,
    total_ms: float | None = None,
    subject_ms: float | None = None,
    gainmap_ms: float | None = None,
    model: str | None = None,
    model_label: str | None = None,
) -> dict:
    payload = {}
    if total_ms is not None:
        payload["totalMs"] = float(total_ms)
    if subject_ms is not None:
        payload["subjectMs"] = float(subject_ms)
    if gainmap_ms is not None:
        payload["gainmapMs"] = float(gainmap_ms)
    if model:
        payload["model"] = model
    if model_label:
        payload["modelLabel"] = model_label
    return payload


def _hdr_label(preset: str | None, mode: str = "highlight") -> str:
    base = PRESET_LABELS.get(preset or "", preset or "HDR")
    if mode in ("global", "subject"):
        return f"{base} · {MODE_LABELS[mode]}"
    return base


def _store(
    data: bytes,
    filename: str,
    *,
    source: str,
    kind: str,
    preset: str | None = None,
    mode: str = "highlight",
    media_type: str = "image/jpeg",
    width: int | None = None,
    height: int | None = None,
    gainmap: bytes | None = None,
    original_id: str | None = None,
    timing: dict | None = None,
) -> dict:
    result_id = uuid.uuid4().hex
    with _lock:
        _purge_expired()
        _results[result_id] = {
            "data": data,
            "filename": filename,
            "preset": preset,
            "kind": kind,
            "media_type": media_type,
            "gainmap": gainmap,
            "expires": time.time() + RESULT_TTL_SEC,
        }
    item = {
        "id": result_id,
        "kind": kind,
        "source": source,
        "preset": preset,
        "mode": None if kind == "original" else mode,
        "label": "原图" if kind == "original" else _hdr_label(preset, mode),
        "filename": filename,
        "bytes": len(data),
        "url": f"/api/result/{result_id}",
        "download": f"/api/result/{result_id}?download=1",
    }
    if width and height:
        item["width"] = int(width)
        item["height"] = int(height)
    if gainmap:
        item["gainmap"] = f"/api/result/{result_id}/gainmap"
    if original_id:
        item["originalUrl"] = f"/api/result/{original_id}"
    if timing:
        item["timing"] = timing
    return item


def _sdr_preview_jpeg(sdr) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(sdr).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def _gainmap_png(encoded) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(encoded, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def _safe_stem(name: str) -> str:
    stem = Path(name or "image").stem
    stem = re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", stem).strip("._") or "image"
    return stem[:80]


class ZipBody(BaseModel):
    ids: list[str] = Field(default_factory=list)


def _content_disposition(disposition: str, filename: str) -> str:
    ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "_", filename).strip("._") or "image.jpg"
    return (
        f'{disposition}; filename="{ascii_name}"; '
        f"filename*=UTF-8''{quote(filename)}"
    )


def _parse_presets(raw: list[str] | str | None) -> list[str]:
    if raw is None:
        raw = ["bright"]
    if isinstance(raw, str):
        raw = [raw]
    if not raw:
        raise HTTPException(400, "请至少选择一种亮度映射")
    keys: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for part in item.split(","):
            token = part.strip()
            if not token:
                continue
            try:
                key, _curve = resolve_preset(token)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            if key not in seen:
                keys.append(key)
                seen.add(key)
    if not keys:
        raise HTTPException(400, "请至少选择一种亮度映射")
    return keys


def _parse_mode(raw: str | None) -> str:
    if not raw:
        return "highlight"
    try:
        return resolve_mode(raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _filename_suffix(mode: str) -> str:
    if mode == "global":
        return "_global"
    if mode == "subject":
        return "_subject"
    return ""


def _parse_optional_rects(raw: str | None) -> list[tuple[float, float, float, float]]:
    if not raw or not str(raw).strip():
        return []
    try:
        return parse_rects(raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _parse_optional_seeds(raw: str | None) -> list[tuple[float, float]]:
    if not raw or not str(raw).strip():
        return []
    try:
        return parse_xys(raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _parse_optional_model(raw: str | None) -> str | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        return resolve_model(raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _parse_job(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]{8,80}", text):
        return None
    return text


def _subject_mask(
    sdr,
    rect_raw: str | None,
    seed_raw: str | None,
    model_raw: str | None = None,
    job_raw: str | None = None,
):
    rects = _parse_optional_rects(rect_raw)
    seeds = _parse_optional_seeds(seed_raw)
    model = _parse_optional_model(model_raw)
    job_id = _parse_job(job_raw)
    try:
        with progress.track(job_id, model=model):
            return mask_from_selection(
                sdr,
                rects=rects or None,
                seeds=seeds or None,
                model=model,
            )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except MemoryError as exc:
        raise HTTPException(502, "分割模型内存不足，请改用 Tiny 或 Small") from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


def _read_sdr_upload(data: bytes, filename: str):
    if not data:
        raise HTTPException(400, "没有可读的图片")
    if len(data) > MAX_BYTES:
        raise HTTPException(400, f"{filename or '图片'} 超过 24MB")
    try:
        return load_sdr_from_bytes(data)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, f"无法读取 {filename or '图片'}") from exc


def _convert_array(
    sdr,
    source_name: str,
    presets: list[str],
    mode: str = "highlight",
    subject_mask=None,
    subject_ms: float | None = None,
    started: float | None = None,
    subject_stats: dict | None = None,
) -> list[dict]:
    image_started = time.perf_counter() if started is None else started
    stats = subject_stats or {}
    stem = _safe_stem(source_name)
    height, width = sdr.shape[:2]
    original = _store(
        _sdr_preview_jpeg(sdr),
        f"{stem}_original.jpg",
        source=source_name,
        kind="original",
        width=width,
        height=height,
    )
    items = [original]
    suffix = _filename_suffix(mode)
    gainmap_ms = 0.0
    for preset in presets:
        try:
            key, _curve, jpeg, conversion = convert_sdr_package(
                sdr,
                preset,
                mode=mode,
                subject_mask=subject_mask,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(502, str(exc)) from exc
        preset_gainmap = float(conversion.gainmap_ms)
        gainmap_ms += preset_gainmap
        items.append(
            _store(
                jpeg,
                f"{stem}_{key}{suffix}.jpg",
                source=source_name,
                kind="hdr",
                preset=key,
                mode=mode,
                width=width,
                height=height,
                gainmap=_gainmap_png(conversion.gain_map.encoded),
                original_id=original["id"],
                timing=_timing_payload(
                    total_ms=conversion.total_ms,
                    subject_ms=subject_ms,
                    gainmap_ms=preset_gainmap,
                    model=stats.get("model"),
                    model_label=stats.get("label"),
                ),
            )
        )
    original["timing"] = _timing_payload(
        total_ms=_attributed_total_ms(_elapsed_ms(image_started), stats, gainmap_ms),
        subject_ms=subject_ms,
        gainmap_ms=gainmap_ms,
        model=stats.get("model"),
        model_label=stats.get("label"),
    )
    return items


@app.get("/")
def index() -> FileResponse:
    return FileResponse(
        WEB / "index.html",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/presets")
def list_presets() -> dict:
    return {
        "presets": [
            {
                "key": key,
                "label": PRESET_LABELS[key],
                "maxBoost": PRESETS[key].max_boost,
                "knee": PRESETS[key].knee,
                "shoulder": PRESETS[key].shoulder,
                "blurb": {
                    "soft": "只抬最亮的高光，中间调几乎不动",
                    "normal": "默认平衡，约两档高光",
                    "bright": "更早开始抬，峰值更高",
                }[key],
            }
            for key in PRESET_ORDER
        ],
        "modes": [
            {
                "key": "highlight",
                "label": MODE_LABELS["highlight"],
                "blurb": "只抬高光，中间调几乎不动",
            },
            {
                "key": "global",
                "label": MODE_LABELS["global"],
                "blurb": "整图同一增益，不看像素明暗",
            },
            {
                "key": "subject",
                "label": MODE_LABELS["subject"],
                "blurb": "可框多个主体，分割模型抠出轮廓",
            },
        ],
        "segmenters": list_models(),
        "segmenter": default_model(),
        "mode": "subject",
        "preset": "bright",
    }


@app.post("/api/convert")
async def convert(
    files: Annotated[list[UploadFile], File()],
    presets: Annotated[list[str] | None, Form()] = None,
    mode: Annotated[str | None, Form()] = None,
    rect: Annotated[str | None, Form()] = None,
    seed: Annotated[str | None, Form()] = None,
    sam_model: Annotated[str | None, Form()] = None,
    job: Annotated[str | None, Form()] = None,
) -> dict:
    if not files:
        raise HTTPException(400, "请先选择图片")
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"一次最多 {MAX_FILES} 张")
    keys = _parse_presets(presets)
    curve_mode = _parse_mode(mode)
    batch_started = time.perf_counter()
    items: list[dict] = []
    subject_ms_sum = 0.0
    gainmap_ms_sum = 0.0
    last_stats: dict = {}
    for upload in files:
        data = await upload.read()
        if not data:
            continue
        image_started = time.perf_counter()
        sdr = _read_sdr_upload(data, upload.filename or "图片")
        mask = None
        subject_ms = None
        stats: dict = {}
        if curve_mode == "subject":
            subject_started = time.perf_counter()
            mask = await run_in_threadpool(_subject_mask, sdr, rect, seed, sam_model, job)
            stats = _subject_stats(_elapsed_ms(subject_started))
            subject_ms = stats.get("subject_ms")
            last_stats = stats
            if subject_ms is not None:
                subject_ms_sum += subject_ms
        chunk = _convert_array(
            sdr,
            upload.filename or "image.jpg",
            keys,
            curve_mode,
            subject_mask=mask,
            subject_ms=subject_ms,
            started=image_started,
            subject_stats=stats,
        )
        items.extend(chunk)
        original = next((item for item in chunk if item.get("kind") == "original"), None)
        if original and original.get("timing"):
            gainmap_ms_sum += float(original["timing"].get("gainmapMs") or 0)
    if not items:
        raise HTTPException(400, "没有可读的图片")
    batch_stats = dict(last_stats)
    if curve_mode == "subject":
        batch_stats["subject_ms"] = subject_ms_sum
    return {
        "items": items,
        "timing": _timing_payload(
            total_ms=_attributed_total_ms(
                _elapsed_ms(batch_started), batch_stats, gainmap_ms_sum
            ),
            subject_ms=subject_ms_sum if curve_mode == "subject" else None,
            gainmap_ms=gainmap_ms_sum,
            model=last_stats.get("model"),
            model_label=last_stats.get("label"),
        ),
    }


@app.post("/api/demo")
def convert_demo(
    presets: Annotated[list[str] | None, Form()] = None,
    mode: Annotated[str | None, Form()] = None,
    rect: Annotated[str | None, Form()] = None,
    seed: Annotated[str | None, Form()] = None,
    sam_model: Annotated[str | None, Form()] = None,
    job: Annotated[str | None, Form()] = None,
) -> dict:
    keys = _parse_presets(presets)
    curve_mode = _parse_mode(mode)
    batch_started = time.perf_counter()
    path = ROOT / "out" / "sample_sdr.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        make_demo_sdr(str(path))
    sdr = load_sdr_rgb(str(path))
    mask = None
    subject_ms = None
    stats: dict = {}
    if curve_mode == "subject":
        subject_started = time.perf_counter()
        mask = _subject_mask(sdr, rect, seed, sam_model, job)
        stats = _subject_stats(_elapsed_ms(subject_started))
        subject_ms = stats.get("subject_ms")
    items = _convert_array(
        sdr,
        "sample.png",
        keys,
        curve_mode,
        subject_mask=mask,
        subject_ms=subject_ms,
        started=batch_started,
        subject_stats=stats,
    )
    original = next((item for item in items if item.get("kind") == "original"), None)
    gainmap_ms = (original or {}).get("timing", {}).get("gainmapMs", 0.0)
    return {
        "items": items,
        "timing": _timing_payload(
            total_ms=_attributed_total_ms(_elapsed_ms(batch_started), stats, gainmap_ms),
            subject_ms=subject_ms,
            gainmap_ms=gainmap_ms,
            model=stats.get("model"),
            model_label=stats.get("label"),
        ),
    }


@app.get("/api/demo-source")
def demo_source() -> FileResponse:
    path = ROOT / "out" / "sample_sdr.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        make_demo_sdr(str(path))
    return FileResponse(
        path,
        media_type="image/png",
        filename="sample.png",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/preview-mask")
async def preview_mask(
    file: Annotated[UploadFile, File()],
    rect: Annotated[str | None, Form()] = None,
    seed: Annotated[str | None, Form()] = None,
    sam_model: Annotated[str | None, Form()] = None,
    job: Annotated[str | None, Form()] = None,
) -> Response:
    data = await file.read()
    sdr = _read_sdr_upload(data, file.filename or "图片")
    started = time.perf_counter()
    mask = await run_in_threadpool(_subject_mask, sdr, rect, seed, sam_model, job)
    stats = _subject_stats(_elapsed_ms(started))
    headers = {"Cache-Control": "no-store"}
    if stats.get("model"):
        headers["X-Highlight-Model"] = str(stats["model"])
    if stats.get("label"):
        headers["X-Highlight-Model-Label"] = quote(str(stats["label"]))
    if stats.get("subject_ms") is not None:
        headers["X-Highlight-Subject-Ms"] = str(stats["subject_ms"])
    return Response(
        content=mask_preview_png(mask),
        media_type="image/png",
        headers=headers,
    )


@app.get("/api/segment-progress")
def segment_progress(job: str = "") -> dict:
    snap = progress.snapshot(_parse_job(job))
    if snap is None:
        return {
            "phase": "idle",
            "label": "",
            "percent": 0,
            "detail": "",
            "elapsedMs": 0,
        }
    return snap


@app.get("/api/result/{result_id}/gainmap")
def get_gainmap(result_id: str) -> Response:
    with _lock:
        item = _results.get(result_id)
    if item is None:
        raise HTTPException(404, "预览已过期，请重新转换")
    gainmap = item.get("gainmap")
    if not gainmap:
        raise HTTPException(404, "这张图没有 Gain Map")
    return Response(
        content=gainmap,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/result/{result_id}")
def get_result(result_id: str, download: int = 0) -> Response:
    with _lock:
        item = _results.get(result_id)
    if item is None:
        raise HTTPException(404, "预览已过期，请重新转换")
    filename = item["filename"]
    disposition = "attachment" if download else "inline"
    return Response(
        content=item["data"],
        media_type=item.get("media_type", "image/jpeg"),
        headers={
            "Content-Disposition": _content_disposition(disposition, filename),
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/zip")
def download_zip(payload: ZipBody) -> Response:
    ids = payload.ids
    if not isinstance(ids, list) or not ids:
        raise HTTPException(400, "没有可打包的图片")
    buffer = io.BytesIO()
    used_names: set[str] = set()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        with _lock:
            for result_id in ids:
                item = _results.get(str(result_id))
                if item is None:
                    continue
                if item.get("kind") == "original":
                    continue
                name = item["filename"]
                if name in used_names:
                    name = f"{Path(name).stem}_{result_id[:6]}.jpg"
                used_names.add(name)
                archive.writestr(name, item["data"])
    if not used_names:
        raise HTTPException(404, "预览已过期，请重新转换")
    buffer.seek(0)
    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="highlight-hdr.zip"',
            "Cache-Control": "no-store",
        },
    )
