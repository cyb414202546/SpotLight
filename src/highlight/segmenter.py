"""Choose a subject segmenter. SAM 2.1 Base+ is the default."""

from __future__ import annotations

import os
import time
from typing import Any

MODELS: tuple[dict[str, Any], ...] = (
    {
        "key": "mobile",
        "label": "MobileSAM",
        "blurb": "约 43MB · CPU 最快",
        "family": "mobile",
        "variant": None,
    },
    {
        "key": "sam2-tiny",
        "label": "SAM 2.1 Tiny",
        "blurb": "约 111MB · 轮廓更贴",
        "family": "sam2",
        "variant": "tiny",
    },
    {
        "key": "sam2-small",
        "label": "SAM 2.1 Small",
        "blurb": "约 136MB · 更稳一些",
        "family": "sam2",
        "variant": "small",
    },
    {
        "key": "sam2-base",
        "label": "SAM 2.1 Base+",
        "blurb": "当前方案 · 约 259MB · CPU 会慢",
        "family": "sam2",
        "variant": "base",
    },
    {
        "key": "sam2-large",
        "label": "SAM 2.1 Large",
        "blurb": "约 768MB · CPU 很慢，仅试用",
        "family": "sam2",
        "variant": "large",
    },
)

_ALIASES = {
    "mobile": "mobile",
    "mobilesam": "mobile",
    "mobile_sam": "mobile",
    "mobile-sam": "mobile",
    "sam": "mobile",
    "sam2-tiny": "sam2-tiny",
    "sam2.1-tiny": "sam2-tiny",
    "sam2_tiny": "sam2-tiny",
    "tiny": "sam2-tiny",
    "hiera-tiny": "sam2-tiny",
    "sam2-small": "sam2-small",
    "sam2.1-small": "sam2-small",
    "sam2_small": "sam2-small",
    "small": "sam2-small",
    "hiera-small": "sam2-small",
    "sam2-base": "sam2-base",
    "sam2-base+": "sam2-base",
    "sam2.1-base": "sam2-base",
    "sam2.1-base+": "sam2-base",
    "sam2_base": "sam2-base",
    "sam2_base_plus": "sam2-base",
    "base": "sam2-base",
    "base+": "sam2-base",
    "base_plus": "sam2-base",
    "hiera-base": "sam2-base",
    "sam2-large": "sam2-large",
    "sam2.1-large": "sam2-large",
    "sam2_large": "sam2-large",
    "large": "sam2-large",
    "hiera-large": "sam2-large",
}


def default_model() -> str:
    raw = os.environ.get("HIGHLIGHT_SAM_MODEL", "sam2-base")
    try:
        return resolve_model(raw)
    except ValueError:
        return "sam2-base"


def resolve_model(raw: str | None) -> str:
    if raw is None or not str(raw).strip():
        return default_model()
    key = _ALIASES.get(str(raw).strip().lower())
    if key is None:
        raise ValueError(
            "分割模型需要是 MobileSAM / SAM 2.1 Tiny / Small / Base+ / Large"
        )
    return key


def model_info(key: str | None = None) -> dict[str, Any]:
    resolved = resolve_model(key)
    for item in MODELS:
        if item["key"] == resolved:
            return item
    raise ValueError(f"unknown segmenter: {key}")


def list_models() -> list[dict[str, Any]]:
    current = default_model()
    return [{**item, "default": item["key"] == current} for item in MODELS]


_last_run: dict[str, Any] = {}


def last_run() -> dict[str, Any]:
    return dict(_last_run)


def subject_timing(wall_ms: float | None = None) -> dict[str, Any]:
    """Combine wall-clock masking with encoder+decoder cost (even on cache hit)."""
    run = last_run()
    wall = float(wall_ms or 0.0)
    infer = float(run.get("inferMs") or 0.0)
    subject = max(wall, infer)
    used = bool(run.get("model") or wall or infer)
    return {
        "subject_ms": round(subject, 1) if used else None,
        "model": run.get("model"),
        "label": run.get("label"),
        "cache_hit": bool(run.get("cacheHit")),
        "encoder_ms": run.get("encoderMs"),
        "decoder_ms": run.get("decoderMs"),
    }


def _backend_stats(info: dict[str, Any]) -> dict[str, Any]:
    if info["family"] == "mobile":
        from highlight import sam

        stats = sam.last_run()
        if stats.get("family") == "mobile":
            return stats
        return {}
    from highlight import sam2

    stats = sam2.last_run()
    if stats.get("variant") == info["variant"]:
        return stats
    return {}


def _call_backend(info: dict[str, Any], runner):
    started = time.perf_counter()
    mask = runner()
    elapsed = round((time.perf_counter() - started) * 1000.0, 1)
    stats = _backend_stats(info)
    infer = float(stats.get("infer_ms") or elapsed)
    global _last_run
    _last_run = {
        "model": info["key"],
        "label": info["label"],
        "family": info["family"],
        "variant": info["variant"],
        "encoderMs": float(stats.get("encoder_ms") or 0.0),
        "decoderMs": float(stats.get("decoder_ms") or 0.0),
        "cacheHit": bool(stats.get("cache_hit")),
        "inferMs": infer,
        "elapsedMs": elapsed,
    }
    print(
        f"subject model={info['label']} infer={infer:.0f}ms "
        f"encoder={_last_run['encoderMs']:.0f}ms decoder={_last_run['decoderMs']:.0f}ms "
        f"cache={_last_run['cacheHit']}",
        flush=True,
    )
    return mask


def predict_box(
    rgb,
    rect_xyxy: tuple[float, float, float, float],
    model: str | None = None,
):
    info = model_info(model)
    if info["family"] == "mobile":
        from highlight import sam

        return _call_backend(info, lambda: sam.predict_box(rgb, rect_xyxy))
    from highlight import sam2

    return _call_backend(
        info,
        lambda: sam2.predict_box(rgb, rect_xyxy, variant=info["variant"]),
    )


def predict_point(
    rgb,
    xy: tuple[float, float],
    model: str | None = None,
):
    info = model_info(model)
    if info["family"] == "mobile":
        from highlight import sam

        return _call_backend(info, lambda: sam.predict_point(rgb, xy))
    from highlight import sam2

    return _call_backend(
        info,
        lambda: sam2.predict_point(rgb, xy, variant=info["variant"]),
    )
