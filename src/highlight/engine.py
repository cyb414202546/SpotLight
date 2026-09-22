"""Shared SDR → Ultra HDR JPEG pipeline for CLI and the web app."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace

from highlight.convert import Conversion, convert_sdr
from highlight.curve import HighlightCurve, curve_with_overrides
from highlight.jpeg_uhdr import encode_ultra_hdr
from highlight.segmenter import subject_timing
from highlight.subject import mask_from_selection


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 1)


def convert_sdr_package(
    sdr_uint8,
    preset: str = "normal",
    *,
    mode: str = "highlight",
    max_boost: float | None = None,
    knee: float | None = None,
    shoulder: float | None = None,
    quality: int = 95,
    gainmap_quality: int = 90,
    gainmap_scale: int = 2,
    subject_mask=None,
    subject_rect: Sequence[float] | None = None,
    subject_seed: Sequence[float] | None = None,
    subject_model: str | None = None,
) -> tuple[str, HighlightCurve, bytes, Conversion]:
    started = time.perf_counter()
    key, curve = curve_with_overrides(
        preset,
        mode=mode,
        max_boost=max_boost,
        knee=knee,
        shoulder=shoulder,
    )
    mask = subject_mask
    subject_ms = None
    subject_stats: dict = {}
    if curve.mode == "subject" and mask is None:
        subject_started = time.perf_counter()
        mask = mask_from_selection(
            sdr_uint8,
            rect=subject_rect,
            seed=subject_seed,
            model=subject_model,
        )
        subject_stats = subject_timing(_elapsed_ms(subject_started))
        subject_ms = subject_stats.get("subject_ms")
    conversion = convert_sdr(
        sdr_uint8,
        curve,
        gainmap_scale=gainmap_scale,
        subject_mask=mask,
    )
    jpeg = encode_ultra_hdr(
        conversion,
        base_quality=quality,
        gainmap_quality=gainmap_quality,
    )
    total_ms = _elapsed_ms(started)
    if subject_stats.get("cache_hit") and subject_stats.get("encoder_ms"):
        total_ms = max(
            total_ms + float(subject_stats["encoder_ms"]),
            float(subject_ms or 0.0) + float(conversion.gainmap_ms),
        )
    conversion = replace(
        conversion,
        subject_ms=subject_ms,
        total_ms=total_ms,
    )
    return key, curve, jpeg, conversion


def convert_to_uhdr_jpeg(
    sdr_uint8,
    preset: str = "normal",
    *,
    mode: str = "highlight",
    max_boost: float | None = None,
    knee: float | None = None,
    shoulder: float | None = None,
    quality: int = 95,
    gainmap_quality: int = 90,
    gainmap_scale: int = 2,
    subject_mask=None,
    subject_rect: Sequence[float] | None = None,
    subject_seed: Sequence[float] | None = None,
    subject_model: str | None = None,
) -> tuple[str, HighlightCurve, bytes]:
    key, curve, jpeg, _conversion = convert_sdr_package(
        sdr_uint8,
        preset,
        mode=mode,
        max_boost=max_boost,
        knee=knee,
        shoulder=shoulder,
        quality=quality,
        gainmap_quality=gainmap_quality,
        gainmap_scale=gainmap_scale,
        subject_mask=subject_mask,
        subject_rect=subject_rect,
        subject_seed=subject_seed,
        subject_model=subject_model,
    )
    return key, curve, jpeg
