"""Build SDR / HDR intents and a single-channel log2 gain map."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from highlight.curve import HighlightCurve, apply_curve, rec709_luma, srgb_to_linear
from highlight.subject import fit_mask

# Android Ultra HDR default offsets (1/64). Avoids log(0) without lifting blacks much.
OFFSET_SDR = 0.015625
OFFSET_HDR = 0.015625

# Shared metadata range for global mode. If each preset used GainMapMax =
# HDRCapacityMax = its own peak with a 255 map, limited phone headroom
# would cancel the 2x/4x/8x difference (all render as min(display, peak)).
GLOBAL_HEADROOM = 8.0


@dataclass(frozen=True)
class GainMap:
    encoded: np.ndarray  # HxW uint8
    min_log2: float
    max_log2: float
    gamma: float
    offset_sdr: float
    offset_hdr: float
    hdr_capacity_min: float  # linear
    hdr_capacity_max: float  # linear


@dataclass(frozen=True)
class Conversion:
    sdr_uint8: np.ndarray
    hdr_linear: np.ndarray
    gain_map: GainMap
    curve: HighlightCurve
    gainmap_ms: float = 0.0
    subject_ms: float | None = None
    total_ms: float = 0.0


def image_to_sdr_rgb(image: Image.Image, *, max_side: int = 4096) -> np.ndarray:
    image = ImageOps.exif_transpose(image)
    if image.mode == "RGBA":
        background = Image.new("RGB", image.size, (255, 255, 255))
        background.paste(image, mask=image.split()[3])
        image = background
    elif image.mode != "RGB":
        image = image.convert("RGB")
    if max(image.size) > max_side:
        image = image.copy()
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def load_sdr_rgb(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return image_to_sdr_rgb(image)


def load_sdr_from_bytes(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return image_to_sdr_rgb(image)


def encode_gain_map(
    sdr_linear: np.ndarray,
    hdr_linear: np.ndarray,
    *,
    max_boost: float,
    scale: int = 2,
    uniform: bool = False,
) -> GainMap:
    """Store log2(HDR/SDR) as an 8-bit grayscale JPEG-ready map.

    Values are relative to SDR white = 1. Gain is clamped to >= 0 so the
    SDR base is never darkened on HDR displays. ``uniform`` writes a flat
    map so every pixel gets the same boost (global mode). Global presets
    share one ``HDRCapacityMax`` and encode 2x/4x/8x as different gray
    levels; otherwise a phone with ~2–4× headroom would clamp them all
    to the same on-screen brightness.
    """
    height, width = sdr_linear.shape[:2]
    out_h = max(1, height // scale) if scale > 1 else height
    out_w = max(1, width // scale) if scale > 1 else width

    if uniform:
        capacity = max(float(max_boost), GLOBAL_HEADROOM)
        min_log2 = 0.0
        max_log2 = float(np.log2(capacity))
        recovery = float(np.log2(max_boost)) / max_log2 if max_log2 > 0 else 0.0
        gray = int(np.clip(np.round(recovery * 255.0), 0, 255))
        encoded = np.full((out_h, out_w), gray, dtype=np.uint8)
        return GainMap(
            encoded=encoded,
            min_log2=min_log2,
            max_log2=max_log2,
            gamma=1.0,
            offset_sdr=OFFSET_SDR,
            offset_hdr=OFFSET_HDR,
            hdr_capacity_min=1.0,
            hdr_capacity_max=capacity,
        )

    luma_sdr = rec709_luma(sdr_linear)
    luma_hdr = rec709_luma(hdr_linear)
    log_boost = np.log2((luma_hdr + OFFSET_HDR) / (luma_sdr + OFFSET_SDR))
    log_boost = np.maximum(log_boost, 0.0)

    min_log2 = 0.0
    max_log2 = float(np.log2(max_boost))
    span = max_log2 - min_log2 or 1.0
    recovery = np.clip((log_boost - min_log2) / span, 0.0, 1.0).astype(np.float32)

    if scale > 1:
        h, w = recovery.shape
        gm = Image.fromarray(recovery, mode="F")
        recovery = np.asarray(
            gm.resize((max(1, w // scale), max(1, h // scale)), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

    # Triangular dither before 8-bit so smooth ramps don't contour in HDR.
    rng = np.random.default_rng(1)
    noise = rng.random(recovery.shape, dtype=np.float32)
    noise += rng.random(recovery.shape, dtype=np.float32)
    noise -= 1.0
    encoded = np.clip(recovery * 255.0 + noise, 0, 255).astype(np.uint8)

    return GainMap(
        encoded=encoded,
        min_log2=min_log2,
        max_log2=max_log2,
        gamma=1.0,
        offset_sdr=OFFSET_SDR,
        offset_hdr=OFFSET_HDR,
        hdr_capacity_min=1.0,
        hdr_capacity_max=max_boost,
    )


def convert_sdr(
    sdr_uint8: np.ndarray,
    curve: HighlightCurve | None = None,
    *,
    gainmap_scale: int = 2,
    subject_mask: np.ndarray | None = None,
) -> Conversion:
    curve = curve or HighlightCurve()
    sdr_linear = srgb_to_linear(sdr_uint8.astype(np.float32) / 255.0)
    mask = subject_mask
    if curve.mode == "subject":
        height, width = sdr_uint8.shape[:2]
        if mask is None:
            raise ValueError("主体提亮需要框选范围或点选位置")
        mask = fit_mask(mask, height, width)
    hdr_linear = apply_curve(sdr_linear, curve, mask=mask)
    started = time.perf_counter()
    gain_map = encode_gain_map(
        sdr_linear,
        hdr_linear,
        max_boost=curve.max_boost,
        scale=gainmap_scale,
        uniform=curve.mode == "global",
    )
    gainmap_ms = round((time.perf_counter() - started) * 1000.0, 1)
    return Conversion(
        sdr_uint8=sdr_uint8,
        hdr_linear=hdr_linear,
        gain_map=gain_map,
        curve=curve,
        gainmap_ms=gainmap_ms,
    )
