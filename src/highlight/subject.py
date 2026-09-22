"""Subject masks from a box or click prompt.

MobileSAM remains the default. SAM 2.1 Tiny–Large are optional backends.
"""

from __future__ import annotations

import io
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter

MIN_NORM = 0.02
FEATHER_RATIO = 0.012
FEATHER_MIN_PX = 8
MAX_SUBJECTS = 8
SAM_FAIL = "分割模型未能抠出主体，请换个框或点一下主体内部"


def parse_xy(raw: str) -> tuple[float, float]:
    parts = [p for p in raw.replace(" ", "").split(",") if p]
    if len(parts) != 2:
        raise ValueError("点选坐标需要 x,y")
    try:
        return float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise ValueError("点选坐标需要是数字") from exc


def parse_xys(raw: str) -> list[tuple[float, float]]:
    chunks = [chunk for chunk in raw.replace(" ", "").split(";") if chunk]
    if not chunks:
        raise ValueError("点选坐标需要 x,y")
    return [parse_xy(chunk) for chunk in chunks]


def parse_rect(raw: str) -> tuple[float, float, float, float]:
    parts = [p for p in raw.replace(" ", "").split(",") if p]
    if len(parts) != 4:
        raise ValueError("框选范围需要 x,y,w,h")
    try:
        x, y, w, h = (float(p) for p in parts)
    except ValueError as exc:
        raise ValueError("框选范围需要是数字") from exc
    return x, y, w, h


def parse_rects(raw: str) -> list[tuple[float, float, float, float]]:
    chunks = [chunk for chunk in raw.replace(" ", "").split(";") if chunk]
    if not chunks:
        raise ValueError("框选范围需要 x,y,w,h")
    return [parse_rect(chunk) for chunk in chunks]


def _as_norm_rect(
    rect: Sequence[float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in rect)
    if w < 0:
        x += w
        w = -w
    if h < 0:
        y += h
        h = -h
    if max(abs(x), abs(y), abs(w), abs(h)) > 1.5:
        x, y, w, h = x / width, y / height, w / width, h / height
    x = min(max(x, 0.0), 1.0)
    y = min(max(y, 0.0), 1.0)
    w = min(max(w, 0.0), 1.0 - x)
    h = min(max(h, 0.0), 1.0 - y)
    if w < MIN_NORM or h < MIN_NORM:
        raise ValueError("框选范围太小，请把主体框得更大一些")
    return x, y, w, h


def _as_norm_seed(
    seed: Sequence[float],
    width: int,
    height: int,
) -> tuple[float, float]:
    x, y = float(seed[0]), float(seed[1])
    if max(abs(x), abs(y)) > 1.5:
        x, y = x / width, y / height
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError("点选位置超出画面")
    return x, y


def _feather_px(height: int, width: int) -> int:
    return max(FEATHER_MIN_PX, int(round(FEATHER_RATIO * max(height, width))))


def _feather(mask: np.ndarray, px: int) -> np.ndarray:
    mask = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if px <= 0:
        return mask
    image = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L")
    image = image.filter(ImageFilter.GaussianBlur(radius=max(1.0, px / 2.0)))
    return np.asarray(image, dtype=np.float32) * (1.0 / 255.0)


def _upscale_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape[0] == height and mask.shape[1] == width:
        return mask.astype(np.float32, copy=False)
    image = Image.fromarray(
        np.clip(mask * 255.0, 0, 255).astype(np.uint8),
        mode="L",
    )
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32) * (1.0 / 255.0)


def fit_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize/clip a mask so it can multiply an HxW image."""
    return np.clip(_upscale_mask(np.asarray(mask), width, height), 0.0, 1.0)


def _pixel_rect(
    rect: Sequence[float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x, y, w, h = _as_norm_rect(rect, width, height)
    px = int(round(x * width))
    py = int(round(y * height))
    pw = int(round(w * width))
    ph = int(round(h * height))
    px = min(max(px, 0), max(0, width - 2))
    py = min(max(py, 0), max(0, height - 2))
    pw = max(2, min(pw, width - px))
    ph = max(2, min(ph, height - py))
    return px, py, pw, ph


def _rect_mask(height: int, width: int, rect_px: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = rect_px
    mask = np.zeros((height, width), dtype=np.float32)
    mask[y : y + h, x : x + w] = 1.0
    return mask


def _require_sam_mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None or mask.shape != shape:
        raise RuntimeError(SAM_FAIL)
    if float((mask > 0.5).sum()) < 16.0:
        raise RuntimeError(SAM_FAIL)
    return mask.astype(np.float32, copy=False)


def _gate_to_box(mask: np.ndarray, rect_px: tuple[int, int, int, int]) -> np.ndarray:
    height, width = mask.shape[:2]
    x, y, w, h = rect_px
    box = _rect_mask(height, width, rect_px)
    overlap = float(((mask > 0.5) & (box > 0.5)).sum())
    box_area = float((box > 0.5).sum())
    if overlap < 16.0:
        raise RuntimeError(SAM_FAIL)
    if box_area > 0 and overlap / box_area < 0.04:
        raise RuntimeError(SAM_FAIL)
    pad = (
        max(4, int(round(0.12 * w))),
        max(4, int(round(0.12 * h))),
    )
    x0 = max(0, x - pad[0])
    y0 = max(0, y - pad[1])
    x1 = min(width, x + w + pad[0])
    y1 = min(height, y + h + pad[1])
    gated = np.zeros_like(mask)
    gated[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    if float((gated > 0.5).sum()) < 16.0:
        return mask
    return gated


def box_mask(
    sdr_uint8: np.ndarray,
    rect: Sequence[float],
    model: str | None = None,
) -> np.ndarray:
    """Foreground from a loose user box via the selected segmenter."""
    try:
        from highlight.segmenter import predict_box
    except ImportError as exc:
        raise RuntimeError("主体提亮需要 onnxruntime 与分割模型") from exc
    height, width = sdr_uint8.shape[:2]
    rect_px = _pixel_rect(rect, width, height)
    x, y, w, h = rect_px
    mask = _require_sam_mask(
        predict_box(sdr_uint8, (x, y, x + w, y + h), model=model),
        (height, width),
    )
    return _feather(_gate_to_box(mask, rect_px), _feather_px(height, width))


def point_mask(
    sdr_uint8: np.ndarray,
    seed: Sequence[float],
    model: str | None = None,
) -> np.ndarray:
    """Foreground from a click via the selected segmenter."""
    try:
        from highlight.segmenter import predict_point
    except ImportError as exc:
        raise RuntimeError("主体提亮需要 onnxruntime 与分割模型") from exc
    height, width = sdr_uint8.shape[:2]
    nx, ny = _as_norm_seed(seed, width, height)
    mask = _require_sam_mask(
        predict_point(sdr_uint8, (nx * (width - 1), ny * (height - 1)), model=model),
        (height, width),
    )
    return _feather(mask, _feather_px(height, width))


def combine_masks(masks: Sequence[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError("主体提亮需要框选范围或点选位置")
    out = np.asarray(masks[0], dtype=np.float32)
    for extra in masks[1:]:
        out = np.maximum(out, np.asarray(extra, dtype=np.float32))
    return np.clip(out, 0.0, 1.0)


def mask_from_selection(
    sdr_uint8: np.ndarray,
    *,
    rect: Sequence[float] | None = None,
    seed: Sequence[float] | None = None,
    rects: Sequence[Sequence[float]] | None = None,
    seeds: Sequence[Sequence[float]] | None = None,
    model: str | None = None,
) -> np.ndarray:
    boxes = [tuple(item) for item in (rects or ())]
    points = [tuple(item) for item in (seeds or ())]
    if rect is not None:
        boxes.append(tuple(rect))
    if seed is not None:
        points.append(tuple(seed))
    if not boxes and not points:
        raise ValueError("主体提亮需要框选范围或点选位置")
    if len(boxes) + len(points) > MAX_SUBJECTS:
        raise ValueError(f"一次最多框选 {MAX_SUBJECTS} 个主体")
    try:
        from highlight import progress
    except ImportError:
        progress = None  # type: ignore[assignment]
    masks: list[np.ndarray] = []
    total = len(boxes) + len(points)
    index = 0
    for box in boxes:
        index += 1
        if progress is not None and total > 1:
            progress.report(
                "decode",
                percent=40 + 50 * (index / total),
                detail=f"正在抠第 {index} / {total} 个主体",
            )
        masks.append(box_mask(sdr_uint8, box, model=model))
    for point in points:
        index += 1
        if progress is not None and total > 1:
            progress.report(
                "decode",
                percent=40 + 50 * (index / total),
                detail=f"正在抠第 {index} / {total} 个主体",
            )
        masks.append(point_mask(sdr_uint8, point, model=model))
    return combine_masks(masks)


def mask_preview_png(mask: np.ndarray) -> bytes:
    """8-bit PNG for the H5 overlay. Downscale huge maps."""
    height, width = mask.shape[:2]
    preview = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    longest = max(height, width)
    if longest > 720:
        scale = 720 / longest
        preview = np.asarray(
            Image.fromarray(preview, mode="L").resize(
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                Image.Resampling.BILINEAR,
            ),
            dtype=np.uint8,
        )
    buffer = io.BytesIO()
    Image.fromarray(preview, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()
