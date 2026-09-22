"""CPU comparison of MobileSAM vs SAM 2.1 Tiny–Large on the demo image."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from highlight.demo import make_demo_sdr
from highlight.segmenter import model_info, resolve_model
from highlight.subject import mask_from_selection

# Loose box around the white disc (ellipse is 0.62–0.92 × 0.18–0.82).
LOOSE_RECT = (0.50, 0.08, 0.48, 0.84)
DISC = (0.62, 0.18, 0.92, 0.82)


def _ellipse_mask(height: int, width: int) -> np.ndarray:
    ys = (np.arange(height, dtype=np.float32)[:, None] + 0.5) / height
    xs = (np.arange(width, dtype=np.float32)[None, :] + 0.5) / width
    cx = (DISC[0] + DISC[2]) / 2.0
    cy = (DISC[1] + DISC[3]) / 2.0
    rx = (DISC[2] - DISC[0]) / 2.0
    ry = (DISC[3] - DISC[1]) / 2.0
    return (((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2) <= 1.0


def _overlay(rgb: np.ndarray, mask: np.ndarray, rect) -> Image.Image:
    image = Image.fromarray(rgb).convert("RGBA")
    gold = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    gold[..., 0] = 231
    gold[..., 1] = 178
    gold[..., 2] = 69
    gold[..., 3] = np.clip(mask * 110.0, 0, 110).astype(np.uint8)
    layered = Image.alpha_composite(image, Image.fromarray(gold, "RGBA"))
    draw = ImageDraw.Draw(layered)
    height, width = rgb.shape[:2]
    x, y, w, h = rect
    box = (x * width, y * height, (x + w) * width, (y + h) * height)
    draw.rectangle(box, outline=(255, 210, 122, 255), width=3)
    return layered.convert("RGB")


def _metrics(mask: np.ndarray, disc: np.ndarray) -> dict[str, float]:
    pred = mask > 0.5
    disc_area = float(disc.sum())
    pred_area = float(pred.sum())
    hit = float((pred & disc).sum())
    return {
        "disc_recall": hit / disc_area if disc_area else 0.0,
        "disc_precision": hit / pred_area if pred_area else 0.0,
        "mask_coverage": pred_area / float(mask.size),
    }


def run_bench(output_dir: Path, models: list[str] | None = None) -> list[dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample = output_dir.parent / "sample_sdr.png"
    if not sample.exists():
        make_demo_sdr(str(sample))
    rgb = np.asarray(Image.open(sample).convert("RGB"))
    disc = _ellipse_mask(rgb.shape[0], rgb.shape[1])
    keys = models or ["mobile", "sam2-tiny", "sam2-small", "sam2-base", "sam2-large"]
    rows: list[dict] = []
    for raw in keys:
        key = resolve_model(raw)
        info = model_info(key)
        print(f"\n=== {info['label']} ({key}) ===", flush=True)
        if info["family"] == "sam2":
            from highlight import sam2

            sam2.unload()
        started = time.perf_counter()
        error = None
        mask = None
        try:
            mask = mask_from_selection(rgb, rect=LOOSE_RECT, model=key)
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            print(f"failed: {exc}", flush=True)
        elapsed = time.perf_counter() - started
        row: dict = {
            "key": key,
            "label": info["label"],
            "seconds": round(elapsed, 2),
            "error": error,
        }
        if mask is not None:
            row.update(_metrics(mask, disc))
            overlay = _overlay(rgb, mask, LOOSE_RECT)
            dest = output_dir / f"{key}.png"
            overlay.save(dest)
            row["overlay"] = str(dest)
            print(
                f"{elapsed:.1f}s  recall={row['disc_recall']:.3f}  "
                f"precision={row['disc_precision']:.3f}  coverage={row['mask_coverage']:.3f}",
                flush=True,
            )
        rows.append(row)
        if info["family"] == "sam2":
            from highlight import sam2

            sam2.unload()
    report = output_dir / "report.json"
    report.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {report}", flush=True)
    return rows
