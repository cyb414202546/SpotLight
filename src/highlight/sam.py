"""MobileSAM (ONNX) for box / click prompts.

The user rectangle is only a prompt: the network predicts the object
inside it. Runs on CPU via onnxruntime; weights are downloaded on first use.
"""

from __future__ import annotations

import gc
import hashlib
import os
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from highlight import progress

TARGET = 1024
PIXEL_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
PIXEL_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

_CACHE_DIR = Path.home() / ".cache" / "highlight" / "mobile_sam"
_MODEL_ZIPS = (
    (
        "mobile_sam_20230629.zip",
        (
            "https://huggingface.co/vietanhdev/segment-anything-onnx-models/resolve/main/mobile_sam_20230629.zip",
            "https://hf-mirror.com/vietanhdev/segment-anything-onnx-models/resolve/main/mobile_sam_20230629.zip",
        ),
    ),
    (
        "mobile_sam_20230629_quant.zip",
        (
            "https://huggingface.co/vietanhdev/segment-anything-onnx-models/resolve/main/mobile_sam_20230629_quant.zip",
            "https://hf-mirror.com/vietanhdev/segment-anything-onnx-models/resolve/main/mobile_sam_20230629_quant.zip",
        ),
    ),
)

_lock = threading.Lock()
_encoder = None
_decoder = None
_encoder_input_name = "input_image"
_encoder_rank = 4
_decoder_inputs: dict[str, object] = {}
_embed_cache: dict[bytes, dict] = {}
_EMBED_CACHE_LIMIT = 4
_last_run: dict = {}


def last_run() -> dict:
    return dict(_last_run)


def _reset_last_run() -> None:
    global _last_run
    _last_run = {
        "family": "mobile",
        "encoder_ms": 0.0,
        "decoder_ms": 0.0,
        "cache_hit": False,
        "infer_ms": 0.0,
    }


def sam_enabled() -> bool:
    return os.environ.get("HIGHLIGHT_SAM", "1").strip() != "0"


def _allow_download() -> bool:
    if os.environ.get("HIGHLIGHT_SAM_DOWNLOAD", "1").strip() == "0":
        return False
    if "PYTEST_CURRENT_TEST" in os.environ:
        return False
    return True


def preprocess_shape(height: int, width: int, long_side: int = TARGET) -> tuple[int, int]:
    scale = long_side / max(height, width)
    return int(height * scale + 0.5), int(width * scale + 0.5)


def apply_coords(coords: np.ndarray, original_hw: tuple[int, int], target: int = TARGET) -> np.ndarray:
    old_h, old_w = original_hw
    new_h, new_w = preprocess_shape(old_h, old_w, target)
    out = np.asarray(coords, dtype=np.float32).copy()
    out[..., 0] *= new_w / old_w
    out[..., 1] *= new_h / old_h
    return out


def _resize_float(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    image = Image.fromarray(np.ascontiguousarray(mask, dtype=np.float32), mode="F")
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)


def _find_onnx(root: Path) -> tuple[Path, Path] | None:
    encoders = sorted(root.rglob("*encoder*.onnx"))
    decoders = sorted(root.rglob("*decoder*.onnx"))
    if not encoders:
        encoders = sorted(p for p in root.rglob("*.onnx") if "encoder" in p.name.lower() or p.stem.lower() == "encoder")
    if not decoders:
        decoders = sorted(p for p in root.rglob("*.onnx") if "decoder" in p.name.lower() or p.stem.lower() == "decoder")
    if encoders and decoders:
        return encoders[0], decoders[0]
    return None


def _download(url: str, dest: Path, timeout: int = 180) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "HighLight/0.1 (MobileSAM)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        written = 0
        last_mark = 0
        last_beat = time.monotonic()
        progress.report("download", percent=8, detail="开始下载模型")
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            handle.write(chunk)
            written += len(chunk)
            now = time.monotonic()
            if written - last_mark >= 1024 * 1024 or now - last_beat >= 0.4:
                last_mark = written
                last_beat = now
                mega = written / (1024 * 1024)
                if total:
                    print(f"  downloaded {mega:.0f}/{total / (1024 * 1024):.0f} MB", flush=True)
                    progress.report(
                        "download",
                        percent=8 + 16 * (written / total),
                        detail=f"已下载 {mega:.0f} / {total / (1024 * 1024):.0f} MB",
                    )
                else:
                    progress.report("download", percent=12, detail=f"已下载 {mega:.0f} MB")
    if total and written != total:
        tmp.unlink(missing_ok=True)
        raise OSError(f"incomplete download {written} / {total} bytes from {url}")
    if written < 1024 * 1024:
        tmp.unlink(missing_ok=True)
        raise OSError(f"download too small ({written} bytes) from {url}")
    tmp.replace(dest)


def ensure_model_files() -> tuple[Path, Path]:
    found = _find_onnx(_CACHE_DIR)
    if found:
        return found
    if not _allow_download():
        raise FileNotFoundError("MobileSAM ONNX weights are not cached")
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for filename, urls in _MODEL_ZIPS:
        zip_path = _CACHE_DIR / filename
        if not zip_path.exists():
            for url in urls:
                try:
                    print(f"downloading subject model from {url}", flush=True)
                    progress.report("download", percent=8, detail="正在下载 MobileSAM")
                    _download(url, zip_path)
                    break
                except Exception as exc:  # noqa: BLE001 — try the next mirror
                    last_error = exc
                    if zip_path.exists():
                        zip_path.unlink(missing_ok=True)
            else:
                continue
        try:
            progress.report("extract", percent=22, detail="正在解压 MobileSAM")
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(_CACHE_DIR)
        except zipfile.BadZipFile as exc:
            last_error = exc
            zip_path.unlink(missing_ok=True)
            continue
        found = _find_onnx(_CACHE_DIR)
        if found:
            return found
    raise FileNotFoundError(f"could not download MobileSAM ONNX ({last_error})")


def unload() -> None:
    """Drop MobileSAM sessions so a larger SAM 2.1 variant can fit in RAM."""
    global _encoder, _decoder, _embed_cache
    _encoder = None
    _decoder = None
    _embed_cache = {}
    gc.collect()


def _load_sessions() -> None:
    global _encoder, _decoder, _encoder_input_name, _encoder_rank, _decoder_inputs
    if _encoder is not None and _decoder is not None:
        return
    import onnxruntime as ort

    try:
        from highlight import sam2

        sam2.unload()
    except Exception:  # noqa: BLE001
        pass

    encoder_path, decoder_path = ensure_model_files()
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 4))
    providers = ["CPUExecutionProvider"]
    progress.report("load", percent=24, detail="正在加载 MobileSAM 到内存")
    with progress.pulse("load", 25, 40, detail="正在加载 MobileSAM 到内存"):
        _encoder = ort.InferenceSession(str(encoder_path), sess_options=options, providers=providers)
        _decoder = ort.InferenceSession(str(decoder_path), sess_options=options, providers=providers)
    encoder_input = _encoder.get_inputs()[0]
    _encoder_input_name = encoder_input.name
    _encoder_rank = len(encoder_input.shape)
    _decoder_inputs = {item.name: item for item in _decoder.get_inputs()}


def _fingerprint(rgb: np.ndarray) -> bytes:
    height, width = rgb.shape[:2]
    step_y = max(1, height // 64)
    step_x = max(1, width // 64)
    return hashlib.blake2s(np.ascontiguousarray(rgb[::step_y, ::step_x]).tobytes()).digest()


def _encoder_tensor(rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    height, width = rgb.shape[:2]
    new_h, new_w = preprocess_shape(height, width)
    resized = np.asarray(
        Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    if _encoder_rank == 3:
        return resized, (height, width), (new_h, new_w)
    normalized = (resized - PIXEL_MEAN) / PIXEL_STD
    chw = np.transpose(normalized, (2, 0, 1))
    padded = np.zeros((3, TARGET, TARGET), dtype=np.float32)
    padded[:, :new_h, :new_w] = chw
    return padded[None], (height, width), (new_h, new_w)


def _encode(rgb: np.ndarray) -> dict:
    key = _fingerprint(rgb)
    cached = _embed_cache.get(key)
    if cached is not None:
        _last_run["cache_hit"] = True
        if not _last_run.get("encoder_ms"):
            _last_run["encoder_ms"] = float(cached.get("encoder_ms") or 0.0)
        progress.report("decode", percent=80, detail="画面特征已缓存，正在抠轮廓")
        return cached
    _load_sessions()
    tensor, original_size, resized_size = _encoder_tensor(rgb)
    started = time.perf_counter()
    progress.report("encode", percent=46, detail="正在分析画面")
    with progress.pulse("encode", 47, 74, detail="正在分析画面"):
        embedding = _encoder.run(None, {_encoder_input_name: tensor})[0]
    encoder_ms = round((time.perf_counter() - started) * 1000.0, 1)
    payload = {
        "embedding": embedding,
        "original_size": original_size,
        "resized_size": resized_size,
        "encoder_ms": encoder_ms,
    }
    _last_run["cache_hit"] = False
    _last_run["encoder_ms"] = encoder_ms
    if len(_embed_cache) >= _EMBED_CACHE_LIMIT:
        _embed_cache.pop(next(iter(_embed_cache)))
    _embed_cache[key] = payload
    return payload


def _postprocess(low_res: np.ndarray, original_size: tuple[int, int], resized_size: tuple[int, int]) -> np.ndarray:
    upscaled = _resize_float(low_res, TARGET, TARGET)
    new_h, new_w = resized_size
    cropped = upscaled[:new_h, :new_w]
    orig_h, orig_w = original_size
    return _resize_float(cropped, orig_w, orig_h)


def _decode(embedding: dict, coords: np.ndarray, labels: np.ndarray) -> np.ndarray:
    _load_sessions()
    original_size = embedding["original_size"]
    resized_size = embedding["resized_size"]
    onnx_coord = apply_coords(coords.astype(np.float32), original_size)[None]
    onnx_label = labels.astype(np.float32)[None]
    names = [item.name for item in _decoder.get_outputs()]
    alias = {
        "image_embeddings": embedding["embedding"],
        "image_embedding": embedding["embedding"],
        "embeddings": embedding["embedding"],
        "point_coords": onnx_coord,
        "point_labels": onnx_label,
        "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
        "has_mask_input": np.zeros(1, dtype=np.float32),
        "orig_im_size": np.array(original_size, dtype=np.float32),
    }
    feeds = {}
    for name, spec in _decoder_inputs.items():
        if name not in alias:
            continue
        value = alias[name]
        shape = getattr(spec, "shape", None)
        if name == "has_mask_input" and shape is not None and len(shape) == 2:
            value = value.reshape(1, 1)
        feeds[name] = value
    started = time.perf_counter()
    progress.report("decode", percent=78, detail="正在抠出轮廓")
    outputs = _decoder.run(None, feeds)
    _last_run["decoder_ms"] = float(_last_run.get("decoder_ms") or 0.0) + round(
        (time.perf_counter() - started) * 1000.0, 1
    )
    by_name = dict(zip(names, outputs, strict=False))
    if "low_res_masks" in by_name:
        low = by_name["low_res_masks"]
        ious = by_name.get("iou_predictions")
        index = int(np.argmax(ious[0])) if ious is not None else 0
        logits = _postprocess(low[0, index], original_size, resized_size)
    else:
        masks = outputs[0]
        index = 0
        if "iou_predictions" in by_name:
            index = int(np.argmax(by_name["iou_predictions"][0]))
        logits = masks[0, index]
        if logits.shape != original_size:
            logits = _resize_float(logits, original_size[1], original_size[0])
    return logits


def _logits_to_mask(logits: np.ndarray) -> np.ndarray:
    mask = (logits > 0.0).astype(np.float32)
    if float(mask.sum()) < 16.0:
        # Soft fallback if the hard cut is empty.
        mask = 1.0 / (1.0 + np.exp(-np.clip(logits, -12.0, 12.0)))
    return mask


def _foreground_point(rgb: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float]:
    ix0, iy0, ix1, iy1 = (int(round(v)) for v in (x0, y0, x1, y1))
    height, width = rgb.shape[:2]
    ix0 = min(max(ix0, 0), width - 2)
    iy0 = min(max(iy0, 0), height - 2)
    ix1 = min(max(ix1, ix0 + 2), width)
    iy1 = min(max(iy1, iy0 + 2), height)
    crop = rgb[iy0:iy1, ix0:ix1]
    ch, cw = crop.shape[:2]
    band = max(2, int(0.12 * min(ch, cw)))
    border = np.concatenate(
        [
            crop[:band].reshape(-1, 3),
            crop[-band:].reshape(-1, 3),
            crop[:, :band].reshape(-1, 3),
            crop[:, -band:].reshape(-1, 3),
        ]
    ).astype(np.float32)
    dist = np.linalg.norm(crop.astype(np.float32) - border.mean(axis=0), axis=2)
    dist[:band, :] = 0
    dist[-band:, :] = 0
    dist[:, :band] = 0
    dist[:, -band:] = 0
    positive = dist[dist > 0]
    if positive.size == 0:
        return (ix0 + ix1) / 2.0, (iy0 + iy1) / 2.0
    thresh = float(np.quantile(positive, 0.7))
    ys, xs = np.where(dist >= thresh)
    if xs.size == 0:
        return (ix0 + ix1) / 2.0, (iy0 + iy1) / 2.0
    return ix0 + float(xs.mean()), iy0 + float(ys.mean())


def _interior_is_foreground(mask: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> bool:
    ix0, iy0, ix1, iy1 = (int(round(v)) for v in (x0, y0, x1, y1))
    height, width = mask.shape[:2]
    ix0 = min(max(ix0, 0), width - 2)
    iy0 = min(max(iy0, 0), height - 2)
    ix1 = min(max(ix1, ix0 + 2), width)
    iy1 = min(max(iy1, iy0 + 2), height)
    box = mask[iy0:iy1, ix0:ix1]
    bh, bw = box.shape
    inset_x = max(1, int(0.18 * bw))
    inset_y = max(1, int(0.18 * bh))
    inner = box[inset_y : bh - inset_y, inset_x : bw - inset_x]
    if inner.size < 16:
        return float(box.mean()) > 0.2
    inner_mean = float(inner.mean())
    return inner_mean > 0.35 and inner_mean + 0.08 >= float(box.mean())


def _run_prompt(rgb: np.ndarray, coords: np.ndarray, labels: np.ndarray) -> np.ndarray | None:
    with _lock:
        try:
            embedding = _encode(rgb)
            logits = _decode(embedding, coords, labels)
        except Exception as exc:  # noqa: BLE001
            print(f"MobileSAM failed: {exc}", flush=True)
            return None
    return _logits_to_mask(logits)


def predict_box(rgb: np.ndarray, rect_xyxy: tuple[float, float, float, float]) -> np.ndarray | None:
    """RGB uint8 image, box in pixel xyxy. Returns HxW float mask or None."""
    if not sam_enabled():
        return None
    _reset_last_run()
    x0, y0, x1, y1 = rect_xyxy
    box_coords = np.array([[x0, y0], [x1, y1], [0.0, 0.0]], dtype=np.float32)
    box_labels = np.array([2.0, 3.0, -1.0], dtype=np.float32)
    mask = _run_prompt(rgb, box_coords, box_labels)
    if mask is not None and _interior_is_foreground(mask, x0, y0, x1, y1):
        _last_run["infer_ms"] = float(_last_run.get("encoder_ms") or 0.0) + float(
            _last_run.get("decoder_ms") or 0.0
        )
        return mask
    px, py = _foreground_point(rgb, x0, y0, x1, y1)
    progress.report("refine", percent=88, detail="框内再点一次细化轮廓")
    point_coords = np.array([[px, py], [0.0, 0.0]], dtype=np.float32)
    point_labels = np.array([1.0, -1.0], dtype=np.float32)
    point_mask = _run_prompt(rgb, point_coords, point_labels)
    if point_mask is not None and float((point_mask > 0.5).sum()) >= 16.0:
        _last_run["infer_ms"] = float(_last_run.get("encoder_ms") or 0.0) + float(
            _last_run.get("decoder_ms") or 0.0
        )
        return point_mask
    _last_run["infer_ms"] = float(_last_run.get("encoder_ms") or 0.0) + float(
        _last_run.get("decoder_ms") or 0.0
    )
    return mask


def predict_point(rgb: np.ndarray, xy: tuple[float, float]) -> np.ndarray | None:
    if not sam_enabled():
        return None
    _reset_last_run()
    x, y = xy
    coords = np.array([[x, y], [0.0, 0.0]], dtype=np.float32)
    labels = np.array([1.0, -1.0], dtype=np.float32)
    mask = _run_prompt(rgb, coords, labels)
    _last_run["infer_ms"] = float(_last_run.get("encoder_ms") or 0.0) + float(
        _last_run.get("decoder_ms") or 0.0
    )
    return mask
