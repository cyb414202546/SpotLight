"""SAM 2.1 (ONNX) for box / click prompts on CPU.

Tiny / Small / Base+ / Large share the same encoder–decoder I/O. Weights come
from the AnyLabeling/samexporter exports and are downloaded on first use.
MobileSAM in ``highlight.sam`` stays the default and is not replaced.
"""

from __future__ import annotations

import gc
import os
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from highlight.sam import (
    _allow_download,
    _download,
    _find_onnx,
    _fingerprint,
    _foreground_point,
    _interior_is_foreground,
    _logits_to_mask,
    _resize_float,
    sam_enabled,
)
from highlight import progress

TARGET = 1024
PIXEL_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
PIXEL_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_CACHE_ROOT = Path.home() / ".cache" / "highlight" / "sam2.1"
_REPO = "vietanhdev/segment-anything-2.1-onnx-models"
_MIRRORS = (
    "https://huggingface.co",
    "https://hf-mirror.com",
)


def _zip_ok(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except zipfile.BadZipFile:
        return False


def _download_hub(filename: str, dest: Path) -> None:
    import shutil

    from huggingface_hub import hf_hub_download

    print(f"downloading {filename} via huggingface_hub", flush=True)
    progress.report("download", percent=8, detail="正在从 Hugging Face 下载模型")
    with progress.pulse("download", 9, 20, detail="正在从 Hugging Face 下载模型"):
        fetched = hf_hub_download(
            repo_id=_REPO,
            filename=filename,
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fetched, dest)


VARIANTS: dict[str, dict[str, str]] = {
    "tiny": {
        "zip": "sam2.1_hiera_tiny_20260221.zip",
        "label": "SAM 2.1 Tiny",
    },
    "small": {
        "zip": "sam2.1_hiera_small_20260221.zip",
        "label": "SAM 2.1 Small",
    },
    "base": {
        "zip": "sam2.1_hiera_base_plus_20260221.zip",
        "label": "SAM 2.1 Base+",
    },
    "large": {
        "zip": "sam2.1_hiera_large_20260221.zip",
        "label": "SAM 2.1 Large",
    },
}

_lock = threading.Lock()
_sessions: dict[str, dict] = {}
_embed_cache: dict[tuple[str, bytes], dict] = {}
_EMBED_CACHE_LIMIT = 2
_last_run: dict = {}


def last_run() -> dict:
    return dict(_last_run)


def _reset_last_run(variant: str) -> None:
    global _last_run
    _last_run = {
        "family": "sam2",
        "variant": variant,
        "encoder_ms": 0.0,
        "decoder_ms": 0.0,
        "cache_hit": False,
        "infer_ms": 0.0,
    }


def _variant_or_raise(variant: str) -> str:
    key = (variant or "tiny").strip().lower()
    if key in ("base+", "base_plus", "b+"):
        key = "base"
    if key not in VARIANTS:
        raise ValueError(f"unknown SAM 2.1 variant: {variant}")
    return key


def ensure_model_files(variant: str) -> tuple[Path, Path]:
    key = _variant_or_raise(variant)
    cache_dir = _CACHE_ROOT / key
    found = _find_onnx(cache_dir)
    if found:
        return found
    if not _allow_download():
        raise FileNotFoundError(f"SAM 2.1 {key} ONNX weights are not cached")
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = VARIANTS[key]["zip"]
    zip_path = cache_dir / filename
    last_error: Exception | None = None
    sources: list[tuple[str, str]] = [("huggingface_hub", "hub")]
    sources.extend((f"{origin}/{_REPO}/resolve/main/{filename}", "url") for origin in _MIRRORS)
    if zip_path.exists() and not _zip_ok(zip_path):
        zip_path.unlink(missing_ok=True)
    if not zip_path.exists():
        for source, kind in sources:
            try:
                if kind == "hub":
                    _download_hub(filename, zip_path)
                else:
                    print(f"downloading {VARIANTS[key]['label']} from {source}", flush=True)
                    progress.report("download", percent=8, detail=f"正在下载 {VARIANTS[key]['label']}")
                    _download(source, zip_path, timeout=900)
                if not _zip_ok(zip_path):
                    raise zipfile.BadZipFile("corrupt zip")
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(f"  failed: {exc}", flush=True)
                zip_path.unlink(missing_ok=True)
        else:
            raise FileNotFoundError(f"could not download SAM 2.1 {key} ({last_error})")
    try:
        progress.report("extract", percent=22, detail=f"正在解压 {VARIANTS[key]['label']}")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(cache_dir)
    except zipfile.BadZipFile as exc:
        zip_path.unlink(missing_ok=True)
        raise FileNotFoundError(f"SAM 2.1 {key} zip was corrupt") from exc
    found = _find_onnx(cache_dir)
    if found:
        return found
    raise FileNotFoundError(f"SAM 2.1 {key} zip had no encoder/decoder ONNX ({last_error})")


def _drop_sessions_locked(variant: str | None = None) -> None:
    if variant is None:
        _sessions.clear()
        _embed_cache.clear()
        return
    key = _variant_or_raise(variant)
    _sessions.pop(key, None)
    for cache_key in [item for item in _embed_cache if item[0] == key]:
        _embed_cache.pop(cache_key, None)


def unload(variant: str | None = None) -> None:
    """Drop ONNX sessions so a larger variant can fit in RAM."""
    with _lock:
        _drop_sessions_locked(variant)
    gc.collect()


def _session_options(variant: str = "tiny"):
    import onnxruntime as ort

    options = ort.SessionOptions()
    cpu_count = os.cpu_count() or 4
    if variant == "large":
        options.intra_op_num_threads = max(1, min(4, cpu_count))
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.enable_mem_pattern = False
        options.enable_cpu_mem_arena = False
    else:
        options.intra_op_num_threads = max(1, min(8, cpu_count))
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def _oom_message(variant: str) -> str:
    if variant == "large":
        return "SAM 2.1 Large 内存不足，请改用 Tiny 或 Small，必要时重启服务"
    if variant == "base":
        return "SAM 2.1 Base+ 内存不足，请改用 Tiny 或 Small"
    return f"SAM 2.1 {variant} 内存不足，请改用更小的模型"


def _looks_like_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(
        token in text
        for token in (
            "memoryerror",
            "out of memory",
            "bad alloc",
            "not enough memory",
            "std::bad_alloc",
            "failed to allocate",
            "oom",
        )
    )


def _load(variant: str) -> dict:
    key = _variant_or_raise(variant)
    packed = _sessions.get(key)
    if packed is not None:
        return packed
    import onnxruntime as ort

    for other in [name for name in _sessions if name != key]:
        _sessions.pop(other, None)
    for cache_key in [item for item in _embed_cache if item[0] != key]:
        _embed_cache.pop(cache_key, None)
    gc.collect()

    try:
        from highlight import sam

        sam.unload()
    except Exception:  # noqa: BLE001
        pass

    encoder_path, decoder_path = ensure_model_files(key)
    options = _session_options(key)
    providers = ["CPUExecutionProvider"]
    print(f"loading {VARIANTS[key]['label']} on CPU", flush=True)
    started = time.perf_counter()
    encoder = decoder = None
    progress.report("load", percent=24, detail=f"正在加载 {VARIANTS[key]['label']} 到内存")
    try:
        with progress.pulse("load", 25, 40, detail=f"正在加载 {VARIANTS[key]['label']} 到内存"):
            encoder = ort.InferenceSession(str(encoder_path), sess_options=options, providers=providers)
            decoder = ort.InferenceSession(str(decoder_path), sess_options=options, providers=providers)
    except Exception:
        del encoder, decoder
        gc.collect()
        raise
    encoder_input = encoder.get_inputs()[0]
    height = encoder_input.shape[2] if len(encoder_input.shape) > 2 else TARGET
    width = encoder_input.shape[3] if len(encoder_input.shape) > 3 else TARGET
    try:
        enc_h = int(height)
        enc_w = int(width)
    except (TypeError, ValueError):
        enc_h = enc_w = TARGET
    packed = {
        "encoder": encoder,
        "decoder": decoder,
        "encoder_input": encoder_input.name,
        "encoder_type": getattr(encoder_input, "type", "") or "",
        "encoder_size": (enc_h, enc_w),
        "decoder_inputs": {item.name: item for item in decoder.get_inputs()},
        "encoder_outputs": [item.name for item in encoder.get_outputs()],
        "decoder_outputs": [item.name for item in decoder.get_outputs()],
    }
    _sessions[key] = packed
    print(
        f"{VARIANTS[key]['label']} ready in {time.perf_counter() - started:.1f}s "
        f"enc_in={encoder_input.name}{tuple(encoder_input.shape)} "
        f"enc_out={packed['encoder_outputs']} dec_in={list(packed['decoder_inputs'])}",
        flush=True,
    )
    return packed


def _encoder_tensor(rgb: np.ndarray, size: tuple[int, int], tensor_type: str) -> np.ndarray:
    enc_h, enc_w = size
    resized = np.asarray(
        Image.fromarray(rgb).resize((enc_w, enc_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    if "uint8" in tensor_type:
        chw = np.transpose(np.clip(resized, 0, 255).astype(np.uint8), (2, 0, 1))
        return chw[None]
    normalized = (resized / 255.0 - PIXEL_MEAN) / PIXEL_STD
    chw = np.transpose(normalized.astype(np.float32), (2, 0, 1))
    return chw[None]


def _first_named(by_name: dict, *keys: str):
    for key in keys:
        if key in by_name and by_name[key] is not None:
            return by_name[key]
    return None


def _pick_encoder_outputs(names: list[str], outputs: list[np.ndarray]) -> dict:
    by_name = dict(zip(names, outputs, strict=False))
    embed = _first_named(by_name, "image_embed", "image_embedding", "image_embeddings", "embeddings")
    feat0 = _first_named(by_name, "high_res_feats_0", "high_res_feat_0")
    feat1 = _first_named(by_name, "high_res_feats_1", "high_res_feat_1")
    if embed is not None and feat0 is not None and feat1 is not None:
        return {
            "image_embed": embed,
            "high_res_feats_0": feat0,
            "high_res_feats_1": feat1,
        }
    # samexporter SAM2 ONNX: output0=feat0, output1=feat1, output2=embed
    if len(outputs) >= 3:
        return {
            "high_res_feats_0": outputs[0],
            "high_res_feats_1": outputs[1],
            "image_embed": outputs[2],
        }
    raise RuntimeError("SAM 2.1 encoder did not return embed + two high-res maps")


def _encode(rgb: np.ndarray, variant: str) -> dict:
    key = _variant_or_raise(variant)
    cache_key = (key, _fingerprint(rgb))
    cached = _embed_cache.get(cache_key)
    if cached is not None:
        _last_run["cache_hit"] = True
        if not _last_run.get("encoder_ms"):
            _last_run["encoder_ms"] = float(cached.get("encoder_ms") or 0.0)
        progress.report("decode", percent=80, detail="画面特征已缓存，正在抠轮廓")
        return cached
    packed = _load(key)
    tensor = _encoder_tensor(rgb, packed["encoder_size"], packed["encoder_type"])
    started = time.perf_counter()
    progress.report("encode", percent=46, detail=f"正在分析画面（{VARIANTS[key]['label']}）")
    with progress.pulse("encode", 47, 74, detail=f"正在分析画面（{VARIANTS[key]['label']}）"):
        outputs = packed["encoder"].run(None, {packed["encoder_input"]: tensor})
    encoder_ms = round((time.perf_counter() - started) * 1000.0, 1)
    print(f"SAM 2.1 {key} encoder {encoder_ms / 1000.0:.2f}s", flush=True)
    features = _pick_encoder_outputs(packed["encoder_outputs"], outputs)
    payload = {
        **features,
        "original_size": (rgb.shape[0], rgb.shape[1]),
        "encoder_size": packed["encoder_size"],
        "encoder_ms": encoder_ms,
    }
    _last_run["cache_hit"] = False
    _last_run["encoder_ms"] = encoder_ms
    cache_limit = 1 if key == "large" else _EMBED_CACHE_LIMIT
    if len(_embed_cache) >= cache_limit:
        _embed_cache.pop(next(iter(_embed_cache)))
    _embed_cache[cache_key] = payload
    return payload


def _scale_points(coords: np.ndarray, original_hw: tuple[int, int], encoder_hw: tuple[int, int]) -> np.ndarray:
    orig_h, orig_w = original_hw
    enc_h, enc_w = encoder_hw
    out = np.asarray(coords, dtype=np.float32).copy()
    out[..., 0] *= enc_w / max(orig_w, 1)
    out[..., 1] *= enc_h / max(orig_h, 1)
    return out


def _pad_points(coords: np.ndarray, labels: np.ndarray, minimum: int = 2) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(coords, dtype=np.float32)
    if points.ndim == 1:
        points = points.reshape(1, 2)
    label_arr = np.asarray(labels, dtype=np.float32).reshape(-1)
    while points.shape[0] < minimum:
        points = np.concatenate([points, np.zeros((1, 2), dtype=np.float32)], axis=0)
        label_arr = np.concatenate([label_arr, np.array([-1.0], dtype=np.float32)])
    return points, label_arr


def _cast_feed(spec, value: np.ndarray) -> np.ndarray:
    arr = np.asarray(value)
    type_name = (getattr(spec, "type", "") or "").lower()
    if "int64" in type_name:
        arr = arr.astype(np.int64, copy=False)
    elif "int32" in type_name:
        arr = arr.astype(np.int32, copy=False)
    else:
        arr = arr.astype(np.float32, copy=False)
    shape = getattr(spec, "shape", None)
    if shape is None:
        return arr
    try:
        rank = len(shape)
    except TypeError:
        return arr
    name = getattr(spec, "name", "") or ""
    if name == "has_mask_input" and rank == 2 and arr.ndim == 1:
        return arr.reshape(1, 1)
    if rank == 2 and arr.ndim == 1:
        return arr.reshape(1, -1)
    if rank == 1 and arr.ndim == 2 and arr.shape[0] == 1:
        return arr.reshape(-1)
    return arr


def _decode(embedding: dict, variant: str, coords: np.ndarray, labels: np.ndarray) -> np.ndarray:
    packed = _load(variant)
    points, labels_arr = _pad_points(coords, labels)
    onnx_coord = _scale_points(points, embedding["original_size"], embedding["encoder_size"])[None]
    onnx_label = labels_arr[None]
    enc_h, enc_w = embedding["encoder_size"]
    orig_h, orig_w = embedding["original_size"]
    alias = {
        "image_embed": embedding["image_embed"],
        "image_embedding": embedding["image_embed"],
        "image_embeddings": embedding["image_embed"],
        "high_res_feats_0": embedding["high_res_feats_0"],
        "high_res_feat_0": embedding["high_res_feats_0"],
        "high_res_feats_1": embedding["high_res_feats_1"],
        "high_res_feat_1": embedding["high_res_feats_1"],
        "point_coords": onnx_coord,
        "point_labels": onnx_label,
        "mask_input": np.zeros((1, 1, max(1, enc_h // 4), max(1, enc_w // 4)), dtype=np.float32),
        "has_mask_input": np.zeros(1, dtype=np.float32),
        "orig_im_size": np.array([orig_h, orig_w], dtype=np.float32),
    }
    feeds = {}
    for name, spec in packed["decoder_inputs"].items():
        if name not in alias:
            continue
        feeds[name] = _cast_feed(spec, alias[name])
    started = time.perf_counter()
    progress.report("decode", percent=78, detail="正在抠出轮廓")
    outputs = packed["decoder"].run(None, feeds)
    decoder_ms = round((time.perf_counter() - started) * 1000.0, 1)
    _last_run["decoder_ms"] = float(_last_run.get("decoder_ms") or 0.0) + decoder_ms
    print(f"SAM 2.1 {variant} decoder {decoder_ms / 1000.0:.2f}s", flush=True)
    names = packed["decoder_outputs"]
    by_name = dict(zip(names, outputs, strict=False))
    masks = _first_named(by_name, "masks", "low_res_masks")
    if masks is None:
        masks = outputs[0]
    ious = _first_named(by_name, "iou_predictions", "scores")
    if ious is None and len(outputs) > 1:
        ious = outputs[1]
    index = 0
    if ious is not None:
        score = np.asarray(ious).reshape(-1)
        if score.size:
            index = int(np.argmax(score))
    while masks.ndim > 2 and masks.shape[0] == 1:
        masks = masks[0]
    if masks.ndim == 3:
        index = min(index, masks.shape[0] - 1)
        logits = masks[index]
    else:
        logits = masks
    orig_h, orig_w = embedding["original_size"]
    if logits.shape != (orig_h, orig_w):
        logits = _resize_float(np.asarray(logits, dtype=np.float32), orig_w, orig_h)
    return logits


def _run_prompt(
    rgb: np.ndarray,
    variant: str,
    coords: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray | None:
    if not sam_enabled():
        return None
    with _lock:
        try:
            embedding = _encode(rgb, variant)
            logits = _decode(embedding, variant, coords, labels)
        except MemoryError as exc:
            _drop_sessions_locked(variant)
            gc.collect()
            print(f"SAM 2.1 {variant} out of memory: {exc}", flush=True)
            raise RuntimeError(_oom_message(variant)) from exc
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"SAM 2.1 {variant} failed: {exc}", flush=True)
            if _looks_like_oom(exc):
                _drop_sessions_locked(variant)
                gc.collect()
                raise RuntimeError(_oom_message(variant)) from exc
            raise RuntimeError(f"分割模型推理失败：{exc}") from exc
    return _logits_to_mask(logits)


def _finish_last_run() -> None:
    _last_run["infer_ms"] = float(_last_run.get("encoder_ms") or 0.0) + float(
        _last_run.get("decoder_ms") or 0.0
    )


def predict_box(
    rgb: np.ndarray,
    rect_xyxy: tuple[float, float, float, float],
    variant: str = "tiny",
) -> np.ndarray | None:
    if not sam_enabled():
        return None
    key = _variant_or_raise(variant)
    _reset_last_run(key)
    x0, y0, x1, y1 = rect_xyxy
    box_coords = np.array([[x0, y0], [x1, y1]], dtype=np.float32)
    box_labels = np.array([2.0, 3.0], dtype=np.float32)
    mask = _run_prompt(rgb, key, box_coords, box_labels)
    if mask is not None and _interior_is_foreground(mask, x0, y0, x1, y1):
        _finish_last_run()
        return mask
    px, py = _foreground_point(rgb, x0, y0, x1, y1)
    progress.report("refine", percent=88, detail="框内再点一次细化轮廓")
    point_mask = _run_prompt(
        rgb,
        key,
        np.array([[px, py]], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
    )
    _finish_last_run()
    if point_mask is not None and float((point_mask > 0.5).sum()) >= 16.0:
        return point_mask
    return mask


def predict_point(
    rgb: np.ndarray,
    xy: tuple[float, float],
    variant: str = "tiny",
) -> np.ndarray | None:
    if not sam_enabled():
        return None
    key = _variant_or_raise(variant)
    _reset_last_run(key)
    x, y = xy
    mask = _run_prompt(
        rgb,
        key,
        np.array([[x, y]], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
    )
    _finish_last_run()
    return mask
