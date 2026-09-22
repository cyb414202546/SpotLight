"""SAM 3 tracker on CPU via Hugging Face Transformers.

Optional path: keep MobileSAM as the fallback. Weights are gated on
https://huggingface.co/facebook/sam3 (set HF_TOKEN after access is granted).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from highlight.sam import _allow_download, _fingerprint

MODEL_ID = os.environ.get("HIGHLIGHT_SAM3_MODEL", "facebook/sam3").strip() or "facebook/sam3"
_HF_HOME = Path.home() / ".cache" / "highlight" / "hf"

_lock = threading.Lock()
_model = None
_processor = None
_device = None
_load_attempted = False
_load_error: str | None = None
_embed_cache: dict[bytes, dict] = {}
_EMBED_CACHE_LIMIT = 2


def _in_pytest() -> bool:
    return "PYTEST_CURRENT_TEST" in os.environ and os.environ.get("HIGHLIGHT_SAM3_IN_TESTS", "").strip() != "1"


def _force_cpu() -> bool:
    return os.environ.get("HIGHLIGHT_SAM3_DEVICE", "cpu").strip().lower() in ("cpu", "1", "")


def available_error() -> str | None:
    if _in_pytest():
        return "pytest"
    if os.environ.get("HIGHLIGHT_SAM3", "1").strip() == "0":
        return "disabled"
    return _load_error


def _mark_unavailable(message: str) -> None:
    global _load_error
    _load_error = message
    print(f"SAM3 unavailable: {message}", flush=True)


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _device_and_dtype():
    import torch

    if _force_cpu():
        return torch.device("cpu"), torch.float32
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float32
    return torch.device("cpu"), torch.float32


def _from_pretrained(cls, model_id: str, **kwargs):
    token = _hf_token()
    if token:
        kwargs.setdefault("token", token)
    kwargs.setdefault("local_files_only", not _allow_download())
    try:
        return cls.from_pretrained(model_id, **kwargs)
    except Exception as first:  # noqa: BLE001
        text = str(first).lower()
        if "gated" in text or "401" in text or "403" in text:
            raise first
        endpoint = os.environ.get("HF_ENDPOINT")
        if endpoint == "https://hf-mirror.com":
            raise first
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        try:
            print("SAM3 retrying download via hf-mirror.com", flush=True)
            return cls.from_pretrained(model_id, **kwargs)
        except Exception:  # noqa: BLE001
            raise first
        finally:
            if endpoint is None:
                os.environ.pop("HF_ENDPOINT", None)
            else:
                os.environ["HF_ENDPOINT"] = endpoint


def _load() -> bool:
    global _model, _processor, _device, _load_attempted, _load_error
    if _model is not None and _processor is not None:
        return True
    if _load_attempted:
        return False
    _load_attempted = True
    if _in_pytest():
        _load_error = "pytest"
        return False
    if os.environ.get("HIGHLIGHT_SAM3", "1").strip() == "0":
        _load_error = "disabled"
        return False
    try:
        import torch
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    except ImportError as exc:
        _mark_unavailable(
            f"缺少依赖 ({exc})。CPU 试用：uv sync --extra sam3"
        )
        return False

    os.environ.setdefault("HF_HOME", str(_HF_HOME))
    _HF_HOME.mkdir(parents=True, exist_ok=True)
    device, dtype = _device_and_dtype()
    threads = max(1, min(8, os.cpu_count() or 4))
    torch.set_num_threads(threads)
    print(f"loading SAM3 tracker {MODEL_ID} on {device} (fp32, threads={threads})", flush=True)
    started = time.perf_counter()
    try:
        processor = _from_pretrained(Sam3TrackerProcessor, MODEL_ID)
        model = _from_pretrained(
            Sam3TrackerModel,
            MODEL_ID,
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
        model.to(device)
        model.eval()
    except Exception as exc:  # noqa: BLE001
        text = str(exc)
        lower = text.lower()
        if "401" in text or "403" in text or "gated" in lower or "restricted" in lower:
            _mark_unavailable(
                "权重在 Hugging Face 上需申请 https://huggingface.co/facebook/sam3 ，"
                "通过后设置 HF_TOKEN 再重启"
            )
        else:
            _mark_unavailable(text)
        return False
    _processor = processor
    _model = model
    _device = device
    print(f"SAM3 ready in {time.perf_counter() - started:.1f}s", flush=True)
    return True


def _best_mask(outputs, original_sizes) -> np.ndarray | None:
    masks = _processor.post_process_masks(
        outputs.pred_masks.detach().cpu(),
        original_sizes,
    )[0]
    if hasattr(masks, "detach"):
        masks_np = masks.detach().cpu().float().numpy()
    else:
        masks_np = np.asarray(masks, dtype=np.float32)
    if masks_np.size == 0:
        return None
    while masks_np.ndim > 3:
        masks_np = masks_np[0]
    if masks_np.ndim == 2:
        chosen = masks_np
    else:
        scores = getattr(outputs, "iou_scores", None)
        index = 0
        if scores is not None:
            score_np = scores.detach().cpu().float().numpy().reshape(-1)
            if score_np.size:
                index = int(score_np.argmax())
                index = min(index, masks_np.shape[0] - 1)
        chosen = masks_np[index]
    mask = chosen.astype(np.float32, copy=False)
    if mask.max() > 1.0:
        mask = (mask > 0.0).astype(np.float32)
    return mask


def _prompt_inputs(**kwargs):
    encoded = _processor(return_tensors="pt", **kwargs)
    feeds = {}
    for key, value in encoded.items():
        if key in ("pixel_values", "original_sizes"):
            continue
        if hasattr(value, "to"):
            feeds[key] = value.to(_device)
        else:
            feeds[key] = value
    return feeds, encoded.get("original_sizes")


def _embeddings_for(rgb: np.ndarray) -> dict | None:
    if not _load():
        return None
    import torch

    key = _fingerprint(rgb)
    cached = _embed_cache.get(key)
    if cached is not None:
        return cached
    image = Image.fromarray(rgb)
    encoded = _processor(images=image, return_tensors="pt")
    pixel_values = encoded["pixel_values"].to(_device)
    started = time.perf_counter()
    with torch.inference_mode():
        embeddings = _model.get_image_embeddings(pixel_values)
    print(f"SAM3 encoder {time.perf_counter() - started:.1f}s", flush=True)
    stored = [item.detach().contiguous() for item in embeddings]
    payload = {
        "embeddings": stored,
        "original_sizes": encoded["original_sizes"],
        "height": rgb.shape[0],
        "width": rgb.shape[1],
    }
    if len(_embed_cache) >= _EMBED_CACHE_LIMIT:
        _embed_cache.pop(next(iter(_embed_cache)))
    _embed_cache[key] = payload
    return payload


def _run(rgb: np.ndarray, **prompt) -> np.ndarray | None:
    import torch

    with _lock:
        try:
            packed = _embeddings_for(rgb)
            if packed is None:
                return None
            feeds, _sizes = _prompt_inputs(
                original_sizes=packed["original_sizes"],
                **prompt,
            )
            feeds["image_embeddings"] = packed["embeddings"]
            feeds["multimask_output"] = True
            started = time.perf_counter()
            with torch.inference_mode():
                outputs = _model(**feeds)
            print(f"SAM3 decoder {time.perf_counter() - started:.1f}s", flush=True)
            mask = _best_mask(outputs, packed["original_sizes"])
        except Exception as exc:  # noqa: BLE001
            print(f"SAM3 failed: {exc}", flush=True)
            return None
    if mask is None:
        return None
    height, width = rgb.shape[:2]
    if mask.shape != (height, width):
        image = Image.fromarray(np.ascontiguousarray(mask, dtype=np.float32), mode="F")
        mask = np.asarray(
            image.resize((width, height), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    return mask


def predict_box(rgb: np.ndarray, rect_xyxy: tuple[float, float, float, float]) -> np.ndarray | None:
    if _in_pytest() or os.environ.get("HIGHLIGHT_SAM3", "1").strip() == "0":
        return None
    x0, y0, x1, y1 = (float(v) for v in rect_xyxy)
    return _run(rgb, input_boxes=[[[x0, y0, x1, y1]]])


def predict_point(rgb: np.ndarray, xy: tuple[float, float]) -> np.ndarray | None:
    if _in_pytest() or os.environ.get("HIGHLIGHT_SAM3", "1").strip() == "0":
        return None
    x, y = (float(v) for v in xy)
    return _run(rgb, input_points=[[[[x, y]]]], input_labels=[[[1]]])
