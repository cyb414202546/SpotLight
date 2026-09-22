"""Fixed highlight gain curves in linear light.

Three named presets share the same shape: g(L)=1 below ``knee``, then a
smoothstep up to ``max_boost``. ``normal`` is the original HighLight curve.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

REC709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

PresetKey = str
CurveMode = Literal["highlight", "global", "subject"]


@dataclass(frozen=True)
class HighlightCurve:
    """Luminance-dependent gain applied in linear RGB.

    ``g(L)`` stays at 1.0 below ``knee``, then rises with a smoothstep to
    ``max_boost`` at ``shoulder``.
    """

    max_boost: float = 4.0
    knee: float = 0.50
    shoulder: float = 0.95
    power: float = 1.0
    mode: CurveMode = "highlight"

    def __post_init__(self) -> None:
        if self.max_boost < 1.0:
            raise ValueError("max_boost must be >= 1")
        if self.mode not in ("highlight", "global", "subject"):
            raise ValueError("mode must be 'highlight', 'global', or 'subject'")
        if not 0.0 <= self.knee < self.shoulder <= 1.0:
            raise ValueError("need 0 <= knee < shoulder <= 1")
        if self.power <= 0:
            raise ValueError("power must be > 0")

    def gain(self, luma: np.ndarray) -> np.ndarray:
        """Return per-pixel linear gain, same shape as ``luma``."""
        if self.mode == "global":
            return np.full_like(luma, np.float32(self.max_boost), dtype=np.float32)
        t = np.clip(
            (luma - self.knee) / (self.shoulder - self.knee),
            0.0,
            1.0,
        )
        s = t * t * (3.0 - 2.0 * t)
        if self.power != 1.0:
            s = np.power(s, self.power)
        return np.float32(1.0 + (self.max_boost - 1.0) * s)


# English keys are canonical. Chinese labels are aliases for CLI / UI.
PRESETS: dict[str, HighlightCurve] = {
    "soft": HighlightCurve(max_boost=2.0, knee=0.62, shoulder=0.97, power=1.25),
    "normal": HighlightCurve(max_boost=4.0, knee=0.50, shoulder=0.95, power=1.0),
    "bright": HighlightCurve(max_boost=8.0, knee=0.35, shoulder=0.90, power=0.75),
}

PRESET_LABELS: dict[str, str] = {
    "soft": "柔和",
    "normal": "普通",
    "bright": "明亮",
}

PRESET_ALIASES: dict[str, str] = {
    "soft": "soft",
    "normal": "normal",
    "bright": "bright",
    "柔和": "soft",
    "普通": "normal",
    "明亮": "bright",
}

PRESET_ORDER: tuple[str, ...] = ("soft", "normal", "bright")

MODE_LABELS: dict[str, str] = {
    "highlight": "高光提亮",
    "global": "全局提亮",
    "subject": "主体提亮",
}

MODE_ALIASES: dict[str, str] = {
    "highlight": "highlight",
    "global": "global",
    "subject": "subject",
    "高光": "highlight",
    "高光曲线": "highlight",
    "高光提亮": "highlight",
    "全局": "global",
    "全局提亮": "global",
    "主体": "subject",
    "主体提亮": "subject",
}


def resolve_mode(name: str) -> str:
    token = name.strip()
    key = MODE_ALIASES.get(token) or MODE_ALIASES.get(token.lower())
    if key is None:
        raise ValueError(
            "mode must be 高光提亮 (highlight), 全局提亮 (global), or 主体提亮 (subject)"
        )
    return key


def resolve_preset(name: str) -> tuple[str, HighlightCurve]:
    token = name.strip()
    key = PRESET_ALIASES.get(token) or PRESET_ALIASES.get(token.lower())
    if key is None:
        allowed = "、".join(f"{PRESET_LABELS[k]} ({k})" for k in PRESET_ORDER)
        raise ValueError(f"unknown preset {name!r}; expected one of {allowed}")
    return key, PRESETS[key]


def curve_with_overrides(
    preset: str = "normal",
    *,
    mode: str = "highlight",
    max_boost: float | None = None,
    knee: float | None = None,
    shoulder: float | None = None,
    power: float | None = None,
) -> tuple[str, HighlightCurve]:
    key, curve = resolve_preset(preset)
    curve = replace(curve, mode=resolve_mode(mode))
    updates = {
        name: value
        for name, value in (
            ("max_boost", max_boost),
            ("knee", knee),
            ("shoulder", shoulder),
            ("power", power),
        )
        if value is not None
    }
    if updates:
        curve = replace(curve, **updates)
    return key, curve


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    x = np.clip(srgb, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


def rec709_luma(linear_rgb: np.ndarray) -> np.ndarray:
    return np.matmul(linear_rgb, REC709_LUMA)


def apply_curve(
    linear_rgb: np.ndarray,
    curve: HighlightCurve,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Multiply linear RGB by gain. Output is still relative to SDR white=1."""
    if curve.mode == "subject":
        if mask is None:
            raise ValueError("subject mode requires a mask")
        coverage = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
        if coverage.shape != linear_rgb.shape[:2]:
            raise ValueError("mask shape must match image")
        gain = np.float32(1.0) + np.float32(curve.max_boost - 1.0) * coverage
        return linear_rgb * gain[..., np.newaxis]
    if curve.mode == "global":
        return linear_rgb * np.float32(curve.max_boost)
    luma = np.clip(rec709_luma(linear_rgb), 1e-6, 1.0)
    gain = curve.gain(luma)[..., np.newaxis]
    return linear_rgb * gain
