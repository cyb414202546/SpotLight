"""Render the SDR before/after strip used in the GitHub README.

GitHub's image proxy is SDR and strips Ultra HDR gain maps, so the README
cannot show the real headroom. These panels clip the HDR intent at SDR white:
highlights that the curve lifts past 1.0 become white, and darker pixels stay.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from highlight.convert import convert_sdr
from highlight.curve import curve_with_overrides
from highlight.jpeg_uhdr import encode_ultra_hdr


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    x = np.clip(linear, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "preview"
WIDTH = 520
HEIGHT = 340


def _linear_to_srgb_uint8(linear: np.ndarray) -> np.ndarray:
    clipped = np.clip(linear, 0.0, 1.0)
    encoded = linear_to_srgb(clipped)
    return np.clip(np.round(encoded * 255.0), 0, 255).astype(np.uint8)


def _srgb_u8(red: float, green: float, blue: float) -> np.ndarray:
    return np.array([red, green, blue], dtype=np.float32) / 255.0


def make_scene(width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """Dark interior and a window ramp from midtones up to near SDR white."""
    y, x = np.mgrid[0:height, 0:width]
    nx = x / max(width - 1, 1)
    ny = y / max(height - 1, 1)
    rgb = np.empty((height, width, 3), dtype=np.float32)

    wall_top = _srgb_u8(28, 32, 48)
    wall_bottom = _srgb_u8(18, 16, 22)
    rgb[:] = wall_top * (1.0 - ny[..., None]) + wall_bottom * ny[..., None]

    win = (nx > 0.08) & (nx < 0.62) & (ny > 0.08) & (ny < 0.62)
    across = np.clip((nx - 0.08) / 0.54, 0.0, 1.0)
    # sRGB ramp from midtones to near-white. Each preset clips to white earlier.
    level = np.float32(0.49 + 0.50 * across)
    rgb[win] = np.stack((level, level * 0.97, level * 0.90), axis=-1)[win]

    frame = (
        ((nx > 0.06) & (nx < 0.64) & (ny > 0.06) & (ny < 0.66))
        & ~win
    )
    rgb[frame] = _srgb_u8(72, 58, 46)

    sill = (nx > 0.06) & (nx < 0.70) & (ny > 0.64) & (ny < 0.72)
    rgb[sill] = _srgb_u8(96, 78, 62)

    vase = ((nx - 0.78) ** 2) / (0.10**2) + ((ny - 0.58) ** 2) / (0.16**2) <= 1.0
    vase &= ny > 0.50
    rgb[vase] = _srgb_u8(58, 96, 78)
    neck = (np.abs(nx - 0.78) < 0.035) & (ny > 0.40) & (ny < 0.54)
    rgb[neck] = _srgb_u8(48, 82, 66)

    bloom = np.exp(-((nx - 0.78) ** 2) / (2 * 0.012**2) - ((ny - 0.36) ** 2) / (2 * 0.02**2))
    stem = (np.abs(nx - 0.78) < 0.008) & (ny > 0.28) & (ny < 0.42)
    flower = ((nx - 0.78) ** 2 + (ny - 0.30) ** 2) <= 0.03**2
    rgb[stem] = _srgb_u8(36, 70, 42)
    rgb[flower] = _srgb_u8(186, 72, 64)
    lamp = np.exp(-((nx - 0.90) ** 2) / (2 * 0.045**2) - ((ny - 0.78) ** 2) / (2 * 0.07**2))
    glow = _srgb_u8(255, 196, 110)
    rgb += glow * (lamp * 0.55)[..., None]
    shade = ((nx - 0.90) ** 2) / (0.055**2) + ((ny - 0.74) ** 2) / (0.045**2) <= 1.0
    rgb[shade] = np.maximum(rgb[shade], _srgb_u8(196, 142, 78))
    rgb += _srgb_u8(255, 220, 160) * (bloom * 0.35)[..., None]

    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _preview(scene: np.ndarray, preset: str) -> np.ndarray:
    _, curve = curve_with_overrides(preset, mode="highlight")
    conversion = convert_sdr(scene, curve, gainmap_scale=1)
    return _linear_to_srgb_uint8(conversion.hdr_linear)


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\segoeui.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _panel(image: np.ndarray, title: str) -> Image.Image:
    panel = Image.new("RGB", (image.shape[1], image.shape[0] + 36), (12, 13, 18))
    panel.paste(Image.fromarray(image, "RGB"), (0, 36))
    draw = ImageDraw.Draw(panel)
    draw.text((14, 8), title, font=_font(18), fill=(255, 231, 168))
    return panel


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scene = make_scene()
    panels = [
        _panel(scene, "转换前"),
        _panel(_preview(scene, "soft"), "柔和 · 2×"),
        _panel(_preview(scene, "normal"), "普通 · 4×"),
        _panel(_preview(scene, "bright"), "明亮 · 8×"),
    ]
    gap = 10
    width = sum(panel.width for panel in panels) + gap * (len(panels) - 1)
    height = panels[0].height
    sheet = Image.new("RGB", (width, height), (7, 8, 13))
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 0))
        x += panel.width + gap
    sheet.save(OUT / "highlight-compare.png", optimize=True)

    Image.fromarray(scene, "RGB").save(OUT / "before.jpg", quality=92)
    for preset, name in (("soft", "soft"), ("normal", "normal"), ("bright", "bright")):
        _, curve = curve_with_overrides(preset, mode="highlight")
        conversion = convert_sdr(scene, curve)
        (OUT / f"{name}.jpg").write_bytes(encode_ultra_hdr(conversion))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
