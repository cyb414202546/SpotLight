import numpy as np
from PIL import Image, ImageDraw


# Gray plus saturated hues so HDR boost is visible on more than a luminance ramp.
_BAND_HUES: tuple[float | None, ...] = (
    None,  # gray
    0.00,  # red
    0.08,  # orange
    0.16,  # yellow
    0.33,  # green
    0.55,  # cyan-blue
    0.75,  # purple
)


def _hsv_to_rgb(hue: float, sat: float, value: np.ndarray) -> np.ndarray:
    """Vectorized HSV→RGB. ``value`` is a 1-D array in [0, 1]."""
    h = (hue % 1.0) * 6.0
    sector = int(np.floor(h)) % 6
    frac = h - np.floor(h)
    p = value * (1.0 - sat)
    q = value * (1.0 - frac * sat)
    t = value * (1.0 - (1.0 - frac) * sat)
    channels = (
        (value, t, p),
        (q, value, p),
        (p, value, t),
        (p, q, value),
        (t, p, value),
        (value, p, q),
    )[sector]
    return np.stack(channels, axis=1)


def _floyd_steinberg(rgb: np.ndarray) -> np.ndarray:
    """Quantize float [0, 1] RGB to 8-bit with error diffusion.

    A column-wise ``round(255 * v)`` ramp only has 256 steps; many neighbouring
    columns share one code and look like contour bands. Spreading the error
    turns those hard edges into a mix of adjacent levels.
    """
    buf = np.ascontiguousarray(rgb * 255.0, dtype=np.float32)
    height, width, _ = buf.shape
    for channel in range(3):
        plane = buf[:, :, channel]
        for y in range(height):
            for x in range(width):
                old = float(plane[y, x])
                new = 0.0 if old < 0.0 else 255.0 if old > 255.0 else round(old)
                plane[y, x] = new
                err = old - new
                if x + 1 < width:
                    plane[y, x + 1] += err * 0.4375
                if y + 1 < height:
                    if x > 0:
                        plane[y + 1, x - 1] += err * 0.1875
                    plane[y + 1, x] += err * 0.3125
                    if x + 1 < width:
                        plane[y + 1, x + 1] += err * 0.0625
    return np.clip(buf, 0, 255).astype(np.uint8)


def make_demo_sdr(path: str, size: int = 960) -> None:
    """Color bands with a left-to-right exposure ramp; white disc on the bright side.

    Built in float, then dithered to 8-bit so the synthetic gradient does not
    posterize before (and after) HDR gain stretches those steps.
    """
    width, height = size, size // 2
    value = np.linspace(0.0, 1.0, width, dtype=np.float32) ** 1.6
    pixels = np.zeros((height, width, 3), dtype=np.float32)
    band_h = height // len(_BAND_HUES)

    for i, hue in enumerate(_BAND_HUES):
        y0 = i * band_h
        y1 = height if i == len(_BAND_HUES) - 1 else (i + 1) * band_h
        if hue is None:
            rgb = np.stack([value, value, value], axis=1)
        else:
            rgb = _hsv_to_rgb(hue, 0.82, value)
        pixels[y0:y1] = rgb

    image = Image.fromarray(_floyd_steinberg(pixels), "RGB")
    draw = ImageDraw.Draw(image)
    draw.ellipse(
        (width * 0.62, height * 0.18, width * 0.92, height * 0.82),
        fill=(255, 255, 255),
    )
    image.save(path)
