from pathlib import Path

import numpy as np
from PIL import Image

from highlight.demo import make_demo_sdr


def test_demo_ramp_is_dithered(tmp_path: Path):
    path = tmp_path / "sample_sdr.png"
    make_demo_sdr(str(path), size=256)
    pixels = np.asarray(Image.open(path), dtype=np.uint8)
    gray_row = pixels[pixels.shape[0] // 14]
    unique = np.unique(gray_row[:, 0])
    # A 256-wide undithered 8-bit ramp would reuse many codes; dither
    # should make neighbouring pixels differ instead of forming slabs.
    diffs = np.abs(gray_row[1:, 0].astype(np.int16) - gray_row[:-1, 0].astype(np.int16))
    assert unique.size >= 80
    assert (diffs > 0).mean() > 0.4
