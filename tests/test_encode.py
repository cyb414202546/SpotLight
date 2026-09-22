from pathlib import Path

import numpy as np
from PIL import Image

from highlight.convert import convert_sdr
from highlight.jpeg_uhdr import encode_iso_metadata, encode_ultra_hdr


def test_ultra_hdr_jpeg_has_dual_metadata(tmp_path: Path):
    image = np.zeros((64, 96, 3), dtype=np.uint8)
    image[:, :] = [30, 40, 50]
    image[:, 48:] = [240, 220, 180]
    jpeg = encode_ultra_hdr(convert_sdr(image, gainmap_scale=2))
    assert jpeg.startswith(b"\xff\xd8")
    assert b"hdrgm:Version" in jpeg
    assert b'Item:Semantic="GainMap"' in jpeg
    assert b"urn:iso:std:iso:ts:21496:-1" in jpeg
    assert b"MPF\x00" in jpeg

    out = tmp_path / "uhdr.jpg"
    out.write_bytes(jpeg)
    decoded = Image.open(out)
    assert decoded.size == (96, 64)
    assert decoded.mode == "RGB"
    assert jpeg[2:4] == b"\xff\xe0"  # JFIF first, then our HDR segments
    conversion = convert_sdr(image, gainmap_scale=2)
    assert conversion.gainmap_ms > 0


def test_iso_metadata_is_published_layout():
    conversion = convert_sdr(np.full((8, 8, 3), 200, dtype=np.uint8), gainmap_scale=1)
    payload = encode_iso_metadata(conversion.gain_map)
    assert payload[:4] == b"\x00\x00\x00\x00"
    flags = payload[4]
    assert flags & 0x40  # use base colour space (ISO bit 6)
    assert not (flags & 0x80)  # single channel
    assert not (flags & 0x08)  # no compact common-denominator
    assert len(payload) == 4 + 1 + 16 + 5 * 8
