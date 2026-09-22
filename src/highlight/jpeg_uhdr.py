"""Assemble an Ultra HDR JPEG: SDR base + gain map + dual metadata.

Container layout follows google/libultrahdr (JPEG Ultra HDR v1.1 + ISO 21496-1):

* Primary: XMP (GContainer + hdrgm:Version) + ISO APP2 (version only) + MPF
* Secondary: XMP (hdrgm parameters) + ISO APP2 (full gain-map metadata)
"""

from __future__ import annotations

import io
import math
import struct
from fractions import Fraction

from PIL import Image

from highlight.convert import Conversion, GainMap

ISO_URN = b"urn:iso:std:iso:ts:21496:-1\x00"
XMP_NS = b"http://ns.adobe.com/xap/1.0/\x00"

# ISO 21496-1 published flags (MSB). Do not use libultrahdr's compact
# common-denominator bit: ImageIO/libavif treat bits 5..0 as reserved and
# then expect full N/D pairs — compact payloads are misparsed as SDR.
FLAG_MULTI_CHANNEL = 0x80
FLAG_USE_BASE_CG = 0x40


def _app_segment(marker: int, payload: bytes) -> bytes:
    length = len(payload) + 2
    if length > 0xFFFF:
        raise ValueError("JPEG APP segment too large")
    return b"\xff" + bytes([marker]) + struct.pack(">H", length) + payload


def _xmp_app1(xml: str) -> bytes:
    return _app_segment(0xE1, XMP_NS + xml.encode("utf-8"))


def _iso_app2(payload: bytes) -> bytes:
    return _app_segment(0xE2, ISO_URN + payload)


def _fmt(value: float) -> str:
    text = f"{value:.6f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _primary_xmp(secondary_length: int) -> str:
    return (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 5.1.2">\n'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        "<rdf:Description\n"
        ' xmlns:Container="http://ns.google.com/photos/1.0/container/"\n'
        ' xmlns:Item="http://ns.google.com/photos/1.0/container/item/"\n'
        ' xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"\n'
        ' hdrgm:Version="1.0">\n'
        "<Container:Directory>\n"
        "<rdf:Seq>\n"
        '<rdf:li rdf:parseType="Resource">\n'
        '<Container:Item Item:Semantic="Primary" Item:Mime="image/jpeg"/>\n'
        "</rdf:li>\n"
        '<rdf:li rdf:parseType="Resource">\n'
        "<Container:Item"
        ' Item:Semantic="GainMap"'
        ' Item:Mime="image/jpeg"'
        f' Item:Length="{secondary_length}"/>\n'
        "</rdf:li>\n"
        "</rdf:Seq>\n"
        "</Container:Directory>\n"
        "</rdf:Description>\n"
        "</rdf:RDF>\n"
        "</x:xmpmeta>\n"
        '<?xpacket end="w"?>'
    )


def _secondary_xmp(gain: GainMap) -> str:
    return (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 5.1.2">\n'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '<rdf:Description rdf:about=""\n'
        ' xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"\n'
        ' hdrgm:Version="1.0"\n'
        f' hdrgm:GainMapMin="{_fmt(gain.min_log2)}"\n'
        f' hdrgm:GainMapMax="{_fmt(gain.max_log2)}"\n'
        f' hdrgm:Gamma="{_fmt(gain.gamma)}"\n'
        f' hdrgm:OffsetSDR="{_fmt(gain.offset_sdr)}"\n'
        f' hdrgm:OffsetHDR="{_fmt(gain.offset_hdr)}"\n'
        f' hdrgm:HDRCapacityMin="{_fmt(math.log2(gain.hdr_capacity_min))}"\n'
        f' hdrgm:HDRCapacityMax="{_fmt(math.log2(gain.hdr_capacity_max))}"\n'
        ' hdrgm:BaseRenditionIsHDR="False"/>\n'
        "</rdf:RDF>\n"
        "</x:xmpmeta>\n"
        '<?xpacket end="w"?>'
    )


def _u16(value: int) -> bytes:
    return struct.pack(">H", value)


def _u32(value: int) -> bytes:
    return struct.pack(">I", value)


def _s32(value: int) -> bytes:
    return struct.pack(">i", value)


def _as_ratio(value: float, signed: bool) -> tuple[int, int]:
    frac = Fraction(value).limit_denominator(1_000_000)
    num, den = frac.numerator, frac.denominator
    if den == 0:
        raise ValueError("invalid rational")
    if not signed and num < 0:
        raise ValueError("expected non-negative value")
    return num, den


def encode_iso_metadata(gain: GainMap, *, use_base_cg: bool = True) -> bytes:
    """Serialize ISO 21496-1 gain-map metadata (secondary image APP2 body).

    Uses the published full-rational layout (no compact common denominator).
    Apple ImageIO / Safari require this; Chrome still accepts it, and Android
    can fall back to the Ultra HDR XMP we also write.
    """
    gmin = _as_ratio(gain.min_log2, signed=True)
    gmax = _as_ratio(gain.max_log2, signed=True)
    gamma = _as_ratio(gain.gamma, signed=False)
    osdr = _as_ratio(gain.offset_sdr, signed=True)
    ohdr = _as_ratio(gain.offset_hdr, signed=True)
    cmin = _as_ratio(math.log2(gain.hdr_capacity_min), signed=False)
    cmax = _as_ratio(math.log2(gain.hdr_capacity_max), signed=False)

    flags = FLAG_USE_BASE_CG if use_base_cg else 0
    out = bytearray()
    out += _u16(0)  # minimum_version
    out += _u16(0)  # writer_version
    out.append(flags)
    out += _u32(cmin[0]) + _u32(cmin[1])
    out += _u32(cmax[0]) + _u32(cmax[1])
    out += _s32(gmin[0]) + _u32(gmin[1])
    out += _s32(gmax[0]) + _u32(gmax[1])
    out += _u32(gamma[0]) + _u32(gamma[1])
    out += _s32(osdr[0]) + _u32(osdr[1])
    out += _s32(ohdr[0]) + _u32(ohdr[1])
    return bytes(out)


def _mpf_app2(primary_size: int, gainmap_size: int, gainmap_offset: int) -> bytes:
    """90-byte MPF APP2 (CIPA DC-007), little-endian TIFF, two images."""
    tiff = b"II" + struct.pack("<H", 42) + struct.pack("<I", 8)
    mp_entries_off = 50
    e_ver = struct.pack("<HHI4s", 0xB000, 7, 4, b"0100")
    e_num = struct.pack("<HHII", 0xB001, 4, 1, 2)
    e_entry = struct.pack("<HHII", 0xB002, 7, 32, mp_entries_off)
    ifd = struct.pack("<H", 3) + e_ver + e_num + e_entry + struct.pack("<I", 0)
    mp1 = struct.pack("<IIIHH", 0x00030000, primary_size, 0, 0, 0)
    mp2 = struct.pack("<IIIHH", 0x00000000, gainmap_size, gainmap_offset, 0, 0)
    data = b"MPF\x00" + tiff + ifd + mp1 + mp2
    if len(data) != 86:
        raise RuntimeError(f"unexpected MPF payload size {len(data)}")
    return _app_segment(0xE2, data)


def _jpeg_prefix_and_body(jpeg: bytes) -> tuple[bytes, bytes]:
    """Keep SOI + JFIF first (ImageIO-friendly), return the rest separately."""
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    i = 2
    while i + 3 < len(jpeg) and jpeg[i] == 0xFF and jpeg[i + 1] == 0xE0:
        length = struct.unpack(">H", jpeg[i + 2 : i + 4])[0]
        i += 2 + length
    return jpeg[:i], jpeg[i:]


def _jpeg_rgb(array, *, quality: int, mode: str) -> bytes:
    buf = io.BytesIO()
    options = {"format": "JPEG", "quality": quality, "optimize": True}
    if mode == "RGB":
        options["subsampling"] = 0
    Image.fromarray(array, mode).save(buf, **options)
    data = buf.getvalue()
    if data[:2] != b"\xff\xd8":
        raise RuntimeError("Pillow did not produce a JPEG")
    return data


def encode_ultra_hdr(
    conversion: Conversion,
    *,
    base_quality: int = 95,
    gainmap_quality: int = 90,
) -> bytes:
    """Return a .jpg byte string with Ultra HDR v1 XMP and ISO 21496-1."""
    base_jpeg = _jpeg_rgb(conversion.sdr_uint8, quality=base_quality, mode="RGB")
    gm_jpeg = _jpeg_rgb(conversion.gain_map.encoded, quality=gainmap_quality, mode="L")

    iso_full = encode_iso_metadata(conversion.gain_map)
    iso_secondary = _iso_app2(iso_full)
    xmp_secondary = _xmp_app1(_secondary_xmp(conversion.gain_map))
    gm_prefix, gm_body = _jpeg_prefix_and_body(gm_jpeg)
    secondary = gm_prefix + xmp_secondary + iso_secondary + gm_body

    iso_primary = _iso_app2(b"\x00\x00\x00\x00")
    xmp_primary = _xmp_app1(_primary_xmp(len(secondary)))
    base_prefix, base_body = _jpeg_prefix_and_body(base_jpeg)

    mpf_len = 90
    primary_size = (
        len(base_prefix) + len(xmp_primary) + len(iso_primary) + mpf_len + len(base_body)
    )
    tiff_file_offset = len(base_prefix) + len(xmp_primary) + len(iso_primary) + 8
    gainmap_offset = primary_size - tiff_file_offset
    mpf = _mpf_app2(primary_size, len(secondary), gainmap_offset)

    return base_prefix + xmp_primary + iso_primary + mpf + base_body + secondary
