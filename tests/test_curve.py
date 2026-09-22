import numpy as np

from highlight.convert import convert_sdr
from highlight.curve import (
    PRESETS,
    HighlightCurve,
    apply_curve,
    resolve_mode,
    resolve_preset,
    srgb_to_linear,
)


def test_midtones_stay_near_unity():
    curve = HighlightCurve(max_boost=4.0, knee=0.50, shoulder=0.95)
    luma = np.array([0.05, 0.20, 0.40], dtype=np.float32)
    gain = curve.gain(luma)
    assert np.all(gain == 1.0)


def test_highlights_reach_max_boost():
    curve = HighlightCurve(max_boost=4.0, knee=0.50, shoulder=0.95)
    luma = np.array([0.95, 1.0], dtype=np.float32)
    gain = curve.gain(luma)
    np.testing.assert_allclose(gain, 4.0, atol=1e-5)


def test_apply_curve_scales_white():
    rgb = np.ones((1, 1, 3), dtype=np.float32)
    out = apply_curve(rgb, HighlightCurve())
    np.testing.assert_allclose(out, 4.0, atol=1e-5)


def test_srgb_roundtrip_black_white():
    srgb = np.array([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]], dtype=np.float32)
    linear = srgb_to_linear(srgb)
    np.testing.assert_allclose(linear[0, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(linear[0, 1], 1.0, atol=1e-5)


def test_global_mode_scales_every_pixel_the_same():
    curve = HighlightCurve(max_boost=4.0, mode="global")
    rgb = np.array([[[0.10, 0.20, 0.30], [0.90, 0.40, 0.10]]], dtype=np.float32)
    out = apply_curve(rgb, curve)
    np.testing.assert_allclose(out, rgb * 4.0)


def test_global_gain_map_is_flat():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :16] = 40
    image[:, 16:] = 250
    conversion = convert_sdr(
        image,
        HighlightCurve(max_boost=4.0, mode="global"),
        gainmap_scale=1,
    )
    encoded = conversion.gain_map.encoded
    assert encoded.min() == encoded.max()
    assert encoded[0, 0] == 170  # 4x inside a shared 8x range → 2/3 * 255


def test_global_presets_stay_distinct_with_limited_headroom():
    image = np.full((8, 8, 3), 120, dtype=np.uint8)
    gray = []
    applied = []
    for boost in (2.0, 4.0, 8.0):
        gain = convert_sdr(
            image,
            HighlightCurve(max_boost=boost, mode="global"),
            gainmap_scale=1,
        ).gain_map
        gray.append(int(gain.encoded[0, 0]))
        assert gain.hdr_capacity_max == 8.0
        assert gain.max_log2 == np.log2(8.0)
        recovery = gain.encoded[0, 0] / 255.0
        log_boost = gain.min_log2 * (1.0 - recovery) + gain.max_log2 * recovery
        cap_min = float(np.log2(gain.hdr_capacity_min))
        cap_max = float(np.log2(gain.hdr_capacity_max))
        weight = np.clip((np.log2(2.0) - cap_min) / (cap_max - cap_min), 0.0, 1.0)
        applied.append(float(2 ** (log_boost * weight)))
    assert gray == [85, 170, 255]
    assert applied[0] < applied[1] < applied[2]


def test_gain_map_is_brighter_on_highlights():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :16] = 40
    image[:, 16:] = 250
    conversion = convert_sdr(image, gainmap_scale=1)
    left = conversion.gain_map.encoded[:, :16].mean()
    right = conversion.gain_map.encoded[:, 16:].mean()
    assert right > left + 80


def test_chinese_aliases_resolve():
    assert resolve_preset("柔和")[0] == "soft"
    assert resolve_preset("普通")[0] == "normal"
    assert resolve_preset("明亮")[0] == "bright"
    assert resolve_preset("normal")[1] == PRESETS["normal"]
    assert resolve_mode("主体提亮") == "subject"
    assert resolve_mode("全局") == "global"
    assert resolve_mode("高光提亮") == "highlight"
    assert resolve_mode("高光曲线") == "highlight"


def test_normal_is_the_default_curve():
    assert PRESETS["normal"] == HighlightCurve()


def test_soft_is_gentler_than_normal():
    luma = np.array([0.50, 0.75, 1.0], dtype=np.float32)
    soft = PRESETS["soft"].gain(luma)
    normal = PRESETS["normal"].gain(luma)
    bright = PRESETS["bright"].gain(luma)
    assert soft[0] == 1.0
    assert soft[2] == 2.0
    assert bright[2] == 8.0
    assert np.all(soft <= normal)
    assert np.all(normal <= bright)
    assert bright[0] > 1.0
