import numpy as np

from highlight.convert import convert_sdr
from highlight.curve import HighlightCurve, apply_curve
from highlight.subject import (
    MAX_SUBJECTS,
    mask_from_selection,
    parse_rect,
    parse_rects,
    parse_xy,
    parse_xys,
)


def _poster() -> np.ndarray:
    image = np.zeros((100, 140, 3), dtype=np.uint8)
    image[:] = (18, 90, 30)
    image[20:80, 30:110] = (210, 40, 35)
    return image


def _blob_mask(rgb: np.ndarray, *_args, **_kwargs) -> np.ndarray:
    mask = np.zeros(rgb.shape[:2], dtype=np.float32)
    mask[20:80, 30:110] = 1.0
    return mask


def test_parse_rect_and_xy():
    assert parse_rect("0.1, 0.2, 0.5, 0.4") == (0.1, 0.2, 0.5, 0.4)
    assert parse_xy("0.4,0.6") == (0.4, 0.6)
    assert parse_rects("0.1,0.2,0.5,0.4; 0.2,0.3,0.4,0.5") == [
        (0.1, 0.2, 0.5, 0.4),
        (0.2, 0.3, 0.4, 0.5),
    ]
    assert parse_xys("0.4,0.6;0.1,0.2") == [(0.4, 0.6), (0.1, 0.2)]
    assert parse_rects("0.1,0.2,0.5,0.4") == [(0.1, 0.2, 0.5, 0.4)]


def test_subject_mode_boosts_only_masked_pixels():
    rgb = np.full((8, 8, 3), 0.25, dtype=np.float32)
    mask = np.zeros((8, 8), dtype=np.float32)
    mask[:, :4] = 1.0
    out = apply_curve(rgb, HighlightCurve(max_boost=4.0, mode="subject"), mask=mask)
    np.testing.assert_allclose(out[:, :4], 1.0)
    np.testing.assert_allclose(out[:, 4:], 0.25)


def test_subject_mode_requires_mask():
    rgb = np.ones((4, 4, 3), dtype=np.float32)
    try:
        apply_curve(rgb, HighlightCurve(mode="subject"))
    except ValueError as exc:
        assert "mask" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_subject_gain_map_follows_mask():
    image = np.full((32, 32, 3), 180, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.float32)
    mask[:, 16:] = 1.0
    encoded = convert_sdr(
        image,
        HighlightCurve(max_boost=4.0, mode="subject"),
        gainmap_scale=1,
        subject_mask=mask,
    ).gain_map.encoded
    assert encoded[:, 16:].mean() > encoded[:, :16].mean() + 80


def test_box_mask_uses_sam(monkeypatch):
    monkeypatch.setattr("highlight.sam.predict_box", _blob_mask)
    mask = mask_from_selection(_poster(), rect=(0.12, 0.08, 0.76, 0.84), model="mobile")
    inside = float(mask[35:65, 45:95].mean())
    outside = float(np.concatenate([mask[:8].ravel(), mask[:, :8].ravel()]).mean())
    assert inside > 0.55
    assert outside < 0.4


def test_box_mask_can_use_sam2(monkeypatch):
    def sam2_box(rgb, _rect, variant="tiny"):
        assert variant == "tiny"
        return _blob_mask(rgb)

    monkeypatch.setattr("highlight.sam2.predict_box", sam2_box)

    def mobile_should_not_run(*_args, **_kwargs):
        raise AssertionError("MobileSAM should stay unused when SAM 2.1 is selected")

    monkeypatch.setattr("highlight.sam.predict_box", mobile_should_not_run)
    mask = mask_from_selection(_poster(), rect=(0.12, 0.08, 0.76, 0.84), model="sam2-tiny")
    assert float(mask[50, 70]) > 0.7


def test_point_mask_uses_sam(monkeypatch):
    monkeypatch.setattr("highlight.sam.predict_point", _blob_mask)
    mask = mask_from_selection(_poster(), seed=(0.5, 0.5), model="mobile")
    assert float(mask[50, 70]) > 0.7
    assert float(mask[4, 4]) < 0.3


def test_box_mask_raises_when_sam_fails(monkeypatch):
    monkeypatch.setattr("highlight.sam.predict_box", lambda *_args, **_kwargs: None)
    try:
        mask_from_selection(_poster(), rect=(0.12, 0.08, 0.76, 0.84), model="mobile")
    except RuntimeError as exc:
        assert "分割模型" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_mask_from_selection_needs_a_choice():
    try:
        mask_from_selection(_poster())
    except ValueError as exc:
        assert "框选" in str(exc) or "点选" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def _fill_box(rgb, rect_xyxy, *_args, **_kwargs):
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in rect_xyxy)
    mask = np.zeros((height, width), dtype=np.float32)
    mask[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)] = 1.0
    return mask


def test_mask_from_selection_unions_boxes(monkeypatch):
    monkeypatch.setattr("highlight.sam.predict_box", _fill_box)
    monkeypatch.setattr("highlight.sam2.predict_box", _fill_box)
    mask = mask_from_selection(
        _poster(),
        rects=[(0.0, 0.0, 0.25, 1.0), (0.75, 0.0, 0.25, 1.0)],
    )
    assert float(mask[50, 10]) > 0.5
    assert float(mask[50, 70]) < 0.35
    assert float(mask[50, 125]) > 0.5


def test_mask_from_selection_rejects_too_many(monkeypatch):
    monkeypatch.setattr("highlight.sam.predict_box", _blob_mask)
    try:
        mask_from_selection(_poster(), rects=[(0.1, 0.1, 0.2, 0.2)] * (MAX_SUBJECTS + 1))
    except ValueError as exc:
        assert "最多" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_sam_box_coords_scale_to_1024():
    from highlight.sam import apply_coords, preprocess_shape

    assert preprocess_shape(512, 1024) == (512, 1024)
    coords = apply_coords(np.array([[[100.0, 50.0]]], dtype=np.float32), (500, 1000))
    np.testing.assert_allclose(coords[0, 0], [102.4, 51.2], atol=0.05)
