import numpy as np

from highlight.sam2 import (
    _looks_like_oom,
    _oom_message,
    _pad_points,
    _pick_encoder_outputs,
    _scale_points,
)


def test_pick_encoder_outputs_prefers_names():
    feat0 = np.zeros((1, 32, 256, 256), dtype=np.float32)
    feat1 = np.zeros((1, 64, 128, 128), dtype=np.float32)
    embed = np.zeros((1, 256, 64, 64), dtype=np.float32)
    picked = _pick_encoder_outputs(
        ["image_embed", "high_res_feats_1", "high_res_feats_0"],
        [embed, feat1, feat0],
    )
    assert picked["image_embed"] is embed
    assert picked["high_res_feats_0"] is feat0
    assert picked["high_res_feats_1"] is feat1


def test_pick_encoder_outputs_positional_samexporter_order():
    feat0 = np.zeros((1, 32, 256, 256), dtype=np.float32)
    feat1 = np.zeros((1, 64, 128, 128), dtype=np.float32)
    embed = np.zeros((1, 256, 64, 64), dtype=np.float32)
    picked = _pick_encoder_outputs(["a", "b", "c"], [feat0, feat1, embed])
    assert picked["high_res_feats_0"] is feat0
    assert picked["high_res_feats_1"] is feat1
    assert picked["image_embed"] is embed


def test_scale_points_stretches_to_encoder_square():
    coords = np.array([[100.0, 50.0]], dtype=np.float32)
    scaled = _scale_points(coords, (500, 1000), (1024, 1024))
    np.testing.assert_allclose(scaled[0], [102.4, 102.4], atol=0.05)


def test_pad_points_adds_invalid_padding():
    points, labels = _pad_points(np.array([[12.0, 8.0]]), np.array([1.0]))
    assert points.shape == (2, 2)
    np.testing.assert_array_equal(labels, [1.0, -1.0])


def test_oom_helpers():
    assert "Large" in _oom_message("large")
    assert _looks_like_oom(MemoryError("out of memory"))
    assert _looks_like_oom(RuntimeError("Failed to allocate memory"))
    assert not _looks_like_oom(RuntimeError("missing decoder input"))
