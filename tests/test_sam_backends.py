import numpy as np

from highlight import segmenter


def test_default_backend_is_sam2_base(monkeypatch):
    monkeypatch.delenv("HIGHLIGHT_SAM_MODEL", raising=False)
    assert segmenter.default_model() == "sam2-base"


def test_env_selects_sam2_tiny(monkeypatch):
    monkeypatch.setenv("HIGHLIGHT_SAM_MODEL", "sam2-tiny")
    assert segmenter.default_model() == "sam2-tiny"


def test_dispatch_mobile_keeps_old_path(monkeypatch):
    def mobile(rgb, _rect):
        mask = np.zeros(rgb.shape[:2], dtype=np.float32)
        mask[10:20, 10:20] = 1.0
        return mask

    monkeypatch.setattr("highlight.sam.predict_box", mobile)

    def sam2_should_not_run(*_args, **_kwargs):
        raise AssertionError("SAM 2.1 should not run for MobileSAM")

    monkeypatch.setattr("highlight.sam2.predict_box", sam2_should_not_run)
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    mask = segmenter.predict_box(rgb, (8, 8, 22, 22), model="mobile")
    assert float(mask[15, 15]) == 1.0


def test_dispatch_sam2_tiny(monkeypatch):
    def sam2_box(rgb, _rect, variant="tiny"):
        assert variant == "tiny"
        mask = np.zeros(rgb.shape[:2], dtype=np.float32)
        mask[4:28, 4:28] = 1.0
        return mask

    monkeypatch.setattr("highlight.sam2.predict_box", sam2_box)

    def mobile_should_not_run(*_args, **_kwargs):
        raise AssertionError("MobileSAM should not run when SAM 2.1 is selected")

    monkeypatch.setattr("highlight.sam.predict_box", mobile_should_not_run)
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    mask = segmenter.predict_box(rgb, (6, 6, 26, 26), model="sam2-tiny")
    assert float(mask[16, 16]) == 1.0
    run = segmenter.last_run()
    assert run["model"] == "sam2-tiny"
    assert run["label"] == "SAM 2.1 Tiny"
