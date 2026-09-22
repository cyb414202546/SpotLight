from highlight.segmenter import default_model, list_models, resolve_model


def test_default_model_is_sam2_base():
    assert default_model() == "sam2-base"


def test_resolve_model_aliases():
    assert resolve_model("MobileSAM") == "mobile"
    assert resolve_model("tiny") == "sam2-tiny"
    assert resolve_model("sam2-base+") == "sam2-base"
    assert resolve_model("large") == "sam2-large"


def test_resolve_model_rejects_unknown():
    try:
        resolve_model("sam3")
    except ValueError as exc:
        assert "分割模型" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_list_models_keeps_mobile_first():
    keys = [item["key"] for item in list_models()]
    assert keys == ["mobile", "sam2-tiny", "sam2-small", "sam2-base", "sam2-large"]
    assert list_models()[3]["default"] is True
    assert list_models()[0]["default"] is False
