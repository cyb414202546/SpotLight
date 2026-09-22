from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from highlight.webapp import app


def _png(size=(48, 32), color=(240, 180, 60)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _stub_sam(monkeypatch):
    def fake_box(rgb, rect_xyxy, variant="tiny"):
        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in rect_xyxy)
        mask = np.zeros((height, width), dtype=np.float32)
        mask[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)] = 1.0
        return mask

    def fake_point(rgb, xy, variant="tiny"):
        height, width = rgb.shape[:2]
        cx = min(max(int(round(xy[0])), 0), width - 1)
        cy = min(max(int(round(xy[1])), 0), height - 1)
        mask = np.zeros((height, width), dtype=np.float32)
        mask[
            max(0, cy - 10) : min(height, cy + 10),
            max(0, cx - 10) : min(width, cx + 10),
        ] = 1.0
        return mask

    monkeypatch.setattr("highlight.sam.predict_box", fake_box)
    monkeypatch.setattr("highlight.sam.predict_point", fake_point)
    monkeypatch.setattr("highlight.sam2.predict_box", fake_box)
    monkeypatch.setattr("highlight.sam2.predict_point", fake_point)


def test_presets_endpoint():
    client = TestClient(app)
    data = client.get("/api/presets").json()
    keys = [item["key"] for item in data["presets"]]
    assert keys == ["soft", "normal", "bright"]
    assert data["presets"][1]["maxBoost"] == 4.0
    assert [item["key"] for item in data["modes"]] == ["highlight", "global", "subject"]
    assert data["modes"][0]["label"] == "高光提亮"
    assert data["mode"] == "subject"
    assert data["preset"] == "bright"
    assert [item["key"] for item in data["segmenters"]] == [
        "mobile",
        "sam2-tiny",
        "sam2-small",
        "sam2-base",
        "sam2-large",
    ]
    assert data["segmenter"] == "sam2-base"
    assert data["segmenters"][3]["default"] is True
    assert data["segmenters"][0]["default"] is False


def test_convert_and_download(tmp_path):
    client = TestClient(app)
    response = client.post(
        "/api/convert",
        files=[
            ("files", ("sunset.png", BytesIO(_png()), "image/png")),
            ("files", ("lamp.png", BytesIO(_png((40, 40), (20, 20, 20))), "image/png")),
        ],
        data={"presets": ["soft", "bright"]},
    )
    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert len(items) == 6
    assert [item["kind"] for item in items] == [
        "original",
        "hdr",
        "hdr",
        "original",
        "hdr",
        "hdr",
    ]
    labels = {item["label"] for item in items}
    assert labels == {"原图", "柔和", "明亮"}
    payload = response.json()
    timing = payload["timing"]
    assert "subjectMs" not in timing
    assert timing["totalMs"] > 0
    assert timing["gainmapMs"] > 0
    assert timing["totalMs"] >= timing["gainmapMs"]
    assert "subjectMs" not in items[0]["timing"]
    assert items[0]["timing"]["gainmapMs"] > 0
    assert items[1]["timing"]["gainmapMs"] > 0
    assert items[0]["width"] == 48
    assert items[0]["height"] == 32
    assert items[1]["width"] / items[1]["height"] == 48 / 32

    original = items[0]
    original_preview = client.get(original["url"])
    assert original_preview.status_code == 200
    assert original_preview.content.startswith(b"\xff\xd8")
    assert b"hdrgm:Version" not in original_preview.content

    first = items[1]
    assert first["gainmap"].endswith("/gainmap")
    assert first["originalUrl"] == original["url"]
    gainmap = client.get(first["gainmap"])
    assert gainmap.status_code == 200
    assert gainmap.headers["content-type"].startswith("image/png")
    assert gainmap.content.startswith(b"\x89PNG")
    decoded = Image.open(BytesIO(gainmap.content))
    assert decoded.mode in ("L", "P")
    preview = client.get(first["url"])
    assert preview.status_code == 200
    assert preview.content.startswith(b"\xff\xd8")
    assert b"hdrgm:Version" in preview.content
    assert "inline" in preview.headers["content-disposition"]

    download = client.get(first["download"])
    assert "attachment" in download.headers["content-disposition"]

    zipped = client.post("/api/zip", json={"ids": [item["id"] for item in items]})
    assert zipped.status_code == 200
    assert zipped.headers["content-type"].startswith("application/zip")
    assert zipped.content[:2] == b"PK"


def test_preview_works_with_chinese_filename():
    client = TestClient(app)
    response = client.post(
        "/api/convert",
        files=[
            (
                "files",
                ("炸鸡翅美食摄影生成.png", BytesIO(_png()), "image/png"),
            )
        ],
        data={"presets": ["normal"]},
    )
    assert response.status_code == 200, response.text
    item = next(entry for entry in response.json()["items"] if entry["kind"] == "hdr")
    preview = client.get(item["url"])
    assert preview.status_code == 200
    assert preview.content.startswith(b"\xff\xd8")
    disposition = preview.headers["content-disposition"]
    disposition.encode("latin-1")
    assert "filename*=UTF-8''" in disposition
    download = client.get(item["download"])
    assert download.status_code == 200
    download.headers["content-disposition"].encode("latin-1")


def test_global_mode_label_and_flat_gainmap():
    client = TestClient(app)
    response = client.post(
        "/api/convert",
        files=[("files", ("lamp.png", BytesIO(_png((32, 16), (20, 20, 20))), "image/png"))],
        data={"presets": ["normal"], "mode": "global"},
    )
    assert response.status_code == 200, response.text
    hdr = next(item for item in response.json()["items"] if item["kind"] == "hdr")
    assert hdr["label"] == "普通 · 全局提亮"
    assert hdr["filename"].endswith("_global.jpg")
    gainmap = Image.open(BytesIO(client.get(hdr["gainmap"]).content))
    extrema = gainmap.convert("L").getextrema()
    assert extrema[0] == extrema[1]
    assert 160 <= extrema[0] <= 180


def test_subject_mode_needs_a_selection():
    client = TestClient(app)
    response = client.post(
        "/api/convert",
        files=[("files", ("lamp.png", BytesIO(_png((32, 16), (20, 20, 20))), "image/png"))],
        data={"presets": ["normal"], "mode": "subject"},
    )
    assert response.status_code == 400


def test_subject_mode_with_rect(monkeypatch):
    from PIL import ImageDraw

    _stub_sam(monkeypatch)
    image = Image.new("RGB", (140, 100), (20, 90, 28))
    ImageDraw.Draw(image).rectangle((30, 18, 110, 82), fill=(220, 45, 40))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()

    client = TestClient(app)
    response = client.post(
        "/api/convert",
        files=[("files", ("poster.png", BytesIO(png), "image/png"))],
        data={"presets": ["normal"], "mode": "subject", "rect": "0.12,0.08,0.76,0.84"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    hdr = next(item for item in body["items"] if item["kind"] == "hdr")
    original = next(item for item in body["items"] if item["kind"] == "original")
    assert body["timing"]["subjectMs"] >= 0
    assert body["timing"]["gainmapMs"] > 0
    assert body["timing"]["totalMs"] >= body["timing"]["subjectMs"]
    assert original["timing"]["subjectMs"] >= 0
    assert hdr["timing"]["subjectMs"] >= 0
    assert hdr["label"] == "普通 · 主体提亮"
    assert hdr["filename"].endswith("_subject.jpg")
    assert body["timing"]["model"] in {"mobile", "sam2-tiny", "sam2-small", "sam2-base", "sam2-large"}
    assert original["timing"].get("modelLabel")
    gainmap = Image.open(BytesIO(client.get(hdr["gainmap"]).content)).convert("L")
    extrema = gainmap.getextrema()
    assert extrema[1] > extrema[0]

    preview = client.post(
        "/api/preview-mask",
        files=[("file", ("poster.png", BytesIO(png), "image/png"))],
        data={"rect": "0.12,0.08,0.76,0.84"},
    )
    assert preview.status_code == 200
    assert preview.content.startswith(b"\x89PNG")


def test_subject_mode_unions_multiple_rects(monkeypatch):
    _stub_sam(monkeypatch)
    image = Image.new("RGB", (100, 40), (20, 20, 20))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()

    client = TestClient(app)
    response = client.post(
        "/api/convert",
        files=[("files", ("split.png", BytesIO(png), "image/png"))],
        data={
            "presets": ["normal"],
            "mode": "subject",
            "rect": "0.0,0.0,0.35,1.0;0.65,0.0,0.35,1.0",
        },
    )
    assert response.status_code == 200, response.text
    hdr = next(item for item in response.json()["items"] if item["kind"] == "hdr")
    gainmap = Image.open(BytesIO(client.get(hdr["gainmap"]).content)).convert("L")
    arr = np.array(gainmap)
    left = arr[:, : int(arr.shape[1] * 0.3)].mean()
    mid = arr[:, int(arr.shape[1] * 0.45) : int(arr.shape[1] * 0.55)].mean()
    right = arr[:, int(arr.shape[1] * 0.7) :].mean()
    assert left > mid + 20
    assert right > mid + 20

    preview = client.post(
        "/api/preview-mask",
        files=[("file", ("split.png", BytesIO(png), "image/png"))],
        data={"rect": "0.0,0.0,0.35,1.0;0.65,0.0,0.35,1.0"},
    )
    assert preview.status_code == 200
    assert preview.content.startswith(b"\x89PNG")


def test_subject_mode_can_select_sam2(monkeypatch):
    from PIL import ImageDraw

    called = {}

    def sam2_box(rgb, rect_xyxy, variant="tiny"):
        called["variant"] = variant
        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in rect_xyxy)
        mask = np.zeros((height, width), dtype=np.float32)
        mask[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)] = 1.0
        return mask

    monkeypatch.setattr("highlight.sam2.predict_box", sam2_box)
    monkeypatch.setattr(
        "highlight.sam.predict_box",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("mobile")),
    )
    image = Image.new("RGB", (140, 100), (20, 90, 28))
    ImageDraw.Draw(image).rectangle((30, 18, 110, 82), fill=(220, 45, 40))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    client = TestClient(app)
    response = client.post(
        "/api/preview-mask",
        files=[("file", ("poster.png", BytesIO(buffer.getvalue()), "image/png"))],
        data={"rect": "0.12,0.08,0.76,0.84", "sam_model": "sam2-tiny"},
    )
    assert response.status_code == 200, response.text
    assert called["variant"] == "tiny"
    assert response.headers.get("x-highlight-model") == "sam2-tiny"


def test_convert_uses_selected_sam2_large(monkeypatch):
    from PIL import ImageDraw

    called = {}

    def sam2_box(rgb, rect_xyxy, variant="tiny"):
        called["variant"] = variant
        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in rect_xyxy)
        mask = np.zeros((height, width), dtype=np.float32)
        mask[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)] = 1.0
        return mask

    monkeypatch.setattr("highlight.sam2.predict_box", sam2_box)
    monkeypatch.setattr(
        "highlight.sam.predict_box",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("mobile")),
    )
    image = Image.new("RGB", (140, 100), (20, 90, 28))
    ImageDraw.Draw(image).rectangle((30, 18, 110, 82), fill=(220, 45, 40))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    client = TestClient(app)
    response = client.post(
        "/api/convert",
        files=[("files", ("poster.png", BytesIO(buffer.getvalue()), "image/png"))],
        data={
            "presets": ["normal"],
            "mode": "subject",
            "rect": "0.12,0.08,0.76,0.84",
            "sam_model": "sam2-large",
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert called["variant"] == "large"
    assert payload["timing"]["model"] == "sam2-large"
    assert payload["timing"]["modelLabel"] == "SAM 2.1 Large"
    original = next(item for item in payload["items"] if item["kind"] == "original")
    assert original["timing"]["model"] == "sam2-large"


def test_preview_mask_surfaces_sam2_error(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("SAM 2.1 Large 内存不足，请改用 Tiny 或 Small，必要时重启服务")

    monkeypatch.setattr("highlight.sam2.predict_box", boom)
    monkeypatch.setattr(
        "highlight.sam.predict_box",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("mobile")),
    )
    client = TestClient(app)
    preview = client.post(
        "/api/preview-mask",
        files=[("file", ("poster.png", BytesIO(_png()), "image/png"))],
        data={"rect": "0.12,0.08,0.76,0.84", "sam_model": "sam2-large"},
    )
    assert preview.status_code == 502
    assert "内存不足" in preview.json()["detail"]

    convert = client.post(
        "/api/convert",
        files=[("files", ("poster.png", BytesIO(_png()), "image/png"))],
        data={
            "presets": ["normal"],
            "mode": "subject",
            "rect": "0.12,0.08,0.76,0.84",
            "sam_model": "sam2-large",
        },
    )
    assert convert.status_code == 502
    assert "内存不足" in convert.json()["detail"]


def test_segment_progress_endpoint():
    from highlight import progress

    progress.begin("job-web-progress")
    progress.report("load", percent=30, detail="加载模型")
    client = TestClient(app)
    data = client.get("/api/segment-progress", params={"job": "job-web-progress"}).json()
    assert data["phase"] == "load"
    assert data["percent"] >= 30
    assert data["detail"] == "加载模型"
    idle = client.get("/api/segment-progress", params={"job": "unknown-job"}).json()
    assert idle["phase"] == "idle"
    bad = client.get("/api/segment-progress", params={"job": "x"}).json()
    assert bad["phase"] == "idle"


def test_suggest_rect_removed():
    client = TestClient(app)
    response = client.post(
        "/api/suggest-rect",
        files=[("file", ("poster.png", BytesIO(_png()), "image/png"))],
    )
    assert response.status_code == 404


def test_demo_source_and_index_mention_subject():
    client = TestClient(app)
    source = client.get("/api/demo-source")
    assert source.status_code == 200
    assert source.headers["content-type"].startswith("image/png")
    page = client.get("/")
    assert page.status_code == 200
    assert "开始转换" in page.text
    assert "提亮方式" in page.text
    assert "框选主体" in page.text
    assert "添加主体" in page.text
    assert "Spotlight" in page.text
    assert "A tool for converting SDR to Ultra HDR" in page.text
    assert "HighLight" not in page.text
    assert "app.js?v=34" in page.text
    assert "当前屏幕" in page.text
    assert "hdr-screen" in page.text
    assert "试用示例图" not in page.text
    assert "选一种" not in page.text
    assert "可多选" not in page.text
    assert "默认是 SAM 2.1 Base+" not in page.text
    assert "分割模型" in page.text
    assert "自动建议" not in page.text
    css = client.get("/web/app.css")
    assert css.status_code == 200
    assert ".set-timing" in css.text
    assert "@media (hover: none), (pointer: coarse), (max-width: 860px)" in css.text
    assert "backdrop-filter: none" in css.text
    js = client.get("/web/app.js")
    assert js.status_code == 200
    assert "SAM 2.1" in js.text
    assert "整体" in js.text
    assert "高光提亮" in js.text
    assert "dynamic-range: high" in js.text
    assert "高光曲线" not in js.text
    assert "GainMap" in js.text
    assert "仍可用当前选择转换" not in js.text
    assert "内存打满" in js.text
    assert "正在准备抠图" in js.text
    assert ".subject-progress" in css.text
    gainmap_js = client.get("/web/gainmap.js")
    assert gainmap_js.status_code == 200
