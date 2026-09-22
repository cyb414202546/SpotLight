import pytest


@pytest.fixture(autouse=True)
def _isolate_sam_model_env(monkeypatch):
    monkeypatch.delenv("HIGHLIGHT_SAM_MODEL", raising=False)
