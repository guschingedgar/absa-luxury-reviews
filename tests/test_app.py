"""Smoke test of the Streamlit demo with a tiny trained model (no download)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from tests.test_luxury import trained_run  # noqa: F401  (reuse the fixtures)
from tests.test_training import tiny_run  # noqa: F401

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_demo_runs_and_analyses_a_review(trained_run, tmp_path, monkeypatch):  # noqa: F811
    summary = tmp_path / "summary.csv"
    summary.write_text("aspect,mentions,positive,negative,neutral,share_positive\n"
                       "quality,355,305,46,4,0.859\nstrap,87,32,42,13,0.368\n")
    monkeypatch.setenv("MODEL_DIR", str(trained_run))
    monkeypatch.setenv("LUXURY_SUMMARY", str(summary))

    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert len(app.tabs) == 5

    app.text_area[0].input("The screen is amazing but the battery dies.").run()
    app.button[0].click().run()
    assert not app.exception
    assert any("Read in" in m.value for m in app.markdown)

    app.text_area[0].input("").run()
    app.button[0].click().run()
    assert any("Write a review first" in w.value for w in app.warning)


def test_demo_explains_missing_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "nothing"))
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert app.error and "No trained model" in app.error[0].value
