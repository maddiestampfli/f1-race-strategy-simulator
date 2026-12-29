"""Application-level smoke test using Streamlit AppTest (no network required)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_app_boots_and_renders_without_exception():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=25)
    at.run()
    assert not at.exception, f"Unexpected Streamlit exceptions on Overview: {at.exception}"
