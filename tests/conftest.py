"""Shared fixtures for pdf2cad tests."""

from __future__ import annotations

from pathlib import Path

import pytest

_WQY = Path(__file__).resolve().parent / "fonts" / "wqy-microhei.ttc"


@pytest.fixture(scope="session", autouse=True)
def ensure_cjk_font():
    """Register the vendored WenQuanYi font used by outlined_text_pdf."""
    if not _WQY.is_file():
        return
    from ezdxf.fonts import fonts

    fonts.font_manager.scan_folder(_WQY.parent)
