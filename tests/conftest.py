"""Shared fixtures. Installs a CJK font when OCR outline tests need one."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

_WQY = Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc")


def _has_wqy() -> bool:
    if _WQY.exists():
        return True
    try:
        out = subprocess.check_output(
            ["fc-list", ":family"], text=True, stderr=subprocess.DEVNULL
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False
    return "WenQuanYi Micro Hei" in out


def _install_wqy() -> bool:
    if shutil.which("apt-get") is None:
        return False
    sudo = ["sudo"] if shutil.which("sudo") else []
    try:
        subprocess.run([*sudo, "apt-get", "update", "-qq"], check=True, timeout=180)
        subprocess.run(
            [*sudo, "apt-get", "install", "-y", "-qq", "fonts-wqy-microhei"],
            check=True,
            timeout=180,
        )
        if shutil.which("fc-cache"):
            subprocess.run(["fc-cache", "-f"], check=False, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return False
    return _has_wqy()


@pytest.fixture(scope="session", autouse=True)
def ensure_cjk_font():
    """outlined_text_pdf uses WenQuanYi Micro Hei; GitHub runners don't ship it."""
    if not _has_wqy():
        _install_wqy()
