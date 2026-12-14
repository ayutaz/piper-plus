"""Regression contracts for CMake external download fallback URLs."""

from __future__ import annotations

import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DEPS = REPO_ROOT / "cmake" / "ExternalDeps.cmake"


def _block(text: str, name: str, next_name: str) -> str:
    start = re.search(rf"ExternalProject_Add\(\s+{re.escape(name)}\b", text)
    end = re.search(
        rf"ExternalProject_Add\(\s+{re.escape(next_name)}\b", text[start.end() :]
    )
    assert start and end
    start_index = start.start()
    end_index = start.end() + end.start()
    return text[start_index:end_index]


def test_fmt_and_spdlog_use_official_hash_checked_fallbacks():
    text = EXTERNAL_DEPS.read_text(encoding="utf-8")
    fmt = _block(text, "fmt_external", "spdlog_external")
    spdlog_start = re.search(r"ExternalProject_Add\(\s+spdlog_external\b", text)
    assert spdlog_start
    spdlog = text[spdlog_start.start() : text.index("# ---- HTSEngine", spdlog_start.start())]

    assert '"https://github.com/fmtlib/fmt/archive/refs/tags/${FMT_VERSION}.zip"' in fmt
    assert '"https://codeload.github.com/fmtlib/fmt/zip/refs/tags/${FMT_VERSION}"' in fmt
    assert 'DOWNLOAD_NAME "fmt-${FMT_VERSION}.zip"' in fmt
    assert "URL_HASH SHA512=e7c451e822bf4e5c1b7668e4e79785b3346459057b6b657d6fd2c7232dd5a42917c513bd976a11a67d83ed37a8e2251895ceefc61326f09c229dbc268d8da1d1" in fmt

    assert '"https://github.com/gabime/spdlog/archive/refs/tags/v${SPDLOG_VERSION}.zip"' in spdlog
    assert '"https://codeload.github.com/gabime/spdlog/zip/refs/tags/v${SPDLOG_VERSION}"' in spdlog
    assert 'DOWNLOAD_NAME "spdlog-${SPDLOG_VERSION}.zip"' in spdlog
    assert "URL_HASH SHA512=6a59a7fda59b81fc08921e06bac27f2b175a14560c25f85369987e976b907f937089b0082f06baa8819ca6a04998ba9c1fcf982b8b33fd7fe9aafb793b9c1bb7" in spdlog

    assert "DOWNLOAD_TRIES" not in fmt
    assert "DOWNLOAD_TRIES" not in spdlog


def test_fallbacks_are_not_arbitrary_mirrors():
    text = EXTERNAL_DEPS.read_text(encoding="utf-8")
    spdlog_start = re.search(r"ExternalProject_Add\(\s+spdlog_external\b", text)
    assert spdlog_start
    spdlog = text[spdlog_start.start() : text.index("# ---- HTSEngine", spdlog_start.start())]
    blocks = [
        _block(text, "fmt_external", "spdlog_external"),
        spdlog,
    ]
    for block in blocks:
        urls = re.findall(r'"(https://[^" ]+)"', block)
        assert len(urls) == 2
        assert all("github.com" in url or "codeload.github.com" in url for url in urls)
