"""Keep the active C++ and C# r9y9 dictionary fallback identities aligned."""

from __future__ import annotations

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
URL = "https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz"
SHA256 = "fe6ba0e43542cef98339abdffd903e062008ea170b04e7e2a35da805902f382a"


def _pin(text: str, name: str) -> str:
    match = re.search(
        rf"{re.escape(name)}\s*(?:=\s*)?\"([^\"]+)\"", text
    )
    assert match, f"missing {name}"
    return match.group(1)


def _assert_pin(url: str, sha256: str) -> None:
    assert url == URL
    assert sha256 == SHA256


def test_active_cpp_and_csharp_download_paths_share_the_same_r9y9_pin() -> None:
    cpp = (ROOT / "src/cpp/openjtalk_dictionary_manager.c").read_text(encoding="utf-8")
    csharp = (ROOT / "src/csharp/PiperPlus.Core/Config/DictionaryManager.cs").read_text(
        encoding="utf-8"
    )
    _assert_pin(_pin(cpp, "DICTIONARY_URL"), _pin(cpp, "DICTIONARY_SHA256"))
    _assert_pin(_pin(csharp, "DictionaryUrl"), _pin(csharp, "DictionarySha256"))
    assert "ensure_openjtalk_dictionary" in (
        ROOT / "src/cpp/openjtalk_wrapper.c"
    ).read_text(encoding="utf-8")
    assert "DictionaryManager.EnsureDictionaryAsync" in (
        ROOT / "src/csharp/PiperPlus.Cli/DotNetG2PEngine.cs"
    ).read_text(encoding="utf-8")


def test_pin_contract_rejects_a_drifted_sha() -> None:
    with pytest.raises(AssertionError):
        _assert_pin(URL, "0" * 64)
