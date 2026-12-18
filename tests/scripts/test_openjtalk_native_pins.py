"""Native OpenJTalk inputs stay on the approved #1075 identities."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
POST9_URL = (
    "https://files.pythonhosted.org/packages/1a/e7/03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/"
    "pyopenjtalk_plus-0.4.1.post9.tar.gz"
)
POST9_SHA256 = "cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99"
R9Y9_SHA256 = "fe6ba0e43542cef98339abdffd903e062008ea170b04e7e2a35da805902f382a"


def test_cmake_uses_post9_sdist_for_library_and_dictionary() -> None:
    source = (ROOT / "cmake/ExternalDeps.cmake").read_text(encoding="utf-8")
    assert source.count(POST9_URL) == 1
    assert source.count(f"URL_HASH SHA256={POST9_SHA256}") == 2
    assert "pyopenjtalk_plus-0.4.1.post8.tar.gz" not in source


def test_go_openjtalk_builder_uses_the_same_post9_sdist() -> None:
    source = (ROOT / "src/go/scripts/build-openjtalk.sh").read_text(encoding="utf-8")
    assert f"url={POST9_URL}" in source
    assert f"sha256={POST9_SHA256}" in source
    assert "pyopenjtalk_plus-0.4.1.post7.tar.gz" not in source


def test_r9y9_fallback_dictionary_identity_is_explicitly_separate() -> None:
    source = (ROOT / "docs/design/openjtalk-native-1075.md").read_text(encoding="utf-8")
    assert R9Y9_SHA256 in source
    # The tracked r9y9 copy of the legacy C-WASM dictionary was removed.
    assert "removed the three paths from the repository" in source
    assert "C# Core does not bundle dictionary bytes" in source
