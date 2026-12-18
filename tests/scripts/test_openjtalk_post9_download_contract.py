"""Guard the post9 native download/extraction boundary for #1075."""

import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
URL = (
    "https://files.pythonhosted.org/packages/1a/e7/03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/"
    "pyopenjtalk_plus-0.4.1.post9.tar.gz"
)
SHA = "cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99"
R9Y9_URL = "https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/"


def _c_string_macro(source: str, name: str) -> str:
    lines = source.splitlines()
    for index, line in enumerate(lines):
        if not line.startswith(f"#define {name} "):
            continue
        macro = line.split(None, 2)[2]
        while line.rstrip().endswith("\\"):
            index += 1
            line = lines[index]
            macro += "\n" + line
        return "".join(
            ast.literal_eval(token)
            for token in re.findall(r'"(?:\\.|[^"\\])*"', macro)
        )
    raise AssertionError(f"missing C string macro: {name}")


def test_cpp_downloader_is_versioned_and_staged() -> None:
    source = (ROOT / "src/cpp/openjtalk_dictionary_manager.c").read_text(encoding="utf-8")
    assert _c_string_macro(source, "DICTIONARY_URL") == URL
    assert f'DICTIONARY_SHA256 "{SHA}"' in source
    assert 'DICTIONARY_DIR "pyopenjtalk_plus-0.4.1.post9"' in source
    assert "DICTIONARY_ARCHIVE_PREFIX" in source
    assert "create_dictionary_staging_dir" in source
    assert "rename(staged_dict_path, final_dict_path)" in source
    assert R9Y9_URL not in source
    wrapper = (ROOT / "src/cpp/openjtalk_wrapper.c").read_text(encoding="utf-8")
    assert "ensure_openjtalk_dictionary" in wrapper


def test_csharp_downloader_selects_only_post9_dictionary_members() -> None:
    source = (ROOT / "src/csharp/PiperPlus.Core/Config/DictionaryManager.cs").read_text(
        encoding="utf-8"
    )
    assert URL in source
    assert f'"{SHA}"' in source
    assert 'DictionaryDirName = "pyopenjtalk_plus-0.4.1.post9"' in source
    assert "DictionaryArchiveFiles" in source
    assert "DictionaryArchivePrefix" in source
    assert "stagedDictPath" in source
    assert R9Y9_URL not in source
    cli = (ROOT / "src/csharp/PiperPlus.Cli/DotNetG2PEngine.cs").read_text(
        encoding="utf-8"
    )
    assert "DictionaryManager.EnsureDictionaryAsync" in cli


def test_linux_windows_packaging_uses_the_same_post9_member_root() -> None:
    source = (ROOT / ".github/workflows/build-piper.yml").read_text(encoding="utf-8")
    assert source.count(URL) == 2
    assert source.count(SHA) == 2
    assert source.count("pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary") == 2
    assert R9Y9_URL not in source


def _rust_str_const(source: str, name: str) -> str:
    match = re.search(rf'const {name}: &str =\s*"((?:\\.|[^"\\])*)";', source, re.S)
    assert match, f"missing Rust &str const: {name}"
    # A backslash before a newline continues the literal and drops the
    # newline and the next line's leading whitespace.
    return re.sub(r"\\\n\s*", "", match.group(1))


def test_rust_downloader_selects_only_post9_dictionary_members() -> None:
    source = (ROOT / "src/rust/piper-core/src/dictionary_manager.rs").read_text(
        encoding="utf-8"
    )
    assert _rust_str_const(source, "DICTIONARY_URL") == URL
    assert f'"{SHA}"' in source
    assert 'DICTIONARY_DIR_NAME: &str = "pyopenjtalk_plus-0.4.1.post9"' in source
    assert '"pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/"' in source
    assert R9Y9_URL not in source


def test_npm_dict_loader_defaults_to_the_post9_sdist() -> None:
    source = (ROOT / "src/wasm/g2p/src/dict-loader.js").read_text(encoding="utf-8")
    assert f'"{URL}"' in source
    assert f'DICT_SHA256 = "{SHA}"' in source
    assert 'TAR_ROOT_DIR = "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary"' in source
    assert R9Y9_URL not in source


def test_pages_dictionary_metadata_is_generated_from_the_post9_pins() -> None:
    source = (ROOT / "src/wasm/openjtalk-web/prepare-dictionary.sh").read_text(
        encoding="utf-8"
    )
    assert f'DICT_URL="{URL}"' in source
    assert f'DICT_SHA256="{SHA}"' in source
    assert 'DICT_ROOT="pyopenjtalk_plus-$DICT_VERSION"' in source
    assert '"version": "pyopenjtalk-plus-$DICT_VERSION"' in source
    assert '"source_sha256": "$DICT_SHA256"' in source
    assert 'DICT_ROOT="open_jtalk_dic_utf_8-1.11"' not in source
    assert '"version": "1.11"' not in source


def test_cpp_ctest_loads_the_post9_dictionary_cmake_extracts() -> None:
    """The C++ CI jobs point OPENJTALK_DICTIONARY_PATH at build/naist-jdic.

    It used to be r9y9 open_jtalk_dic_utf_8-1.11 from SourceForge, so the
    Japanese ID comparisons in test_phoneme_ids_layout fell back to a layout
    check. The step now copies the dictionary cmake extracted from the pinned
    post9 sdist (URL_HASH below), so there is no second URL to drift.
    """
    workflow = (ROOT / ".github/workflows/_build-test-cpp.yml").read_text(encoding="utf-8")
    assert "cp -R build/share/open_jtalk/dic/. build/naist-jdic/" in workflow
    assert "PIPER_PLUS_EXPECT_POST9_DICTIONARY=1" in workflow
    for legacy in ("open_jtalk_dic_utf_8", "sourceforge.net/projects/open-jtalk", R9Y9_URL):
        assert legacy not in workflow, legacy

    cmake = (ROOT / "cmake/ExternalDeps.cmake").read_text(encoding="utf-8")
    assert f'set(PYOPENJTALK_PLUS_URL "{URL}")' in cmake
    assert cmake.count(f"URL_HASH SHA256={SHA}") == 2
    assert 'set(OPENJTALK_DIC_DIR "${CMAKE_CURRENT_BINARY_DIR}/share/open_jtalk/dic")' in cmake
    assert "<SOURCE_DIR>/pyopenjtalk/dictionary ${OPENJTALK_DIC_DIR}" in cmake
