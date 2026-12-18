"""Guard the post9 native download/extraction boundary for #1075."""

import ast
import re
import subprocess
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
            ast.literal_eval(token) for token in re.findall(r'"(?:\\.|[^"\\])*"', macro)
        )
    raise AssertionError(f"missing C string macro: {name}")


def test_cpp_downloader_is_versioned_and_staged() -> None:
    source = (ROOT / "src/cpp/openjtalk_dictionary_manager.c").read_text(
        encoding="utf-8"
    )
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
    assert (
        'TAR_ROOT_DIR = "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary"' in source
    )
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
    workflow = (ROOT / ".github/workflows/_build-test-cpp.yml").read_text(
        encoding="utf-8"
    )
    assert "cp -R build/share/open_jtalk/dic/. build/naist-jdic/" in workflow
    assert "PIPER_PLUS_EXPECT_POST9_DICTIONARY=1" in workflow
    for legacy in (
        "open_jtalk_dic_utf_8",
        "sourceforge.net/projects/open-jtalk",
        R9Y9_URL,
    ):
        assert legacy not in workflow, legacy

    cmake = (ROOT / "cmake/ExternalDeps.cmake").read_text(encoding="utf-8")
    assert f'set(PYOPENJTALK_PLUS_URL "{URL}")' in cmake
    assert cmake.count(f"URL_HASH SHA256={SHA}") == 2
    assert (
        'set(OPENJTALK_DIC_DIR "${CMAKE_CURRENT_BINARY_DIR}/share/open_jtalk/dic")'
        in cmake
    )
    assert "<SOURCE_DIR>/pyopenjtalk/dictionary ${OPENJTALK_DIC_DIR}" in cmake


DOCKERFILES = (
    "docker/cpp-inference/Dockerfile",
    "docker/cpp-inference/Dockerfile.distroless",
)


def test_docker_cpp_images_fall_back_to_the_post9_sdist() -> None:
    """The images install the dictionary cmake extracts; the fallback for an
    install prefix without it downloads the same pinned sdist."""
    for relative in DOCKERFILES:
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert f'"{URL}"' in source, relative
        # No pipe into sha256sum: hadolint DL4006 rejects a RUN with a pipe
        # unless the shell sets pipefail, and the images keep /bin/sh.
        assert (
            f"printf '%s  %s\\n' {SHA} /tmp/pyopenjtalk_plus.tar.gz"
            " > /tmp/pyopenjtalk_plus.sha256" in source
        ), relative
        assert "sha256sum -c /tmp/pyopenjtalk_plus.sha256" in source, relative
        assert "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary" in source, relative
        assert "open_jtalk_dic_utf_8" not in source, relative


WASM_LEGACY_DICTIONARY = (
    "src/wasm/openjtalk-web/assets/dict",
    "src/wasm/openjtalk-web/assets/dict.tar.gz",
    "src/wasm/openjtalk-web/assets/assets.json",
)


def test_wasm_legacy_dictionary_is_generated_not_tracked() -> None:
    """The tracked copy was r9y9 1.11; prepare-dictionary.sh writes post9."""
    tracked = subprocess.run(
        ["git", "ls-files", "--", *WASM_LEGACY_DICTIONARY],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert tracked == []
    ignore = (ROOT / "src/wasm/openjtalk-web/.gitignore").read_text(encoding="utf-8")
    for line in ("assets/dict/", "assets/dict.tar.gz", "assets/assets.json"):
        assert line in ignore.splitlines(), line
    wrapper = (ROOT / "src/wasm/openjtalk-web/prepare-assets.sh").read_text(
        encoding="utf-8"
    )
    assert 'exec bash "$SCRIPT_DIR/prepare-dictionary.sh"' in wrapper


# The r9y9 / SourceForge dictionary downloads #1075 replaced. A file may name
# them only to record that history: the files below and the changelogs.
LEGACY_DICTIONARY_SOURCES = (
    "github.com/r9y9/open_jtalk/releases",
    "sourceforge.net/projects/open-jtalk",
    "open_jtalk_dic_utf_8-1.11.tar.gz",
)
LEGACY_DICTIONARY_HISTORY = {
    "docs/design/openjtalk-native-1075.md",
    "tests/scripts/test_openjtalk_post9_download_contract.py",
}


def test_r9y9_dictionary_downloads_do_not_come_back() -> None:
    args = ["git", "grep", "-l", "-F"]
    for pattern in LEGACY_DICTIONARY_SOURCES:
        args += ["-e", pattern]
    found = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    assert found.returncode in (0, 1), found.stderr  # 1 = no match
    offenders = sorted(
        path
        for path in set(found.stdout.split()) - LEGACY_DICTIONARY_HISTORY
        if not Path(path).name.startswith("CHANGELOG")
    )
    assert offenders == [], (
        "r9y9 OpenJTalk dictionary download outside the #1075 history: "
        f"{offenders}; use the pinned pyopenjtalk-plus post9 sdist"
    )


def _kotlin_str_const(source: str, name: str) -> str:
    match = re.search(rf'const val {name}\s*=\s*((?:"[^"]*"\s*\+?\s*)+)', source)
    assert match, f"missing Kotlin const val: {name}"
    return "".join(re.findall(r'"([^"]*)"', match.group(1)))


def test_kotlin_downloader_defaults_to_the_post9_sdist() -> None:
    """The Maven AAR's no-argument download used a 404 HF tar (#1083)."""
    source = (
        ROOT
        / "android/piper-plus-g2p/src/main/java/com/piperplus/g2p/DictionaryDownloader.kt"
    ).read_text(encoding="utf-8")
    assert _kotlin_str_const(source, "POST9_URL") == URL
    assert _kotlin_str_const(source, "POST9_SHA256") == SHA
    assert (
        _kotlin_str_const(source, "POST9_DICT_PREFIX")
        == "pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/"
    )
    assert _kotlin_str_const(source, "POST9_DIR_NAME") == "pyopenjtalk_plus-0.4.1.post9"
    assert R9Y9_URL not in source
