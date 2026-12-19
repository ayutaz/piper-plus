"""Unit tests for scripts/check_voice_catalog_parity.py."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_voice_catalog_parity.py"
NOTICE_KEY = "ja_JP-tsukuyomi-chan-medium"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "check_voice_catalog_parity", SCRIPT_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gate():
    return _load_module()


@pytest.fixture(scope="module")
def canonical(gate):
    return gate.load_canonical()


def _copy_mirrors(tmp_path: Path, mirrors: dict[str, Path]) -> dict[str, Path]:
    copies: dict[str, Path] = {}
    for index, (label, path) in enumerate(mirrors.items()):
        copy = tmp_path / f"mirror{index}{path.suffix}"
        copy.write_bytes(path.read_bytes())
        copies[label] = copy
    return copies


def test_repository_mirrors_are_in_sync(gate):
    assert gate.main() == 0


def test_canonical_tsukuyomi_entry_has_notice(canonical):
    entry = canonical[NOTICE_KEY]
    assert entry["notice"], "the Tsukuyomi-chan entry must carry the usage notice"
    joined = "\n".join(entry["notice"])
    assert "Piper Plus:つくよみちゃん" in joined
    assert "https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan" in joined
    assert entry["onnx_file"] in entry["notice_files"]


@pytest.mark.parametrize("table", ["MIRRORS", "ALIAS_MIRRORS", "NOTICE_MIRRORS"])
def test_removing_a_notice_line_from_any_mirror_fails(gate, canonical, tmp_path, table):
    copies = _copy_all(gate, tmp_path)
    assert _run(gate, copies) == 0, "copied mirrors must pass before the mutation"

    line = canonical[NOTICE_KEY]["notice"][-1]
    for label, path in copies[table].items():
        text = gate.normalize_mirror_text(path.read_text(encoding="utf-8"))
        assert line in text, label
        path.write_text(text.replace(line, "removed"), encoding="utf-8")
        assert _run(gate, copies) == 1, label
        path.write_text(text, encoding="utf-8")


def test_unicode_escaped_mirror_matches(gate, canonical, tmp_path):
    entry = canonical[NOTICE_KEY]
    escaped = "\n".join(
        line.encode("ascii", "backslashreplace").decode("ascii")
        for line in [*entry["notice"], *entry["notice_files"], entry["repo_id"]]
    )
    assert "\\u" in escaped
    mirror = tmp_path / "escaped.js"
    mirror.write_text(escaped, encoding="utf-8")
    assert gate.check_notice_entry(NOTICE_KEY, entry, "escaped", mirror) == []


@pytest.mark.parametrize("bad", ['say "hi"', "back\\slash", "   "])
def test_canonical_notice_line_must_be_literal_safe(gate, bad):
    entry = {"notice": [bad], "notice_files": ["x.onnx"]}
    assert gate.validate_canonical_notice("k", entry)


def test_notice_without_notice_files_is_rejected(gate):
    assert gate.validate_canonical_notice("k", {"notice": ["ok"]})


def _all_mirrors(gate) -> dict[str, dict[str, Path]]:
    return {
        "MIRRORS": gate.MIRRORS,
        "ALIAS_MIRRORS": gate.ALIAS_MIRRORS,
        "NOTICE_MIRRORS": gate.NOTICE_MIRRORS,
    }


def _copy_all(gate, tmp_path: Path) -> dict[str, dict[str, Path]]:
    copies: dict[str, dict[str, Path]] = {}
    for table, mirrors in _all_mirrors(gate).items():
        target = tmp_path / table
        target.mkdir()
        copies[table] = _copy_mirrors(target, mirrors)
    return copies


def _run(gate, copies: dict[str, dict[str, Path]]) -> int:
    return gate.main(
        mirrors=copies["MIRRORS"],
        alias_mirrors=copies["ALIAS_MIRRORS"],
        notice_mirrors=copies["NOTICE_MIRRORS"],
    )


@pytest.mark.parametrize(
    "label",
    [
        "C# VoiceCatalog.cs",
        "C++ piper_plus_voices.json",
        "C++ embedded catalog",
        "Go voice_catalog.go",
        "Python download.py",
        "Rust model_download.rs",
    ],
)
def test_swapping_voice_files_within_identity_fails(gate, tmp_path, label):
    """File-wide presence must not allow tsukuyomi/css10 identity swaps."""
    copies = _copy_all(gate, tmp_path)
    assert _run(gate, copies) == 0
    path = copies["MIRRORS"][label]
    text = path.read_text(encoding="utf-8")
    tsukuyomi = "tsukuyomi-chan-6lang-fp16.onnx"
    css10 = "css10-ja-6lang-fp16.onnx"
    if label in {"C++ piper_plus_voices.json", "C++ embedded catalog"}:
        if label == "C++ embedded catalog":
            match = re.search(
                r'(PIPER_PLUS_CATALOG_JSON\s*=\s*R"JSON\(\s*)(.*?)(\s*\)JSON")',
                text,
                re.DOTALL,
            )
            assert match
            payload = match.group(2)
            data = json.loads(payload)
        else:
            data = json.loads(text)
        ts = data["ja_JP-tsukuyomi-chan-medium"]["files"]
        css = data["ja_JP-css10-6lang-medium"]["files"]
        data["ja_JP-tsukuyomi-chan-medium"]["files"] = css
        data["ja_JP-css10-6lang-medium"]["files"] = ts
        if label == "C++ embedded catalog":
            path.write_text(
                text[: match.start(2)]
                + json.dumps(data, ensure_ascii=False, indent=4)
                + text[match.end(2) :],
                encoding="utf-8",
            )
        else:
            path.write_text(json.dumps(data), encoding="utf-8")
    else:
        path.write_text(
            text.replace(tsukuyomi, "__css10_tmp__.onnx")
            .replace(css10, tsukuyomi)
            .replace("__css10_tmp__.onnx", css10),
            encoding="utf-8",
        )
    assert _run(gate, copies) == 1, label


def _names(entry: dict) -> list[str]:
    return [entry["key"], *entry["aliases"]]


def test_canonical_catalog_models_list_their_repo_id_as_an_alias(canonical):
    for key, entry in canonical.items():
        assert entry["repo_id"] in entry["aliases"], key


@pytest.mark.parametrize("table", ["MIRRORS", "ALIAS_MIRRORS"])
def test_removing_any_name_from_a_mirror_fails(gate, canonical, tmp_path, table):
    """Every key and every alias is required, not just one of them."""
    copies = _copy_all(gate, tmp_path)
    assert _run(gate, copies) == 0, "copied mirrors must pass before the mutation"

    for label, path in copies[table].items():
        original = path.read_text(encoding="utf-8")
        text = gate.normalize_mirror_text(original)
        for key, entry in canonical.items():
            for name in _names(entry):
                quoted = [q for q in (f'"{name}"', f"'{name}'") if q in text]
                assert quoted, f"{label}: {key} name {name!r} must be a string literal"
                mutated = text
                for literal in quoted:
                    mutated = mutated.replace(literal, '"removed-name"')
                path.write_text(mutated, encoding="utf-8")
                assert _run(gate, copies) == 1, f"{label}: removing {name!r} must fail"
        path.write_text(original, encoding="utf-8")


def test_a_name_inside_a_longer_literal_does_not_count(gate, canonical, tmp_path):
    """`"ja-tsukuyomi"` must not satisfy the alias `tsukuyomi`."""
    entry = canonical[NOTICE_KEY]
    mirror = tmp_path / "partial.rs"
    mirror.write_text(
        "\n".join(
            [
                # The repo inside a URL: present, but not as the repo-ID alias.
                f'"https://huggingface.co/{entry["repo_id"]}/resolve/main"',
                f'"{entry["onnx_file"]}"',
                f'"{entry["config_file"]}"',
                *(f'"x-{name}"' for name in _names(entry)),
            ]
        ),
        encoding="utf-8",
    )
    failures = gate.check_alias_entry(NOTICE_KEY, entry, "partial", mirror)
    name_failures = [f for f in failures if "not found as a string literal" in f]
    assert len(name_failures) == len(_names(entry))


def test_canonical_drift_is_reported(gate, tmp_path):
    data = json.loads(gate.CANONICAL.read_text(encoding="utf-8"))
    data["voice_catalog"][NOTICE_KEY]["notice"].append("a line no mirror has")
    canonical_copy = tmp_path / "vectors.json"
    canonical_copy.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert gate.main(canonical_path=canonical_copy) == 1


def test_wasm_catalog_metadata_swaps_fail_even_when_notice_text_remains(
    gate, canonical, tmp_path
):
    """Catalog fields must be checked separately from MODEL_NOTICES text."""
    copies = _copy_all(gate, tmp_path)
    assert _run(gate, copies) == 0
    wasm_path = copies["MIRRORS"]["WASM model-manager.js"]
    original = wasm_path.read_text(encoding="utf-8")

    for source_key, target_key in [
        (NOTICE_KEY, "ja_JP-css10-6lang-medium"),
        ("ja_JP-css10-6lang-medium", NOTICE_KEY),
    ]:
        source = canonical[source_key]
        target = canonical[target_key]
        for old, new in [
            (source["onnx_file"], target["onnx_file"]),
            (source["repo_id"], target["repo_id"]),
        ]:
            # Replace only the catalog occurrence; later notice text remains.
            mutated = original.replace(old, new, 1)
            assert mutated != original
            wasm_path.write_text(mutated, encoding="utf-8")
            assert _run(gate, copies) == 1, (source_key, old)
            wasm_path.write_text(original, encoding="utf-8")


# ---------------------------------------------------------------------------
# description (Issue #1083 item 6): one wording, kept in the canonical entry
# ---------------------------------------------------------------------------

DESCRIPTION_MIRROR_LABELS = [
    "C# VoiceCatalog.cs",
    "C++ piper_plus_voices.json",
    "C++ embedded catalog",
    "Python download.py",
    "Python piper_train model_manager.py",
    "Rust model_download.rs",
]


def _mirror_table(copies: dict[str, dict[str, Path]], label: str) -> Path:
    for mirrors in copies.values():
        if label in mirrors:
            return mirrors[label]
    raise KeyError(label)


def test_every_canonical_entry_has_a_description(canonical):
    for key, entry in canonical.items():
        assert isinstance(entry.get("description"), str), key
        assert entry["description"].strip(), key


@pytest.mark.parametrize("bad", ['say "hi"', "back\\slash", "   ", ""])
def test_canonical_description_must_be_literal_safe(gate, bad):
    assert gate.validate_canonical_description("k", {"description": bad})


def test_canonical_description_is_required(gate):
    assert gate.validate_canonical_description("k", {})


def test_every_mirror_is_checked_or_exempted_for_description(gate):
    """A mirror is either compared or carries a written reason for skipping."""
    labels = set(gate.MIRRORS) | set(gate.NOTICE_MIRRORS)
    checked = set(gate.DESCRIPTION_MIRRORS)
    exempt = set(gate.DESCRIPTION_EXEMPT)
    assert checked == set(DESCRIPTION_MIRROR_LABELS)
    assert checked | exempt == labels
    assert not checked & exempt
    assert all(reason.strip() for reason in gate.DESCRIPTION_EXEMPT.values())


@pytest.mark.parametrize("label", DESCRIPTION_MIRROR_LABELS)
def test_changing_a_description_in_any_mirror_fails(gate, canonical, tmp_path, label):
    copies = _copy_all(gate, tmp_path)
    assert _run(gate, copies) == 0, "copied mirrors must pass before the mutation"
    path = _mirror_table(copies, label)
    original = path.read_text(encoding="utf-8")
    for key, entry in canonical.items():
        description = entry["description"]
        if description not in original:
            # The training-side registry has no zero-shot base entry.
            assert label == "Python piper_train model_manager.py", (label, key)
            assert key == "multilingual-zero-shot-base-zs-v1"
            continue
        path.write_text(
            original.replace(description, description + " (changed)", 1),
            encoding="utf-8",
        )
        assert _run(gate, copies) == 1, (label, key)
        path.write_text(original, encoding="utf-8")


def test_canonical_description_change_is_reported(gate, tmp_path):
    data = json.loads(gate.CANONICAL.read_text(encoding="utf-8"))
    data["voice_catalog"][NOTICE_KEY]["description"] = "a wording no mirror has"
    canonical_copy = tmp_path / "vectors.json"
    canonical_copy.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert gate.main(canonical_path=canonical_copy) == 1


# ---------------------------------------------------------------------------
# size: the manifest's published `bytes` is canonical (PR #1307 decision)
# ---------------------------------------------------------------------------

# label -> (literal in the mirror, mutated literal). Each mirror is mutated at
# a size it carries; Rust holds only the ONNX size, piper_train has no base.
SIZE_MUTATIONS = {
    "C# VoiceCatalog.cs": ("40777457", "40777458"),
    "C++ piper_plus_voices.json": ("40777457", "40777458"),
    "C++ embedded catalog": ("40777457", "40777458"),
    "Go voice_catalog.go": ("40_777_457", "40_777_458"),
    "Python download.py": ("40777457", "40777458"),
    "Python piper_train model_manager.py": ("6901", "6902"),
    "Rust model_download.rs": ("40_777_457", "40_777_458"),
}


def test_every_mirror_is_checked_or_exempted_for_size(gate):
    labels = set(gate.MIRRORS) | set(gate.NOTICE_MIRRORS)
    checked = set(gate.SIZE_MIRRORS)
    exempt = set(gate.SIZE_EXEMPT)
    assert checked == set(SIZE_MUTATIONS)
    assert checked | exempt == labels
    assert not checked & exempt
    assert all(reason.strip() for reason in gate.SIZE_EXEMPT.values())


@pytest.mark.parametrize("label", sorted(SIZE_MUTATIONS))
def test_changing_a_size_in_any_mirror_fails(gate, tmp_path, label):
    copies = _copy_all(gate, tmp_path)
    assert _run(gate, copies) == 0, "copied mirrors must pass before the mutation"
    path = _mirror_table(copies, label)
    original = path.read_text(encoding="utf-8")
    old, new = SIZE_MUTATIONS[label]
    assert old in original, label
    path.write_text(original.replace(old, new, 1), encoding="utf-8")
    assert _run(gate, copies) == 1, label


def test_dropping_a_size_from_a_mirror_fails(gate, tmp_path):
    """A size-carrying mirror must carry the size of every catalog file."""
    copies = _copy_all(gate, tmp_path)
    path = copies["MIRRORS"]["Go voice_catalog.go"]
    original = path.read_text(encoding="utf-8")
    mutated = original.replace(', SizeBytes: 6_901}', '}', 1)
    assert mutated != original
    path.write_text(mutated, encoding="utf-8")
    assert _run(gate, copies) == 1


def test_manifest_bytes_change_is_reported(gate, tmp_path):
    manifest = gate.MANIFEST.read_text(encoding="utf-8")
    assert "bytes = 6901\n" in manifest
    manifest_copy = tmp_path / "manifest.toml"
    manifest_copy.write_text(
        manifest.replace("bytes = 6901\n", "bytes = 6902\n", 1), encoding="utf-8"
    )
    assert gate.main(manifest_path=manifest_copy) == 1


def test_catalog_file_missing_from_manifest_is_reported(gate, tmp_path):
    manifest = gate.MANIFEST.read_text(encoding="utf-8")
    manifest_copy = tmp_path / "manifest.toml"
    manifest_copy.write_text(
        manifest.replace('filename = "css10-ja-6lang-fp16.onnx"', 'filename = "gone.onnx"'),
        encoding="utf-8",
    )
    assert gate.main(manifest_path=manifest_copy) == 1
