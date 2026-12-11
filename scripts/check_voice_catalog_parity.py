#!/usr/bin/env python3
# editorconfig-checker-disable-file (docstring uses 2-space indented lists)
"""Voice catalog parity checker across the runtime catalog mirrors.

`test/model_resolution_vectors.json` の `voice_catalog` を canonical source
として、各ランタイム (Python / C++ / Rust / C# / Go / WASM) の voice catalog
mirror の `repo_id` / `onnx_file` / `config_file` / `revision`、モデル名
(`key` と `aliases` のすべて)、利用案内 (`notice` / `notice_files`) を確認する。

Why: voice catalog は各ランタイムで「JSON ファイル」または「ハードコード」
の形で分散しており、Python と C++ は JSON、Rust/C#/Go はソース内ハード
コード。drift すると `--model tsukuyomi` がランタイムによって違う ONNX を
引いたり、alias 解決に失敗したり、利用案内の文面がランタイムごとに
食い違ったりする。

検証粒度: 各 catalog entry について以下を assert
  - full mirror (catalog を持つランタイム):
      - canonical の `repo_id` / `onnx_file` / `config_file` と任意の `revision` が出現
      - canonical の `key` と `aliases` の**すべて**が文字列リテラル
        (`"name"` か `'name'`) として出現。部分一致は数えない
        (`"ja-tsukuyomi"` は `tsukuyomi` の代わりにならない)
      - canonical の `notice` の各行と `notice_files` の各要素が出現
  - alias mirror (名前 → repo の対応だけを持つもの: WASM):
      - `repo_id`、`key` と `aliases` のすべて (文字列リテラル)、
        `notice` を持つ entry では `notice` の各行と `notice_files`
  - notice mirror (学習側 Python の旧カタログ。全モデルは持たない):
      - `notice` を持つ entry についてだけ、`repo_id`、`notice` の各行、
        `notice_files` の各要素が出現

これは完全な byte-for-byte 比較ではなく、「**同じモデルを指し、同じ
案内を持っている**」を保証する subset 比較。フィールド名や hard-code 表現は
言語固有でよい。mirror 側の `\\uXXXX` エスケープは照合前に文字へ戻す。
案内文の行には `"` と `\\` を入れない規則なので、各言語の文字列リテラル
にそのまま書ける (docs/reference/model-resolution.md §9)。

Source of truth: test/model_resolution_vectors.json (voice_catalog section)

Usage:
    python scripts/check_voice_catalog_parity.py

Exit codes:
    0 -- all runtime mirrors carry the canonical names / files / notices
    1 -- drift detected
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent

CANONICAL = REPO_ROOT / "test/model_resolution_vectors.json"

# Runtime mirrors that hold a full catalog. Each maps a label to the source
# file we will text-search. Python and C++ are JSON; Rust/C#/Go are source
# code. The check is identical (substring presence) for all of them.
MIRRORS: dict[str, Path] = {
    # NOTE: `src/python_run/piper_plus/voices.json` contains the 97-language
    # rhasspy upstream catalog only; piper-plus-specific models live in
    # `download.py`'s `PIPER_PLUS_VOICES` registry instead.
    "Python download.py": REPO_ROOT / "src/python_run/piper_plus/download.py",
    "C++ piper_plus_voices.json": REPO_ROOT / "src/cpp/piper_plus_voices.json",
    "C++ embedded catalog": REPO_ROOT / "src/cpp/model_manager.cpp",
    "Rust model_download.rs": REPO_ROOT / "src/rust/piper-core/src/model_download.rs",
    "C# VoiceCatalog.cs": REPO_ROOT
    / "src/csharp/PiperPlus.Core/Config/VoiceCatalog.cs",
    "Go voice_catalog.go": REPO_ROOT / "src/go/piperplus/voice_catalog.go",
}

# Mirrors that map every model name to its repo but do not repeat the file
# metadata (WASM resolves files per repo), so the names, the repo and the
# notice are compared.
ALIAS_MIRRORS: dict[str, Path] = {
    "WASM model-manager.js": REPO_ROOT / "src/wasm/openjtalk-web/src/model-manager.js",
}

# Mirrors that only carry the usage notice for the entries that have one.
# The training-side Python catalog is a separate legacy registry without the
# public base, so only the repo and the notice are compared.
NOTICE_MIRRORS: dict[str, Path] = {
    "Python piper_train model_manager.py": REPO_ROOT
    / "src/python/piper_train/model_manager.py",
}

_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")


def normalize_mirror_text(text: str) -> str:
    """Turn `\\uXXXX` escapes into characters so escaped mirrors still match."""
    return _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)


def load_canonical(path: Path = CANONICAL) -> dict[str, dict]:
    """Return canonical `voice_catalog` section keyed by catalog key."""
    if not path.exists():
        print(f"ERROR: canonical missing: {path}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(path.read_text(encoding="utf-8"))
    catalog = data.get("voice_catalog", {})
    if not catalog:
        print(
            f"ERROR: canonical {path} has empty voice_catalog section",
            file=sys.stderr,
        )
        sys.exit(1)
    # Filter out keys starting with underscore (e.g. `_comment`).
    return {k: v for k, v in catalog.items() if not k.startswith("_")}


def validate_canonical_notice(entry_key: str, entry: dict) -> list[str]:
    """Notice lines must be literal-safe in every runtime's source."""
    failures: list[str] = []
    for line in entry.get("notice", []):
        if not line.strip():
            failures.append(f"  [canonical] {entry_key}: notice has an empty line")
        if '"' in line or "\\" in line:
            failures.append(
                f"  [canonical] {entry_key}: notice line must not contain '\"' or "
                f"'\\\\': {line!r}"
            )
    if entry.get("notice") and not entry.get("notice_files"):
        failures.append(f"  [canonical] {entry_key}: notice without notice_files")
    return failures


def _notice_failures(
    entry_key: str, entry: dict, mirror_label: str, text: str
) -> list[str]:
    failures: list[str] = []
    for line in entry.get("notice", []):
        if line not in text:
            failures.append(
                f"  [{mirror_label}] {entry_key}: notice line not found: {line!r}"
            )
    for file_name in entry.get("notice_files", []):
        if file_name not in text:
            failures.append(
                f"  [{mirror_label}] {entry_key}: notice_files entry '{file_name}' "
                "not found"
            )
    return failures


def _has_literal(text: str, value: str) -> bool:
    """Whether `value` appears as a whole string literal (either quote style)."""
    return f'"{value}"' in text or f"'{value}'" in text


def _name_failures(
    entry_key: str, entry: dict, mirror_label: str, text: str
) -> list[str]:
    names = [entry.get("key", entry_key), *entry.get("aliases", [])]
    return [
        f"  [{mirror_label}] {entry_key}: name '{name}' not found as a string literal"
        for name in names
        if not _has_literal(text, name)
    ]


STRUCTURED_MIRRORS = {
    "C++ piper_plus_voices.json",
    "Rust model_download.rs",
    "C# VoiceCatalog.cs",
}


def _source_blocks(text: str, marker: str) -> list[str]:
    """Split a source catalog into top-level blocks beginning at ``marker``."""
    starts = [match.start() for match in re.finditer(rf"(?m)^\s*{marker}", text)]
    return [
        text[start : starts[index + 1] if index + 1 < len(starts) else len(text)]
        for index, start in enumerate(starts)
    ]


def _structured_identity_failures(
    entry_key: str, entry: dict, mirror_label: str, text: str
) -> list[str]:
    """Check identity-keyed metadata for mirrors with structured entries."""
    repo = entry.get("repo_id")
    onnx = entry.get("onnx_file")
    config = entry.get("config_file")
    if not all(isinstance(value, str) and value for value in (repo, onnx, config)):
        return [f"  [{mirror_label}] {entry_key}: canonical identity is incomplete"]

    if mirror_label == "C++ piper_plus_voices.json":
        try:
            catalog = json.loads(text)
        except json.JSONDecodeError as exc:
            return [f"  [{mirror_label}] {entry_key}: invalid JSON: {exc}"]
        mirror_entry = catalog.get(entry_key)
        if not isinstance(mirror_entry, dict):
            return [f"  [{mirror_label}] {entry_key}: identity key is missing"]
        files = mirror_entry.get("files")
        failures = []
        if mirror_entry.get("repo") != repo:
            failures.append(f"  [{mirror_label}] {entry_key}: repo_id is not identity-aligned")
        if not isinstance(files, dict) or onnx not in files or config not in files:
            failures.append(f"  [{mirror_label}] {entry_key}: file metadata is not identity-aligned")
        return failures

    if mirror_label == "C# VoiceCatalog.cs":
        blocks = [
            block
            for block in _source_blocks(text, r"new VoiceInfo\(")
            if f'Key: "{entry_key}"' in block
        ]
        if len(blocks) != 1:
            return [
                f"  [{mirror_label}] {entry_key}: expected one identity block, found {len(blocks)}"
            ]
        block = blocks[0]
        if (
            f'RepoId: "{repo}"' not in block
            or f'VoiceFileInfo("{onnx}"' not in block
            or f'VoiceFileInfo("{config}"' not in block
        ):
            return [f"  [{mirror_label}] {entry_key}: file metadata is not identity-aligned"]
        return []

    # Rust's legacy registry uses a runtime-specific model name, so its repo
    # URL is the stable identity key for this narrow structured check.
    production = text.split("\n#[cfg(test)]", 1)[0]
    registry_start = production.find("pub fn builtin_registry()")
    registry_end = production.find("/// Catalog keys", registry_start)
    if registry_start >= 0 and registry_end > registry_start:
        production = production[registry_start:registry_end]
    blocks = [
        block for block in _source_blocks(production, r"ModelInfo\s*\{") if repo in block
    ]
    if len(blocks) != 1:
        return [
            f"  [{mirror_label}] {entry_key}: expected one identity block, found {len(blocks)}"
        ]
    block = blocks[0]
    if onnx not in block or config not in block:
        return [f"  [{mirror_label}] {entry_key}: file metadata is not identity-aligned"]
    return []


def check_entry(
    entry_key: str, entry: dict, mirror_label: str, mirror_path: Path
) -> list[str]:
    """Return a list of failure messages for this (entry, full mirror) pair."""
    if not mirror_path.exists():
        return [f"  MISSING {mirror_label}: {mirror_path}"]

    text = normalize_mirror_text(mirror_path.read_text(encoding="utf-8"))
    failures: list[str] = []

    repo = entry.get("repo_id")
    if repo and repo not in text:
        failures.append(f"  [{mirror_label}] {entry_key}: repo_id '{repo}' not found")

    onnx = entry.get("onnx_file")
    if onnx and onnx not in text:
        failures.append(f"  [{mirror_label}] {entry_key}: onnx_file '{onnx}' not found")

    for field in ("config_file", "revision"):
        value = entry.get(field)
        if value and value not in text:
            failures.append(
                f"  [{mirror_label}] {entry_key}: {field} '{value}' not found"
            )

    if mirror_label in STRUCTURED_MIRRORS:
        failures.extend(_structured_identity_failures(entry_key, entry, mirror_label, text))

    # Every name must resolve in every runtime, so every name must be listed.
    failures.extend(_name_failures(entry_key, entry, mirror_label, text))
    failures.extend(_notice_failures(entry_key, entry, mirror_label, text))
    return failures


def check_alias_entry(
    entry_key: str, entry: dict, mirror_label: str, mirror_path: Path
) -> list[str]:
    """Return failures for an alias mirror (names, repo and notice)."""
    if not mirror_path.exists():
        return [f"  MISSING {mirror_label}: {mirror_path}"]

    text = normalize_mirror_text(mirror_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    repo = entry.get("repo_id")
    if repo and repo not in text:
        failures.append(f"  [{mirror_label}] {entry_key}: repo_id '{repo}' not found")
    failures.extend(_name_failures(entry_key, entry, mirror_label, text))
    failures.extend(_notice_failures(entry_key, entry, mirror_label, text))
    return failures


def check_notice_entry(
    entry_key: str, entry: dict, mirror_label: str, mirror_path: Path
) -> list[str]:
    """Return failures for a notice-only mirror (entries with a notice only)."""
    if not entry.get("notice"):
        return []
    if not mirror_path.exists():
        return [f"  MISSING {mirror_label}: {mirror_path}"]

    text = normalize_mirror_text(mirror_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    repo = entry.get("repo_id")
    if repo and repo not in text:
        failures.append(f"  [{mirror_label}] {entry_key}: repo_id '{repo}' not found")
    failures.extend(_notice_failures(entry_key, entry, mirror_label, text))
    return failures


def main(
    argv: list[str] | None = None,
    *,
    canonical_path: Path = CANONICAL,
    mirrors: dict[str, Path] | None = None,
    alias_mirrors: dict[str, Path] | None = None,
    notice_mirrors: dict[str, Path] | None = None,
) -> int:
    mirrors = MIRRORS if mirrors is None else mirrors
    alias_mirrors = ALIAS_MIRRORS if alias_mirrors is None else alias_mirrors
    notice_mirrors = NOTICE_MIRRORS if notice_mirrors is None else notice_mirrors
    canonical = load_canonical(canonical_path)
    print(f"Canonical: {canonical_path}")
    print(f"  {len(canonical)} catalog entries: {', '.join(canonical.keys())}")
    print()

    all_failures: list[str] = []

    for entry_key, entry in canonical.items():
        print(f"== {entry_key} ==")
        canonical_failures = validate_canonical_notice(entry_key, entry)
        all_failures.extend(canonical_failures)
        for f in canonical_failures:
            print(f, file=sys.stderr)

        checks = [(label, path, check_entry) for label, path in mirrors.items()]
        checks += [
            (label, path, check_alias_entry) for label, path in alias_mirrors.items()
        ]
        checks += [
            (label, path, check_notice_entry) for label, path in notice_mirrors.items()
        ]
        for mirror_label, mirror_path, check in checks:
            if check is check_notice_entry and not entry.get("notice"):
                continue
            entry_failures = check(entry_key, entry, mirror_label, mirror_path)
            if entry_failures:
                all_failures.extend(entry_failures)
                for f in entry_failures:
                    print(f, file=sys.stderr)
            else:
                print(f"  OK   {mirror_label}")
        print()

    if all_failures:
        print(
            f"\n{len(all_failures)} drift(s) detected. "
            f"Reconcile mirrors against {canonical_path}.",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK all {len(canonical)} canonical entries present in all "
        f"{len(mirrors)} runtime mirrors, {len(alias_mirrors)} alias mirror(s) "
        f"and {len(notice_mirrors)} notice mirror(s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
